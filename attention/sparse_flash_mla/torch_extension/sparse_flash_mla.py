# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from dataclasses import dataclass
from typing import Optional
import torch
from torch.library import impl
from cann_ops_transformer.op_builder import OpBuilder, get_as_library

SMLA_METADATA_OP_NAME = "sparse_flash_mla_metadata"


_BATCH_CONSISTENCY_LEVEL = 3


def _is_arch92(device):
    npu = getattr(torch, "npu", None)
    if npu is None or not npu.is_available():
        return False
    props = npu.get_device_properties(
        device if device.type == "npu" else npu.current_device()
    )
    return props.name.upper().startswith("ASCEND960")


def _get_metadata_device(*tensors):
    return next(
        (tensor.device for tensor in tensors if tensor is not None), torch.device("npu")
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


def _get_smla_metadata_size(cubes, vectors):
    return ((9 * cubes + 8 * vectors + 1023) // 1024) * 1024


class SparseFlashMlaOpBuilder(OpBuilder):
    def __init__(self):
        super(SparseFlashMlaOpBuilder, self).__init__(
            "sparse_flash_mla", category="attention"
        )

    def sources(self):
        """Path to C++ source code."""
        return ["csrc/attention/sparse_flash_mla.cpp"]

    def schema(self) -> str:
        """PyTorch operator signature."""
        return [
            "sparse_flash_mla_metadata(int num_heads_q, int num_heads_kv, int head_dim, *, "
            "Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_ori_kv=None, Tensor? cu_seqlens_cmp_kv=None, "
            "Tensor? seqused_q=None, Tensor? seqused_ori_kv=None, Tensor? seqused_cmp_kv=None, "
            "Tensor? cmp_residual_kv=None, Tensor? ori_topk_length=None, Tensor? cmp_topk_length=None, "
            "int? batch_size=None, int? max_seqlen_q=None, int? max_seqlen_ori_kv=None, int? max_seqlen_cmp_kv=None,"
            "int? ori_topk=None, int? cmp_topk=None, int? cmp_ratio=None, int? ori_mask_mode=None,"
            "int? cmp_mask_mode=None, int? ori_win_left=None, int? ori_win_right=None, str? layout_q=None,"
            "str? layout_kv=None, bool? has_ori_kv=None, bool? has_cmp_kv=None) -> Tensor",
            "sparse_flash_mla(Tensor q, *,"
            "Tensor? ori_kv=None, Tensor? cmp_kv=None, "
            "Tensor? ori_sparse_indices=None, Tensor? cmp_sparse_indices=None, "
            "Tensor? ori_block_table=None, Tensor? cmp_block_table=None, "
            "Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_ori_kv=None, "
            "Tensor? cu_seqlens_cmp_kv=None, Tensor? seqused_q=None, "
            "Tensor? seqused_ori_kv=None, Tensor? seqused_cmp_kv=None, "
            "Tensor? cmp_residual_kv=None, "
            "Tensor? ori_topk_length=None, Tensor? cmp_topk_length=None, "
            "Tensor? sinks=None, Tensor? metadata=None, "
            "float softmax_scale=1.0, int cmp_ratio=1, "
            "int ori_mask_mode=0, int cmp_mask_mode=0, "
            "int ori_win_left=-1, int ori_win_right=-1, "
            'str layout_q="BSND", str layout_kv="BSND", '
            "int topk_value_mode=1, bool return_softmax_lse=False) -> (Tensor, Tensor)",
        ]

    def register_meta(self):
        """
        Registers the Meta implementation (Shape/Dtype inference).
        Essential for Autograd and FakeTensor support.
        """

        @torch.library.register_fake("cann_ops_transformer::" + SMLA_METADATA_OP_NAME)
        def sparse_flash_mla_metadata_meta(
            num_heads_q: int,
            num_heads_kv: int,
            head_dim: int,
            cu_seqlens_q: Optional[torch.Tensor] = None,
            cu_seqlens_ori_kv: Optional[torch.Tensor] = None,
            cu_seqlens_cmp_kv: Optional[torch.Tensor] = None,
            seqused_q: Optional[torch.Tensor] = None,
            seqused_ori_kv: Optional[torch.Tensor] = None,
            seqused_cmp_kv: Optional[torch.Tensor] = None,
            cmp_residual_kv: Optional[torch.Tensor] = None,
            ori_topk_length: Optional[torch.Tensor] = None,
            cmp_topk_length: Optional[torch.Tensor] = None,
            batch_size: Optional[int] = None,
            max_seqlen_q: Optional[int] = None,
            max_seqlen_ori_kv: Optional[int] = None,
            max_seqlen_cmp_kv: Optional[int] = None,
            ori_topk: Optional[int] = None,
            cmp_topk: Optional[int] = None,
            cmp_ratio: Optional[int] = None,
            ori_mask_mode: Optional[int] = None,
            cmp_mask_mode: Optional[int] = None,
            ori_win_left: Optional[int] = None,
            ori_win_right: Optional[int] = None,
            layout_q: Optional[str] = None,
            layout_kv: Optional[str] = None,
            has_ori_kv: Optional[bool] = None,
            has_cmp_kv: Optional[bool] = None,
        ):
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
            return torch.empty(
                (_get_smla_metadata_size(*_get_available_core_counts(device)),),
                dtype=torch.int32,
                device=device,
            )

        @impl(get_as_library(), self.name, "Meta")
        def sparse_flash_mla_meta(
            q,
            ori_kv=None,
            cmp_kv=None,
            ori_sparse_indices=None,
            cmp_sparse_indices=None,
            ori_block_table=None,
            cmp_block_table=None,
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
            softmax_scale=1.0,
            cmp_ratio=1,
            ori_mask_mode=0,
            cmp_mask_mode=0,
            ori_win_left=-1,
            ori_win_right=-1,
            layout_q="BSND",
            layout_kv="BSND",
            topk_value_mode=1,
            return_softmax_lse=False,
        ):
            is_arch92 = _is_arch92(q.device)
            if not is_arch92 and q.numel() == 0:
                raise ValueError("The shape size of q should not be 0")
            if not is_arch92 and ori_kv is not None and ori_kv.numel() == 0:
                raise ValueError("The shape size of ori_kv should not be 0")
            if layout_q == "BSND":
                ## 添加softmax_lse
                attn_out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
                if return_softmax_lse:
                    softmax_lse = torch.empty(
                        [
                            q.shape[0],
                            ori_kv.shape[2],
                            q.shape[1],
                            q.shape[2] // ori_kv.shape[2],
                        ],
                        dtype=torch.float32,
                        device=q.device,
                    )
                else:
                    # 给一个空的合法张量，不能返回nullptr
                    softmax_lse = torch.empty([], dtype=torch.float32, device=q.device)
            else:
                attn_out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
                if return_softmax_lse:
                    key_headnum = (
                        ori_kv.shape[2]
                        if is_arch92 and layout_kv == "PA_BBND"
                        else ori_kv.shape[1]
                    )
                    softmax_lse = torch.empty(
                        [key_headnum, q.shape[0], q.shape[1] // key_headnum],
                        dtype=torch.float32,
                        device=q.device,
                    )
                else:
                    # 给一个空的合法张量，不能返回nullptr
                    softmax_lse = torch.empty([], dtype=torch.float32, device=q.device)
            return (attn_out, softmax_lse)


# Instantiate the builder
sparse_flash_mla_op_builder = SparseFlashMlaOpBuilder()
sparse_flash_mla_op_builder._ensure_initialized()


@impl(get_as_library(), SMLA_METADATA_OP_NAME, "PrivateUse1")
def sparse_flash_mla_metadata(
    num_heads_q: int,
    num_heads_kv: int,
    head_dim: int,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_ori_kv: Optional[torch.Tensor] = None,
    cu_seqlens_cmp_kv: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_ori_kv: Optional[torch.Tensor] = None,
    seqused_cmp_kv: Optional[torch.Tensor] = None,
    cmp_residual_kv: Optional[torch.Tensor] = None,
    ori_topk_length: Optional[torch.Tensor] = None,
    cmp_topk_length: Optional[torch.Tensor] = None,
    batch_size: Optional[int] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_ori_kv: Optional[int] = None,
    max_seqlen_cmp_kv: Optional[int] = None,
    ori_topk: Optional[int] = None,
    cmp_topk: Optional[int] = None,
    cmp_ratio: Optional[int] = None,
    ori_mask_mode: Optional[int] = None,
    cmp_mask_mode: Optional[int] = None,
    ori_win_left: Optional[int] = None,
    ori_win_right: Optional[int] = None,
    layout_q: Optional[str] = None,
    layout_kv: Optional[str] = None,
    has_ori_kv: Optional[bool] = None,
    has_cmp_kv: Optional[bool] = None,
):
    """
    Dispatcher implementation: NPU.
    'PrivateUse1' is dispatch key for custom NPU backends.
    """
    batch_size = 0 if batch_size is None else batch_size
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
    if _is_arch92(device):
        if layout_q == "BSND" and max_seqlen_q is None:
            raise ValueError("BSND requires max_seqlen_q")
        if layout_kv == "BSND" and (
            (has_ori_kv and max_seqlen_ori_kv is None)
            or (has_cmp_kv and max_seqlen_cmp_kv is None)
        ):
            raise ValueError("BSND requires the maximum length of each supplied KV")
    max_seqlen_q = 0 if max_seqlen_q is None else max_seqlen_q
    max_seqlen_ori_kv = 0 if max_seqlen_ori_kv is None else max_seqlen_ori_kv
    max_seqlen_cmp_kv = 0 if max_seqlen_cmp_kv is None else max_seqlen_cmp_kv
    op_module = sparse_flash_mla_op_builder.load()
    return op_module.sparse_flash_mla_metadata(
        num_heads_q,
        num_heads_kv,
        head_dim,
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
        _get_smla_metadata_size(*_get_available_core_counts(device)),
    )


@torch.library.register_kernel("cann_ops_transformer::" + SMLA_METADATA_OP_NAME, None)
def sparse_flash_mla_metadata_fallback(
    num_heads_q: int,
    num_heads_kv: int,
    head_dim: int,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_ori_kv: Optional[torch.Tensor] = None,
    cu_seqlens_cmp_kv: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_ori_kv: Optional[torch.Tensor] = None,
    seqused_cmp_kv: Optional[torch.Tensor] = None,
    cmp_residual_kv: Optional[torch.Tensor] = None,
    ori_topk_length: Optional[torch.Tensor] = None,
    cmp_topk_length: Optional[torch.Tensor] = None,
    batch_size: Optional[int] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_ori_kv: Optional[int] = None,
    max_seqlen_cmp_kv: Optional[int] = None,
    ori_topk: Optional[int] = None,
    cmp_topk: Optional[int] = None,
    cmp_ratio: Optional[int] = None,
    ori_mask_mode: Optional[int] = None,
    cmp_mask_mode: Optional[int] = None,
    ori_win_left: Optional[int] = None,
    ori_win_right: Optional[int] = None,
    layout_q: Optional[str] = None,
    layout_kv: Optional[str] = None,
    has_ori_kv: Optional[bool] = None,
    has_cmp_kv: Optional[bool] = None,
):
    # 处理所�?tensor 都为 None 的情�?    # 调用 NPU 实现
    return sparse_flash_mla_metadata(
        num_heads_q,
        num_heads_kv,
        head_dim,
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
    )


torch.compiler.allow_in_graph(sparse_flash_mla_metadata)


@dataclass(frozen=True)
class SparseFlashMlaArguments:
    q: object
    ori_kv: object = None
    cmp_kv: object = None
    ori_sparse_indices: object = None
    cmp_sparse_indices: object = None
    ori_block_table: object = None
    cmp_block_table: object = None
    cu_seqlens_q: object = None
    cu_seqlens_ori_kv: object = None
    cu_seqlens_cmp_kv: object = None
    seqused_q: object = None
    seqused_ori_kv: object = None
    seqused_cmp_kv: object = None
    cmp_residual_kv: object = None
    ori_topk_length: object = None
    cmp_topk_length: object = None
    sinks: object = None
    metadata: object = None
    softmax_scale: object = 1.0
    cmp_ratio: object = 1
    ori_mask_mode: object = 0
    cmp_mask_mode: object = 0
    ori_win_left: object = -1
    ori_win_right: object = -1
    layout_q: object = "BSND"
    layout_kv: object = "BSND"
    topk_value_mode: object = 1
    return_softmax_lse: object = False


def _smla_kv_dtypes_match(call):
    return (call.ori_kv is None or call.ori_kv.dtype == call.q.dtype) and (
        call.cmp_kv is None or call.cmp_kv.dtype == call.q.dtype
    )


def _smla_dsl_arch(call):
    supported_query = (
        call.q.ndim >= 2
        and 1 <= call.q.shape[-2] <= 128
        and call.q.dtype in (torch.float16, torch.bfloat16)
    )
    if not supported_query:
        return None
    matching_dtype = _smla_kv_dtypes_match(call)
    if not matching_dtype:
        return None
    device = torch.device(call.q.device)
    if device.type != "npu":
        return None
    try:
        device_name = torch.npu.get_device_name(device.index)
    except (AssertionError, AttributeError, RuntimeError):
        return None
    if "Ascend960" in device_name:
        if (
            call.cmp_kv is not None
            and call.cmp_kv.numel()
            and call.q.numel()
            and call.ori_sparse_indices is not None
            and call.cmp_sparse_indices is None
        ):
            return None
        return "arch92"
    if "Ascend950" not in device_name or call.q.shape[-2] > 64:
        return None
    if call.ori_sparse_indices is None and call.cmp_sparse_indices is None:
        return None
    if (
        call.topk_value_mode == 1
        and torch.npu._get_deterministic_level() != _BATCH_CONSISTENCY_LEVEL
    ):
        return "arch35"
    return None


def _dispatch_sparse_flash_mla(call):
    arch = _smla_dsl_arch(call)
    cubes, vectors = _get_available_core_counts(call.q.device) if arch else (0, 0)
    if cubes > 0 and vectors > 0:
        if arch == "arch92":
            from .op_dsl.arch92.sparse_flash_mla import sparse_flash_mla as run_dsl
        elif vectors >= 2:
            from .op_dsl.arch35.sparse_flash_mla import sparse_flash_mla as run_dsl
        else:
            run_dsl = None
        if run_dsl is not None:
            return run_dsl(**vars(call), _core_counts=(cubes, vectors))
    op_module = sparse_flash_mla_op_builder.load()
    return op_module.sparse_flash_mla(
        call.q,
        call.ori_kv,
        call.cmp_kv,
        call.ori_sparse_indices,
        call.cmp_sparse_indices,
        call.ori_block_table,
        call.cmp_block_table,
        call.cu_seqlens_q,
        call.cu_seqlens_ori_kv,
        call.cu_seqlens_cmp_kv,
        call.seqused_q,
        call.seqused_ori_kv,
        call.seqused_cmp_kv,
        call.cmp_residual_kv,
        call.ori_topk_length,
        call.cmp_topk_length,
        call.sinks,
        call.metadata,
        call.softmax_scale,
        call.cmp_ratio,
        call.ori_mask_mode,
        call.cmp_mask_mode,
        call.ori_win_left,
        call.ori_win_right,
        call.layout_q,
        call.layout_kv,
        call.topk_value_mode,
        call.return_softmax_lse,
    )


@impl(get_as_library(), sparse_flash_mla_op_builder.name, "PrivateUse1")
def sparse_flash_mla(
    q,
    ori_kv=None,
    cmp_kv=None,
    ori_sparse_indices=None,
    cmp_sparse_indices=None,
    ori_block_table=None,
    cmp_block_table=None,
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
    softmax_scale=1.0,
    cmp_ratio=1,
    ori_mask_mode=0,
    cmp_mask_mode=0,
    ori_win_left=-1,
    ori_win_right=-1,
    layout_q="BSND",
    layout_kv="BSND",
    topk_value_mode=1,
    return_softmax_lse=False,
):
    call = SparseFlashMlaArguments(
        q=q,
        ori_kv=ori_kv,
        cmp_kv=cmp_kv,
        ori_sparse_indices=ori_sparse_indices,
        cmp_sparse_indices=cmp_sparse_indices,
        ori_block_table=ori_block_table,
        cmp_block_table=cmp_block_table,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_ori_kv=cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv=cu_seqlens_cmp_kv,
        seqused_q=seqused_q,
        seqused_ori_kv=seqused_ori_kv,
        seqused_cmp_kv=seqused_cmp_kv,
        cmp_residual_kv=cmp_residual_kv,
        ori_topk_length=ori_topk_length,
        cmp_topk_length=cmp_topk_length,
        sinks=sinks,
        metadata=metadata,
        softmax_scale=softmax_scale,
        cmp_ratio=cmp_ratio,
        ori_mask_mode=ori_mask_mode,
        cmp_mask_mode=cmp_mask_mode,
        ori_win_left=ori_win_left,
        ori_win_right=ori_win_right,
        layout_q=layout_q,
        layout_kv=layout_kv,
        topk_value_mode=topk_value_mode,
        return_softmax_lse=return_softmax_lse,
    )
    return _dispatch_sparse_flash_mla(call)
