# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
from typing import Optional
import torch
from torch.library import impl
from cann_ops_transformer.op_builder import OpBuilder, get_as_library

MLA_METADATA_OP_NAME = "flash_mla_metadata"


def _validate_inputs(q, k_cache, layout_q, layout_kv, layout_out, head_dim_v):
    # All-empty outputs bypass tiling, so check the inputs before inferring output shapes.
    torch._check(
        layout_q in ("BSND", "BNSD", "TND"),
        lambda: f"Unsupported layout_q: {layout_q!r}. Expected BSND, BNSD or TND.",
    )
    torch._check(
        layout_out == layout_q or (layout_q == "TND" and layout_out == "NTD"),
        lambda: f"Invalid layout_out={layout_out!r} for layout_q={layout_q!r}. "
        "Expected BSND/BSND, BNSD/BNSD, TND/TND or TND/NTD.",
    )
    torch._check(
        layout_kv in ("PA_BBND", "PA_BNBD", "PA_NZ"),
        lambda: f"Unsupported layout_kv: {layout_kv!r}. Expected PA_BBND, PA_BNBD or PA_NZ.",
    )
    q_rank = 3 if layout_q == "TND" else 4
    kv_rank = 5 if layout_kv == "PA_NZ" else 4
    torch._check(
        q.dim() == q_rank,
        lambda: f"q with layout {layout_q} expects {q_rank} dims, got {q.dim()}.",
    )
    torch._check(
        k_cache.dim() == kv_rank,
        lambda: f"k_cache with layout {layout_kv} expects {kv_rank} dims, got {k_cache.dim()}.",
    )
    torch._check(
        q.numel() > 0, lambda: f"q must not be empty, got shape {tuple(q.shape)}."
    )
    torch._check(
        k_cache.numel() > 0,
        lambda: f"k_cache must not be empty, got shape {tuple(k_cache.shape)}.",
    )
    torch._check(
        head_dim_v > 0, lambda: f"head_dim_v must be positive, got {head_dim_v}."
    )


def _get_core_nums():
    # Match the effective resources used by metadata and main-op tiling.
    limits = torch.npu.get_stream_limit(torch.npu.current_stream())
    aic_num, aiv_num = limits["cube_core_num"], limits["vector_core_num"]
    if aic_num <= 0 or aiv_num <= 0:
        raise ValueError(
            "FlashMla: available AIC and AIV core counts must both be greater than 0, "
            f"got AIC={aic_num}, AIV={aiv_num}"
        )
    return aic_num, aiv_num


def _calculate_batch_size(cache_seqlens: torch.Tensor):
    """batch size 由必传的 cache_seqlens 长度推导（每 batch 一项，即 size(0)）。"""
    return cache_seqlens.size(0)


def _calculate_metadata_size(batch_size, aic_core_num, aiv_core_num):
    """Calculate the aligned metadata tensor size."""
    metadata_size = ((aic_core_num + aiv_core_num) * batch_size * 1 + 1) * 16
    return ((metadata_size + 4095) // 4096) * 4096


def _check_metadata_capacity(metadata, batch_size, aic_core_num, aiv_core_num):
    """显式容量校验（B2/D16）：metadata 张量必须不小于 kv==1 上界容量。"""
    required = _calculate_metadata_size(batch_size, aic_core_num, aiv_core_num)
    torch._check(
        metadata.numel() >= required,
        lambda: f"The metadata tensor is too small: {metadata.numel()} elements, required at least "
        f"{required} elements for batch_size={batch_size} (capacity = ((aic {aic_core_num} + aiv {aiv_core_num})"
        f" * batch_size * 1 + 1) * 16, aligned to 4096 int32 elements; kv head num is 1 for MLA).",
    )


class FlashMlaOpBuilder(OpBuilder):
    def __init__(self):
        super(FlashMlaOpBuilder, self).__init__("flash_mla", category="attention")

    def sources(self):
        """Path to C++ source code."""
        return ["csrc/attention/flash_mla.cpp"]

    def schema(self) -> str:
        """PyTorch operator signature (m0070 interface: no v, no q_rope/k_rope)."""
        return [
            "flash_mla_metadata(Tensor cache_seqlens, int num_heads_q, int num_heads_kv, "
            "Tensor? cu_seqlens_q=None, Tensor? seqused_q=None, "
            "int? max_seqlen_q=None, int? max_seqlen_kv=None, "
            "int head_dim_qk=576, int head_dim_v=512, "
            'int? mask_mode=None, int win_left=-1, int win_right=-1, str? layout_q="BSND") -> Tensor',
            "flash_mla(Tensor q, Tensor k_cache, "
            "Tensor? block_table=None, Tensor? cache_seqlens=None, "
            "Tensor? cu_seqlens_q=None, Tensor? seqused_q=None, "
            "Tensor? sinks=None, Tensor? attn_mask=None, Tensor? metadata=None, "
            "int head_dim_v=512, float softmax_scale=1.0, int mask_mode=0, "
            "int win_left=-1, int win_right=-1, int max_seqlen_q=-1, int max_seqlen_kv=-1, "
            'str layout_q="BSND", str layout_kv="PA_BBND", str? layout_out="BSND", '
            "bool return_softmax_lse=False) -> (Tensor, Tensor)",
        ]

    def register_meta(self):
        """Register shape and dtype inference."""

        @torch.library.register_fake("cann_ops_transformer::" + MLA_METADATA_OP_NAME)
        def flash_mla_metadata_meta(
            cache_seqlens: torch.Tensor,
            num_heads_q: int,
            num_heads_kv: int,
            cu_seqlens_q: Optional[torch.Tensor] = None,
            seqused_q: Optional[torch.Tensor] = None,
            max_seqlen_q: Optional[int] = None,
            max_seqlen_kv: Optional[int] = None,
            head_dim_qk: int = 576,
            head_dim_v: int = 512,
            mask_mode: Optional[int] = None,
            win_left: int = -1,
            win_right: int = -1,
            layout_q: Optional[str] = None,
        ):
            b_size = _calculate_batch_size(cache_seqlens)
            aic_core_num, aiv_core_num = _get_core_nums()
            metadata_size = _calculate_metadata_size(b_size, aic_core_num, aiv_core_num)
            return torch.empty((metadata_size,), dtype=torch.int32, device="meta")

        @torch.library.register_fake("cann_ops_transformer::flash_mla")
        def flash_mla_meta(
            q: torch.Tensor,
            k_cache: torch.Tensor,
            block_table: Optional[torch.Tensor] = None,
            cache_seqlens: Optional[torch.Tensor] = None,
            cu_seqlens_q: Optional[torch.Tensor] = None,
            seqused_q: Optional[torch.Tensor] = None,
            sinks: Optional[torch.Tensor] = None,
            attn_mask: Optional[torch.Tensor] = None,
            metadata: Optional[torch.Tensor] = None,
            head_dim_v: Optional[int] = 512,
            softmax_scale: Optional[float] = 1.0,
            mask_mode: Optional[int] = 0,
            win_left: int = -1,
            win_right: int = -1,
            max_seqlen_q: Optional[int] = -1,
            max_seqlen_kv: Optional[int] = -1,
            layout_q: Optional[str] = "BSND",
            layout_kv: Optional[str] = "PA_BBND",
            layout_out: Optional[str] = "BSND",
            return_softmax_lse: Optional[bool] = False,
        ):
            layout_q = "BSND" if layout_q is None else layout_q
            layout_out = "BSND" if layout_out is None else layout_out
            _validate_inputs(q, k_cache, layout_q, layout_kv, layout_out, head_dim_v)
            if layout_q == "TND":
                t_size = q.size(0)
                n_size = q.size(1)
                d_size = head_dim_v
                softmax_out_size = (n_size, t_size)
            elif layout_q == "BSND":
                b_size = q.size(0)
                s_size = q.size(1)
                n_size = q.size(2)
                d_size = head_dim_v
                softmax_out_size = (b_size, n_size, s_size)
            else:
                b_size = q.size(0)
                n_size = q.size(1)
                s_size = q.size(2)
                d_size = head_dim_v
                softmax_out_size = (b_size, n_size, s_size)

            if layout_q == "TND":
                if layout_out == "NTD":
                    attention_out_size = (n_size, t_size, d_size)
                else:
                    attention_out_size = (t_size, n_size, d_size)
            elif layout_q == "BSND":
                attention_out_size = (b_size, s_size, n_size, d_size)
            else:
                attention_out_size = (b_size, n_size, s_size, d_size)

            return (
                torch.empty(attention_out_size, dtype=q.dtype, device=q.device),
                torch.empty(softmax_out_size, dtype=torch.float, device=q.device),
            )


flash_mla_op_builder = FlashMlaOpBuilder()
flash_mla_op_builder._ensure_initialized()


@impl(get_as_library(), MLA_METADATA_OP_NAME, "PrivateUse1")
def flash_mla_metadata(
    cache_seqlens: torch.Tensor,
    num_heads_q: int,
    num_heads_kv: int,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = -1,
    max_seqlen_kv: Optional[int] = -1,
    head_dim_qk: int = 576,
    head_dim_v: int = 512,
    mask_mode: Optional[int] = 0,
    win_left: int = -1,
    win_right: int = -1,
    layout_q: Optional[str] = "BSND",
):
    """Dispatch FlashMla metadata generation to NPU."""
    b_size = _calculate_batch_size(cache_seqlens)
    aic_core_num, aiv_core_num = _get_core_nums()

    max_seqlen_q = -1 if max_seqlen_q is None else max_seqlen_q
    max_seqlen_kv = -1 if max_seqlen_kv is None else max_seqlen_kv
    mask_mode = 0 if mask_mode is None else mask_mode
    layout_q = "BSND" if layout_q is None else layout_q

    op_module = flash_mla_op_builder.load()
    metadata_size = _calculate_metadata_size(b_size, aic_core_num, aiv_core_num)
    output = torch.empty((metadata_size,), dtype=torch.int32, device="npu")

    return op_module.flash_mla_metadata(
        cu_seqlens_q,
        cache_seqlens,
        seqused_q,
        max_seqlen_q,
        max_seqlen_kv,
        num_heads_q,
        num_heads_kv,
        head_dim_qk,
        head_dim_v,
        mask_mode,
        win_left,
        win_right,
        layout_q,
        aic_core_num,
        aiv_core_num,
        output,
    )


@impl(get_as_library(), flash_mla_op_builder.name, "PrivateUse1")
def flash_mla(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    block_table: Optional[torch.Tensor] = None,
    cache_seqlens: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    sinks: Optional[torch.Tensor] = None,
    attn_mask: Optional[torch.Tensor] = None,
    metadata: Optional[torch.Tensor] = None,
    head_dim_v: Optional[int] = 512,
    softmax_scale: Optional[float] = 1.0,
    mask_mode: Optional[int] = 0,
    win_left: int = -1,
    win_right: int = -1,
    max_seqlen_q: Optional[int] = -1,
    max_seqlen_kv: Optional[int] = -1,
    layout_q: Optional[str] = "BSND",
    layout_kv: Optional[str] = "PA_BBND",
    layout_out: Optional[str] = "BSND",
    return_softmax_lse: Optional[bool] = False,
):
    """Dispatch FlashMla to NPU."""
    aic_core_num, aiv_core_num = _get_core_nums()
    if metadata is not None:
        batch_size = None
        if seqused_q is not None:
            batch_size = seqused_q.size(0)
        elif cu_seqlens_q is not None and cu_seqlens_q.size(0) > 0:
            batch_size = cu_seqlens_q.size(0) - 1
        if batch_size is not None:
            _check_metadata_capacity(metadata, batch_size, aic_core_num, aiv_core_num)

    layout_q = "BSND" if layout_q is None else layout_q
    layout_kv = "PA_BBND" if layout_kv is None else layout_kv
    layout_out = "BSND" if layout_out is None else layout_out
    _validate_inputs(q, k_cache, layout_q, layout_kv, layout_out, head_dim_v)
    softmax_scale = 1.0 if softmax_scale is None else softmax_scale

    op_module = flash_mla_op_builder.load()
    return op_module.flash_mla(
        q,
        k_cache,
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        seqused_q,
        sinks,
        attn_mask,
        metadata,
        head_dim_v,
        softmax_scale,
        mask_mode,
        win_left,
        win_right,
        max_seqlen_q,
        max_seqlen_kv,
        layout_q,
        layout_kv,
        layout_out,
        return_softmax_lse,
        aic_core_num,
        aiv_core_num,
    )


flash_mla = torch.ops.cann_ops_transformer.flash_mla
flash_mla_metadata = torch.ops.cann_ops_transformer.flash_mla_metadata
