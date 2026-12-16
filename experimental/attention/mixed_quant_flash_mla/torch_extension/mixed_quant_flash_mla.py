# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import math
from enum import IntEnum
from typing import Optional, Union

import torch
import torch_npu
from cann_ops_transformer.op_builder import OpBuilder, get_as_library
from torch.library import impl

QFMLA_METADATA_OP_NAME = "mixed_quant_flash_mla_metadata"
_SUPPORTED_NUM_HEADS_Q = (1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)
METADATA_STRIDE = 16

# MLA固定维度: head_dim_qk = nope(512) + rope(64) = 576, head_dim_v = 512
MLA_HEAD_DIM_QK = 576
MLA_HEAD_DIM_V = 512
MLA_ROPE_DIM = 64
MLA_A16C4_VALUES_PER_BYTE = 2
MLA_A16C4_SCALE_GROUP = 32
MLA_A16C4_MAX_QUERY_LEN = 16
MLA_A16C4_PAGE_SIZE = 128


class QuantMode(IntEnum):
    """quant_mode 枚举：对外字符串/int 经由本枚举映射为传给算子侧的 int。"""

    A16C4_Q_BF16_KV_FP4_E2M1_PER_BLOCK = 3


class MaskMode(IntEnum):
    """mask_mode 枚举：对外字符串/int 经由本枚举映射为传给算子侧的 int。"""

    NO_MASK = 0
    CAUSAL = 3


def _resolve_quant_mode(quant_mode: Union[str, int, "QuantMode"]) -> int:
    """对外 str/int/IntEnum quant_mode 统一为传给算子侧的 int；校验取值合法性。"""
    if isinstance(quant_mode, str):
        try:
            return int(QuantMode[quant_mode.strip().upper()])
        except KeyError as exc:
            valid = ", ".join(m.name.lower() for m in QuantMode)
            raise ValueError(
                f"quant_mode should be one of [{valid}], but got {quant_mode!r}"
            ) from exc
    return int(quant_mode)


def _resolve_mask_mode(mask_mode: Union[str, int, "MaskMode", None]) -> int:
    """对外 str/int/IntEnum/None mask_mode 统一为传给算子侧的 int；None 视为默认 0。"""
    if mask_mode is None:
        return int(MaskMode.NO_MASK)
    if isinstance(mask_mode, str):
        try:
            return int(MaskMode[mask_mode.strip().upper()])
        except KeyError as exc:
            valid = ", ".join(m.name.lower() for m in MaskMode)
            raise ValueError(
                f"mask_mode should be one of [{valid}], but got {mask_mode!r}"
            ) from exc
    return int(mask_mode)


def _normalize_optional_tensor(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """空 (0,) 张量归一成 None。

    ttk 等 CSV 驱动框架对未填写的 optional 输入会以空 (0,) slot 张量传入;
    host 端 CheckSeqLens 会把 size(0)=0 判为非法 shape ("cuSeqLens shape must
    be (batchSize+1,), but got 0")。归一成 None 才能正确表达"未提供"语义。
    """
    if t is not None and t.numel() == 0:
        return None
    return t


def _resolve_softmax_scale(q, softmax_scale):
    """Use the documented default only when softmax_scale is omitted or None."""
    if softmax_scale is None:
        torch._check(q.dim() > 0, lambda: "q must have at least one dimension")
        head_dim_qk = q.size(-1)
        torch._check(head_dim_qk > 0, lambda: "head_dim_qk must be greater than 0")
        return head_dim_qk**-0.5
    torch._check(
        math.isfinite(softmax_scale) and softmax_scale > 0.0,
        lambda: "A16C4 softmax scale must be finite and positive",
    )
    return softmax_scale


def _get_core_nums():
    """Return the core counts used by the metadata AICPU scheduler."""
    npu = getattr(torch, "npu", None)
    if npu is None or not npu.is_available():
        return 36, 72
    props = npu.get_device_properties()
    return props.cube_core_num, props.vector_core_num


def _calculate_max_schedule_size(batch_size, num_heads_kv):
    """Allocate one row for the worst-case MLA metadata section count."""
    align_size = 4096
    batch_size = batch_size if batch_size and batch_size > 0 else 1
    num_heads_kv = num_heads_kv if num_heads_kv and num_heads_kv > 0 else 1
    aic_num, aiv_num = _get_core_nums()
    schedule_size = METADATA_STRIDE + (
        (aic_num + aiv_num) * METADATA_STRIDE * batch_size * num_heads_kv
    )
    return ((schedule_size + align_size - 1) // align_size) * align_size


def _check_required_mla_parameters(
    q,
    k_cache,
    q_descale,
    k_descale,
    block_table,
    cache_seqlens,
    quant_mode,
    cu_seqlens_q,
    attn_mask,
    metadata,
    mask_mode,
    layout_q,
    layout_kv,
    layout_out,
) -> None:
    # Keep Eager and FakeTensor presence checks consistent with the Torch API
    # contract. Check existence only; tensor values remain the caller's concern.
    for name, value in (
        ("q", q),
        ("k_cache", k_cache),
        ("k_descale", k_descale),
        ("block_table", block_table),
        ("cache_seqlens", cache_seqlens),
        ("quant_mode", quant_mode),
        ("layout_q", layout_q),
        ("layout_kv", layout_kv),
        ("layout_out", layout_out),
        ("metadata", metadata),
    ):
        torch._check(value is not None, lambda name=name: f"{name} must be provided")
    torch._check(
        quant_mode == QuantMode.A16C4_Q_BF16_KV_FP4_E2M1_PER_BLOCK,
        lambda: f"Only A16C4 quant_mode=3 is supported, got {quant_mode}",
    )
    torch._check(q_descale is None, lambda: "q_descale must be None in A16C4 mode")
    torch._check(
        cu_seqlens_q is not None, lambda: "cu_seqlens_q must be provided for TND"
    )


def _check_a16c4_parameters(
    q,
    k_cache,
    k_descale,
    q_rope,
    k_rope,
    attn_mask,
    head_dim_v,
    mask_mode,
    max_seqlen_q,
    max_seqlen_kv,
    layout_q,
    layout_kv,
    layout_out,
) -> None:
    torch._check(
        q.dtype == torch.bfloat16 and q.dim() == 3, lambda: "A16C4 q must be BF16 TND"
    )
    torch._check(
        q.size(0) > 0 and q.size(1) in _SUPPORTED_NUM_HEADS_Q,
        lambda: f"A16C4 q T must be positive and Q_N must be one of {_SUPPORTED_NUM_HEADS_Q}",
    )
    torch._check(
        q.size(-1) in (MLA_HEAD_DIM_V, MLA_HEAD_DIM_QK),
        lambda: "A16C4 q head dimension must be 512 or 576",
    )
    torch._check(
        layout_q == "TND"
        and layout_out == "TND"
        and layout_kv in ("PA_BNBD", "PA_BBND"),
        lambda: "A16C4 requires TND Q/output and PA_BNBD or PA_BBND KV",
    )
    torch._check(
        k_cache.dtype == torch.uint8 and k_cache.dim() == 4 and k_cache.is_contiguous(),
        lambda: "A16C4 k_cache must be contiguous rank-4 UINT8 packed FP4",
    )
    torch._check(
        k_cache.size(0) > 0
        and k_cache.size(-1) == MLA_HEAD_DIM_V // MLA_A16C4_VALUES_PER_BYTE,
        lambda: "A16C4 k_cache must pack 512 FP4 values into 256 bytes per row and have positive pages",
    )
    if layout_kv == "PA_BNBD":
        torch._check(
            k_cache.size(1) == 1 and k_cache.size(2) == MLA_A16C4_PAGE_SIZE,
            lambda: "A16C4 PA_BNBD k_cache shape must be [P, 1, 128, 256]",
        )
    else:
        torch._check(
            k_cache.size(1) == MLA_A16C4_PAGE_SIZE and k_cache.size(2) == 1,
            lambda: "A16C4 PA_BBND k_cache shape must be [P, 128, 1, 256]",
        )
    torch._check(
        k_descale.dtype == torch.bfloat16 and k_descale.dim() == 4,
        lambda: "A16C4 k_descale must be rank-4 BF16 D32 scales",
    )
    torch._check(
        k_descale.shape[:-1] == k_cache.shape[:-1]
        and k_descale.size(-1) == MLA_HEAD_DIM_V // MLA_A16C4_SCALE_GROUP,
        lambda: "A16C4 k_descale must match the KV layout and contain 16 scales per row",
    )
    torch._check(head_dim_v == MLA_HEAD_DIM_V, lambda: "A16C4 requires head_dim_v=512")
    torch._check(
        mask_mode in (MaskMode.NO_MASK, MaskMode.CAUSAL),
        lambda: "A16C4 only supports mask_mode=0 (NO_MASK) or 3 (CAUSAL)",
    )
    torch._check(attn_mask is None, lambda: "A16C4 requires attn_mask=None")
    torch._check(
        max_seqlen_q is not None
        and 1 <= max_seqlen_q <= MLA_A16C4_MAX_QUERY_LEN
        and max_seqlen_kv is not None
        and max_seqlen_kv > 0,
        lambda: "A16C4 requires max_seqlen_q in [1, 16] and positive max_seqlen_kv",
    )
    torch._check(q_rope is None, lambda: "A16C4 keeps Q RoPE in q; q_rope must be None")
    if k_rope is None:
        torch._check(q.size(-1) == MLA_HEAD_DIM_V, lambda: "A16C4 D576 requires k_rope")
    else:
        torch._check(
            q.size(-1) == MLA_HEAD_DIM_QK, lambda: "A16C4 D512 requires k_rope=None"
        )
        torch._check(
            k_rope.dtype == torch.bfloat16
            and k_rope.is_contiguous()
            and k_rope.dim() == 4,
            lambda: "A16C4 k_rope must be contiguous rank-4 BF16",
        )
        torch._check(
            k_rope.shape[:-1] == k_cache.shape[:-1] and k_rope.size(-1) == MLA_ROPE_DIM,
            lambda: "A16C4 k_rope must match the KV layout and have D64",
        )


def _check_int32_1d(name: str, tensor: torch.Tensor) -> None:
    torch._check(tensor is not None, lambda: f"{name} must be provided")
    torch._check(
        tensor.dtype == torch.int32,
        lambda: f"{name} must be int32, but got {tensor.dtype}",
    )
    torch._check(
        tensor.dim() == 1, lambda: f"{name} must be 1D, but got {tensor.dim()}D"
    )
    torch._check(tensor.numel() > 0, lambda: f"{name} must be non-empty")


def _check_a16c4_sequence_parameters(
    block_table,
    cache_seqlens,
    cu_seqlens_q,
    seqused_q,
    metadata,
    max_seqlen_kv,
):
    torch._check(
        cache_seqlens is not None
        and cache_seqlens.dtype == torch.int32
        and cache_seqlens.dim() == 1
        and cache_seqlens.numel() > 0,
        lambda: "A16C4 cache_seqlens must be non-empty INT32 [B]",
    )
    batch_size = cache_seqlens.numel()
    torch._check(
        block_table is not None
        and block_table.dtype == torch.int32
        and block_table.dim() == 2
        and block_table.size(0) == batch_size
        and block_table.size(1) > 0,
        lambda: "A16C4 block_table must be INT32 [B, max_pages] with B matching cache_seqlens",
    )
    torch._check(
        cu_seqlens_q is not None
        and cu_seqlens_q.dtype == torch.int32
        and cu_seqlens_q.dim() == 1
        and cu_seqlens_q.numel() == batch_size + 1,
        lambda: "A16C4 cu_seqlens_q must be INT32 [B+1]",
    )
    if seqused_q is not None:
        torch._check(
            seqused_q.dtype == torch.int32
            and seqused_q.dim() == 1
            and seqused_q.numel() == batch_size,
            lambda: "A16C4 seqused_q must be INT32 [B]",
        )
    torch._check(
        metadata is not None
        and metadata.dtype == torch.int32
        and metadata.dim() == 2
        and metadata.size(0) == 2
        and metadata.size(1) > 0,
        lambda: "A16C4 metadata must be INT32 [2, max_schedule_size]",
    )
    torch._check(
        max_seqlen_kv is not None
        and max_seqlen_kv <= block_table.size(1) * MLA_A16C4_PAGE_SIZE,
        lambda: "A16C4 max_seqlen_kv must not exceed page table capacity (max_pages * 128)",
    )


def _check_metadata_parameters(
    cache_seqlens,
    num_heads_q,
    num_heads_kv,
    quant_mode,
    cu_seqlens_q,
    seqused_q,
    max_seqlen_q,
    max_seqlen_kv,
    head_dim_qk,
    head_dim_v,
    mask_mode,
    layout_q,
) -> None:
    torch._check(
        quant_mode == QuantMode.A16C4_Q_BF16_KV_FP4_E2M1_PER_BLOCK,
        lambda: f"Only A16C4 quant_mode=3 is supported, got {quant_mode}",
    )
    torch._check(layout_q == "TND", lambda: "A16C4 metadata requires TND Q")
    torch._check(
        num_heads_q in _SUPPORTED_NUM_HEADS_Q,
        lambda: f"num_heads_q must be one of {_SUPPORTED_NUM_HEADS_Q}",
    )
    torch._check(num_heads_kv == 1, lambda: "num_heads_kv must be 1")
    torch._check(
        head_dim_qk in (MLA_HEAD_DIM_V, MLA_HEAD_DIM_QK),
        lambda: "head_dim_qk must be 512 or 576",
    )
    torch._check(head_dim_v == MLA_HEAD_DIM_V, lambda: "head_dim_v must be 512")
    torch._check(
        mask_mode in (MaskMode.NO_MASK, MaskMode.CAUSAL),
        lambda: "A16C4 only supports mask_mode=0 (NO_MASK) or 3 (CAUSAL)",
    )
    torch._check(
        1 <= max_seqlen_q <= MLA_A16C4_MAX_QUERY_LEN and max_seqlen_kv > 0,
        lambda: "A16C4 requires max_seqlen_q in [1, 16] and positive max_seqlen_kv",
    )
    _check_int32_1d("cache_seqlens", cache_seqlens)
    batch_size = cache_seqlens.numel()
    _check_int32_1d("cu_seqlens_q", cu_seqlens_q)
    torch._check(
        cu_seqlens_q.numel() == batch_size + 1,
        lambda: "cu_seqlens_q must have B+1 elements",
    )
    if seqused_q is not None:
        _check_int32_1d("seqused_q", seqused_q)
        torch._check(
            seqused_q.numel() == batch_size,
            lambda: f"seqused_q shape must be (B,), but got {tuple(seqused_q.shape)} for B={batch_size}",
        )


class MixedQuantFlashMlaOpBuilder(OpBuilder):
    def __init__(self):
        super(MixedQuantFlashMlaOpBuilder, self).__init__(
            "mixed_quant_flash_mla", category="attention"
        )

    def sources(self):
        """Path to C++ source code."""
        return ["csrc/attention/mixed_quant_flash_mla.cpp"]

    def schema(self) -> list:
        """PyTorch operator signature."""
        return [
            "mixed_quant_flash_mla_metadata(Tensor cache_seqlens, int num_heads_q, int num_heads_kv, "
            "int quant_mode, *, "
            "Tensor? cu_seqlens_q=None, Tensor? seqused_q=None, "
            "int? max_seqlen_q=-1, int? max_seqlen_kv=-1, "
            "int? head_dim_qk=576, int? head_dim_v=512, int? mask_mode=0, "
            'str? layout_q="TND") -> Tensor',
            "mixed_quant_flash_mla(Tensor q, Tensor k_cache, Tensor? q_descale, Tensor k_descale, "
            "Tensor block_table, Tensor cache_seqlens, int quant_mode, *, "
            "Tensor? cu_seqlens_q=None, Tensor? seqused_q=None, "
            "Tensor? attn_mask=None, Tensor? metadata=None, "
            "Tensor? q_rope=None, Tensor? k_rope=None, "
            "int head_dim_v=512, float? softmax_scale=None, int mask_mode=0, "
            "int max_seqlen_q=-1, int max_seqlen_kv=-1, "
            'str layout_q="TND", str layout_kv="PA_BNBD", str layout_out="TND", '
            "bool return_softmax_lse=False) -> (Tensor, Tensor)",
        ]

    def register_meta(self):
        """
        Registers the Meta implementation (Shape/Dtype inference).
        Essential for Autograd and FakeTensor support.
        """

        @torch.library.register_fake("cann_ops_transformer::" + QFMLA_METADATA_OP_NAME)
        def mixed_quant_flash_mla_metadata_meta(
            cache_seqlens: torch.Tensor,
            num_heads_q: int,
            num_heads_kv: int,
            quant_mode: Union[QuantMode, int],
            cu_seqlens_q: Optional[torch.Tensor] = None,
            seqused_q: Optional[torch.Tensor] = None,
            max_seqlen_q: Optional[int] = -1,
            max_seqlen_kv: Optional[int] = -1,
            head_dim_qk: Optional[int] = MLA_HEAD_DIM_QK,
            head_dim_v: Optional[int] = MLA_HEAD_DIM_V,
            mask_mode: Optional[Union[MaskMode, int]] = MaskMode.NO_MASK,
            layout_q: Optional[str] = "TND",
        ):
            batch_size = cache_seqlens.size(0) if cache_seqlens.dim() > 0 else 0
            max_schedule_size = _calculate_max_schedule_size(batch_size, num_heads_kv)
            return torch.empty((2, max_schedule_size), dtype=torch.int32, device="meta")

        @torch.library.register_fake("cann_ops_transformer::mixed_quant_flash_mla")
        def mixed_quant_flash_mla_meta(
            q: torch.Tensor,
            k_cache: torch.Tensor,
            q_descale: Optional[torch.Tensor],
            k_descale: torch.Tensor,
            block_table: torch.Tensor = None,
            cache_seqlens: torch.Tensor = None,
            quant_mode: Union[QuantMode, int] = 3,
            *,
            cu_seqlens_q: Optional[torch.Tensor] = None,
            seqused_q: Optional[torch.Tensor] = None,
            attn_mask: Optional[torch.Tensor] = None,
            metadata: Optional[torch.Tensor] = None,
            q_rope: Optional[torch.Tensor] = None,
            k_rope: Optional[torch.Tensor] = None,
            head_dim_v: Optional[int] = MLA_HEAD_DIM_V,
            softmax_scale: Optional[float] = None,
            mask_mode: Optional[Union[MaskMode, int]] = MaskMode.NO_MASK,
            max_seqlen_q: Optional[int] = -1,
            max_seqlen_kv: Optional[int] = -1,
            layout_q: Optional[str] = "TND",
            layout_kv: Optional[str] = "PA_BNBD",
            layout_out: Optional[str] = "TND",
            return_softmax_lse: Optional[bool] = False,
        ):
            _check_required_mla_parameters(
                q,
                k_cache,
                q_descale,
                k_descale,
                block_table,
                cache_seqlens,
                quant_mode,
                cu_seqlens_q,
                attn_mask,
                metadata,
                mask_mode,
                layout_q,
                layout_kv,
                layout_out,
            )
            head_dim_v = MLA_HEAD_DIM_V if head_dim_v is None else head_dim_v
            _check_a16c4_parameters(
                q,
                k_cache,
                k_descale,
                _normalize_optional_tensor(q_rope),
                _normalize_optional_tensor(k_rope),
                _normalize_optional_tensor(attn_mask),
                head_dim_v,
                _resolve_mask_mode(mask_mode),
                max_seqlen_q,
                max_seqlen_kv,
                layout_q,
                layout_kv,
                layout_out,
            )
            _check_a16c4_sequence_parameters(
                block_table,
                cache_seqlens,
                _normalize_optional_tensor(cu_seqlens_q),
                _normalize_optional_tensor(seqused_q),
                metadata,
                max_seqlen_kv,
            )
            _resolve_softmax_scale(q, softmax_scale)
            t_size, n_size = q.size(0), q.size(1)
            attention_out_size = (t_size, n_size, head_dim_v)
            softmax_out_size = (n_size, t_size) if return_softmax_lse else (0,)
            return (
                torch.empty(attention_out_size, dtype=torch.bfloat16, device=q.device),
                torch.empty(softmax_out_size, dtype=torch.float, device=q.device),
            )


# Instantiate the builder
mixed_quant_flash_mla_op_builder = MixedQuantFlashMlaOpBuilder()
mixed_quant_flash_mla_op_builder._ensure_initialized()
# 预加载 C++ 扩展，避免 aclgraph/torch.compile 时在 compile 区域内首次调用 load() 触发 graph break
mixed_quant_flash_mla_op_builder.load(verbose=False)


@impl(get_as_library(), QFMLA_METADATA_OP_NAME, "PrivateUse1")
def mixed_quant_flash_mla_metadata(
    cache_seqlens: torch.Tensor,
    num_heads_q: int,
    num_heads_kv: int,
    quant_mode: Union[QuantMode, int],
    cu_seqlens_q: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = -1,
    max_seqlen_kv: Optional[int] = -1,
    head_dim_qk: Optional[int] = MLA_HEAD_DIM_QK,
    head_dim_v: Optional[int] = MLA_HEAD_DIM_V,
    mask_mode: Optional[Union[MaskMode, int]] = MaskMode.NO_MASK,
    layout_q: Optional[str] = "TND",
):
    """
    Dispatcher implementation: NPU.
    'PrivateUse1' is dispatch key for custom NPU backends.
    """
    if quant_mode != QuantMode.A16C4_Q_BF16_KV_FP4_E2M1_PER_BLOCK:
        raise ValueError(f"Only A16C4 quant_mode=3 is supported, got {quant_mode}")
    if num_heads_kv != 1:
        raise ValueError(
            f"The num_heads_kv of mixed_quant_flash_mla only supports 1 (MLA KV shared), "
            f"but got {num_heads_kv}"
        )
    max_seqlen_q = -1 if max_seqlen_q is None else max_seqlen_q
    max_seqlen_kv = -1 if max_seqlen_kv is None else max_seqlen_kv
    quant_mode = _resolve_quant_mode(quant_mode)
    mask_mode = _resolve_mask_mode(mask_mode)
    head_dim_qk = MLA_HEAD_DIM_QK if head_dim_qk is None else head_dim_qk
    head_dim_v = MLA_HEAD_DIM_V if head_dim_v is None else head_dim_v
    cu_seqlens_q = _normalize_optional_tensor(cu_seqlens_q)
    seqused_q = _normalize_optional_tensor(seqused_q)

    _check_metadata_parameters(
        cache_seqlens,
        num_heads_q,
        num_heads_kv,
        quant_mode,
        cu_seqlens_q,
        seqused_q,
        max_seqlen_q,
        max_seqlen_kv,
        head_dim_qk,
        head_dim_v,
        mask_mode,
        layout_q,
    )

    max_schedule_size = _calculate_max_schedule_size(
        cache_seqlens.size(0), num_heads_kv
    )
    output = torch.empty((2, max_schedule_size), dtype=torch.int32, device="npu")

    op_module = mixed_quant_flash_mla_op_builder.load()
    return op_module.mixed_quant_flash_mla_metadata(
        cache_seqlens,
        num_heads_q,
        num_heads_kv,
        quant_mode,
        cu_seqlens_q,
        seqused_q,
        max_seqlen_q,
        max_seqlen_kv,
        head_dim_qk,
        head_dim_v,
        mask_mode,
        layout_q,
        output,
    )


@torch.library.register_kernel("cann_ops_transformer::" + QFMLA_METADATA_OP_NAME, None)
def mixed_quant_flash_mla_metadata_fallback(
    cache_seqlens: torch.Tensor,
    num_heads_q: int,
    num_heads_kv: int,
    quant_mode: Union[QuantMode, int],
    cu_seqlens_q: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = -1,
    max_seqlen_kv: Optional[int] = -1,
    head_dim_qk: Optional[int] = MLA_HEAD_DIM_QK,
    head_dim_v: Optional[int] = MLA_HEAD_DIM_V,
    mask_mode: Optional[Union[MaskMode, int]] = MaskMode.NO_MASK,
    layout_q: Optional[str] = "TND",
):
    # 处理所有 tensor 都为 None 的情况
    return mixed_quant_flash_mla_metadata(
        cache_seqlens,
        num_heads_q,
        num_heads_kv,
        quant_mode,
        cu_seqlens_q,
        seqused_q,
        max_seqlen_q,
        max_seqlen_kv,
        head_dim_qk,
        head_dim_v,
        mask_mode,
        layout_q,
    )


@impl(get_as_library(), "mixed_quant_flash_mla", "PrivateUse1")
def mixed_quant_flash_mla(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    q_descale: Optional[torch.Tensor],
    k_descale: torch.Tensor,
    block_table: torch.Tensor = None,
    cache_seqlens: torch.Tensor = None,
    quant_mode: Union[QuantMode, int] = 3,
    *,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    attn_mask: Optional[torch.Tensor] = None,
    metadata: Optional[torch.Tensor] = None,
    q_rope: Optional[torch.Tensor] = None,
    k_rope: Optional[torch.Tensor] = None,
    head_dim_v: Optional[int] = MLA_HEAD_DIM_V,
    softmax_scale: Optional[float] = None,
    mask_mode: Optional[Union[MaskMode, int]] = MaskMode.NO_MASK,
    max_seqlen_q: Optional[int] = -1,
    max_seqlen_kv: Optional[int] = -1,
    layout_q: Optional[str] = "TND",
    layout_kv: Optional[str] = "PA_BNBD",
    layout_out: Optional[str] = "TND",
    return_softmax_lse: Optional[bool] = False,
):
    """
    dispatcher implementation for NPU.
    'PrivateUse1' is the combine key for custom NPU backends.
    """
    _check_required_mla_parameters(
        q,
        k_cache,
        q_descale,
        k_descale,
        block_table,
        cache_seqlens,
        quant_mode,
        cu_seqlens_q,
        attn_mask,
        metadata,
        mask_mode,
        layout_q,
        layout_kv,
        layout_out,
    )
    if quant_mode != QuantMode.A16C4_Q_BF16_KV_FP4_E2M1_PER_BLOCK:
        raise ValueError(f"Only A16C4 quant_mode=3 is supported, got {quant_mode}")
    quant_mode = _resolve_quant_mode(quant_mode)
    mask_mode = _resolve_mask_mode(mask_mode)
    if head_dim_v is None:
        head_dim_v = MLA_HEAD_DIM_V
    cu_seqlens_q = _normalize_optional_tensor(cu_seqlens_q)
    seqused_q = _normalize_optional_tensor(seqused_q)
    q_rope = _normalize_optional_tensor(q_rope)
    k_rope = _normalize_optional_tensor(k_rope)

    attn_mask = _normalize_optional_tensor(attn_mask)
    _check_a16c4_parameters(
        q,
        k_cache,
        k_descale,
        q_rope,
        k_rope,
        attn_mask,
        head_dim_v,
        mask_mode,
        max_seqlen_q,
        max_seqlen_kv,
        layout_q,
        layout_kv,
        layout_out,
    )
    _check_a16c4_sequence_parameters(
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        seqused_q,
        metadata,
        max_seqlen_kv,
    )
    for name, tensor in (
        ("k_cache", k_cache),
        ("k_descale", k_descale),
        ("block_table", block_table),
        ("cache_seqlens", cache_seqlens),
        ("cu_seqlens_q", cu_seqlens_q),
        ("metadata", metadata),
        ("k_rope", k_rope),
        ("seqused_q", seqused_q),
    ):
        torch._check(
            tensor is None or tensor.device == q.device,
            lambda name=name: f"{name} must be on the same device as q",
        )

    # Prevent empty outputs from being short-circuited by the framework before
    # host tiling validation. QFA applies the same guard to output-related dims.
    # Rank errors remain the responsibility of the C++ checker.
    if q.dim() >= 2:
        torch._check(
            all(size > 0 for size in (q.size(0), q.size(1), head_dim_v)),
            lambda: (
                "The output-related dims T/N of q and head_dim_v must be greater than 0, "
                f"but got q.shape={tuple(q.shape)}, head_dim_v={head_dim_v}"
            ),
        )
    softmax_scale = _resolve_softmax_scale(q, softmax_scale)

    op_module = mixed_quant_flash_mla_op_builder.load()
    return op_module.mixed_quant_flash_mla(
        q,
        k_cache,
        q_descale,
        k_descale,
        block_table,
        cache_seqlens,
        quant_mode,
        cu_seqlens_q,
        seqused_q,
        attn_mask,
        metadata,
        q_rope,
        k_rope,
        head_dim_v,
        softmax_scale,
        mask_mode,
        max_seqlen_q,
        max_seqlen_kv,
        layout_q,
        layout_kv,
        layout_out,
        return_softmax_lse,
    )


mixed_quant_flash_mla = torch.ops.cann_ops_transformer.mixed_quant_flash_mla
mixed_quant_flash_mla_metadata = (
    torch.ops.cann_ops_transformer.mixed_quant_flash_mla_metadata
)

# 绑定在最终导出的公开对象上，供 `ops.mixed_quant_flash_mla.QuantMode` 等方式调用。
mixed_quant_flash_mla.QuantMode = QuantMode
mixed_quant_flash_mla.MaskMode = MaskMode
mixed_quant_flash_mla_metadata.QuantMode = QuantMode
mixed_quant_flash_mla_metadata.MaskMode = MaskMode
