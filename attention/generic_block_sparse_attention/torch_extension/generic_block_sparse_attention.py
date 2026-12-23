# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from enum import IntEnum
from functools import lru_cache
from typing import List, Optional, Union
import torch
from torch.library import impl
from cann_ops_transformer.op_builder import OpBuilder, get_as_library

GBSA_METADATA_SIZE = 1024
GBSA_METADATA_PREFIX_SIZE = 336
GBSA_MXFP8_CORE_CAPACITY = 38
GBSA_ARCH22_CORE_CAPACITY = 36
GBSA_Q_STRIPE_MIN_UNITS = 4096
GBSA_L2_SYNC_MIN_ROWS = 2048
GBSA_ARCH22_Q_STRIPE_MIN_UNITS = 8192
GBSA_ARCH22_L2_SYNC_MIN_ROWS = 4096
GBSA_ARCH22_L1_AUTO_MIN_HEAD_DIM = 129
GBSA_ARCH22_INT8_MAX_GROUP_SIZE = 16
GBSA_ARCH35_NONQUANT_MAX_HEAD_DIM = 256
GBSA_L1_MAX_PARTIAL_WORKSPACE_BYTES = 256 * 1024 * 1024
GBSA_METADATA_OP_NAME = "generic_block_sparse_attention_metadata"


class MaskMode(IntEnum):
    """mask_mode 取值，与 aclnn maskType 一致。可直接当 int 传入。"""

    NO_MASK = 0
    CAUSAL = 1
    WINDOW = 2
    UNION = 3


class QuantMode(IntEnum):
    """quant_mode 取值，与 aclnn quantType 一致。可直接当 int 传入。"""

    NO_QUANT = 0
    FP8_E4M3_STATIC_PER_GROUP = 1
    FP8_E4M3_DYNAMIC_MX = 2
    FP4_E2M1_DYNAMIC_OCP = 3
    FP4_E2M1_DYNAMIC_CX = 4
    FP8_E4M3_STATIC_CAST_P = 5
    MXFP8_E4M3_PER_CHANNEL_V = 6
    INT8_FULL_QUANT = 7  # A2/A3: dtype=int8, all four scales supplied by the caller.
    Q_FP8_PER_TENSOR_KV_FP4_PER_TOKEN_PER_GROUP = 8


class ResidualBlockMode(IntEnum):
    """residual_block_mode 取值，与 aclnn residualBlockMode 一致。可直接当 int 传入。"""

    # 尾块是否参与计算由sparseBlockIdx确定
    MARKED_BY_SPARSE_BLK_IDX = 0
    # 不完整的尾块一定参与计算，但不包含在sparseBlockIdx中
    INCOMPLETE_BLK_KEPT_BUT_NOT_IN_SPARSE_BLK_IDX = 1


class _ScheduleArch(IntEnum):
    LEGACY = 0
    ARCH22 = 1
    ARCH35 = 2


_ARCH35_ONLY_QUANT = (
    QuantMode.MXFP8_E4M3_PER_CHANNEL_V,
    QuantMode.FP4_E2M1_DYNAMIC_CX,
    QuantMode.Q_FP8_PER_TENSOR_KV_FP4_PER_TOKEN_PER_GROUP,
)


@lru_cache(maxsize=None)
def _npu_schedule_arch(device_index: int) -> _ScheduleArch:
    """Cache only successful queries for a concrete NPU index."""
    name = torch.npu.get_device_properties(device_index).name.upper()
    # 910_95 is an Arch35 alias, while 910B and 910_93 are Arch22.
    if name.startswith(("ASCEND950", "ASCEND350")) or "910_95" in name:
        return _ScheduleArch.ARCH35
    if name.startswith(("ASCEND910B", "ASCEND910_93")):
        return _ScheduleArch.ARCH22
    if name.startswith(("ASCEND960DT", "ASCEND960PR")):
        return _ScheduleArch.LEGACY
    raise ValueError(f"Unsupported GBSA device {name!r} on npu:{device_index}")


def _get_schedule_arch(sparse_block_idx, quant_mode) -> _ScheduleArch:
    """Resolve the device that will own the metadata, including FakeTensor targets."""
    fake_device = getattr(sparse_block_idx, "fake_device", None)
    device = fake_device if fake_device is not None else sparse_block_idx.device
    npu = getattr(torch, "npu", None)
    if device.type in ("npu", "privateuseone") and npu is not None:
        if fake_device is None or npu.is_available():
            index = device.index if device.index is not None else npu.current_device()
            return _npu_schedule_arch(index)

    # Offline shape inference can infer a target only for single-architecture modes.
    if quant_mode in _ARCH35_ONLY_QUANT:
        return _ScheduleArch.ARCH35
    if quant_mode == QuantMode.INT8_FULL_QUANT:
        return _ScheduleArch.ARCH22
    raise RuntimeError(
        f"GBSA metadata requires a target NPU for quant_mode={quant_mode}, "
        f"got sparse_block_idx on {device} without an available NPU target"
    )


def _uses_unified_metadata(quant_mode, mask_mode, arch) -> bool:
    """Mirror GbsaSchedule::UsesUnifiedSections in gbsa_schedule_profile.h."""
    if quant_mode in _ARCH35_ONLY_QUANT:
        return mask_mode != MaskMode.UNION
    if arch == _ScheduleArch.ARCH35:
        return quant_mode in (QuantMode.NO_QUANT, QuantMode.FP8_E4M3_STATIC_CAST_P)
    if arch == _ScheduleArch.ARCH22:
        return quant_mode == QuantMode.NO_QUANT or (
            quant_mode == QuantMode.INT8_FULL_QUANT and mask_mode != MaskMode.UNION
        )
    return False


def _partial_budget_cap_slots(
    group_size: int, head_dim: int, q_unit_tokens: int
) -> int:
    if group_size <= 0 or head_dim <= 0 or q_unit_tokens <= 0:
        return 0
    partial_rows = group_size * q_unit_tokens
    split32_half = ((partial_rows + 31) // 32) * 16
    bank0_rows = (
        min(partial_rows, split32_half)
        if q_unit_tokens > 1
        else (partial_rows + 1) // 2
    )
    o_stride = ((head_dim + 15) // 16) * 16
    lse_sub_stride = ((bank0_rows + 7) // 8) * 8
    bytes_per_slot = partial_rows * o_stride * 4 + 2 * lse_sub_stride * 4
    return (
        0
        if bytes_per_slot <= 0
        else GBSA_L1_MAX_PARTIAL_WORKSPACE_BYTES // bytes_per_slot
    )


def _check_arch22_int8_shape(
    num_heads_q, num_heads_kv, head_dim, block_shape, mask_mode
):
    torch._check(
        (head_dim == 128) | (head_dim == 256),
        lambda: "A2/A3 INT8 head_dim must be 128 or 256",
    )
    torch._check(
        (num_heads_q > 0)
        & (num_heads_q <= GBSA_ARCH22_INT8_MAX_GROUP_SIZE * num_heads_kv),
        lambda: "A2/A3 INT8 requires positive head counts and group size <= 16",
    )
    torch._check(
        num_heads_q % num_heads_kv == 0,
        lambda: "A2/A3 INT8 num_heads_q must be divisible by num_heads_kv",
    )
    torch._check(
        len(block_shape) == 2
        and block_shape[0] == 1
        and block_shape[1] in (4, 8, 16, 32, 64, 128),
        lambda: "A2/A3 INT8 requires block_shape=[1, Y] with Y in {4, 8, 16, 32, 64, 128}",
    )
    torch._check(mask_mode in (0, 1), lambda: "A2/A3 INT8 mask_mode must be 0 or 1")


def _metadata_capacity(
    sparse_block_idx,
    cu_seqlens_q,
    seqused_q,
    num_heads_q,
    num_heads_kv,
    head_dim,
    block_shape,
    layout_q,
    max_seqlen_q,
    mask_mode,
    quant_mode,
):
    """Compute the INT32 output length from the target architecture and input shapes."""
    q = int(QuantMode.NO_QUANT) if quant_mode is None else int(quant_mode)
    m = int(MaskMode.CAUSAL) if mask_mode is None else int(mask_mode)
    arch = _get_schedule_arch(sparse_block_idx, q)
    if arch == _ScheduleArch.ARCH22 and q == QuantMode.INT8_FULL_QUANT:
        _check_arch22_int8_shape(num_heads_q, num_heads_kv, head_dim, block_shape, m)
    if arch == _ScheduleArch.ARCH35 and q == QuantMode.NO_QUANT:
        torch._check(
            (head_dim >= 1) & (head_dim <= GBSA_ARCH35_NONQUANT_MAX_HEAD_DIM),
            lambda: f"Ascend 950 non-quant head_dim must be in [1, {GBSA_ARCH35_NONQUANT_MAX_HEAD_DIM}], got {head_dim}",
        )
    if not _uses_unified_metadata(q, m, arch):
        return GBSA_METADATA_SIZE
    is_union = m == int(MaskMode.UNION)
    is_arch22_unified = arch == _ScheduleArch.ARCH22 and q not in _ARCH35_ONLY_QUANT
    if is_arch22_unified:
        allow_l1 = (
            q == int(QuantMode.NO_QUANT)
            and not is_union
            and head_dim >= GBSA_ARCH22_L1_AUTO_MIN_HEAD_DIM
        )
        l1_max_block_shape_y = 0
    else:
        allow_l1 = q != int(QuantMode.Q_FP8_PER_TENSOR_KV_FP4_PER_TOKEN_PER_GROUP)
        if q == int(QuantMode.MXFP8_E4M3_PER_CHANNEL_V):
            l1_max_block_shape_y = 16
        elif q == int(QuantMode.FP4_E2M1_DYNAMIC_CX):
            l1_max_block_shape_y = 8
        elif q == int(QuantMode.FP8_E4M3_STATIC_CAST_P):
            l1_max_block_shape_y = 8 if is_union else 16
        elif q == int(QuantMode.NO_QUANT):
            l1_max_block_shape_y = 8 if is_union else 32
        else:
            l1_max_block_shape_y = 0
    torch._check(num_heads_kv > 0)
    if layout_q is None or layout_q == "TND":
        if cu_seqlens_q is None or cu_seqlens_q.ndim != 1:
            raise ValueError("TND metadata requires a one-dimensional cu_seqlens_q")
        batch = cu_seqlens_q.shape[0] - 1
        torch._check(batch >= 0)
    elif is_union:
        if layout_q not in ("BNSD", "BSND"):
            raise ValueError("Batched union metadata requires BNSD or BSND")
        if seqused_q is None or seqused_q.ndim != 1:
            raise ValueError(
                "Batched union metadata requires a one-dimensional seqused_q"
            )
        batch = seqused_q.shape[0]
        torch._check(batch >= 0)
    else:
        if (
            layout_q not in ("BNSD", "BSND")
            or max_seqlen_q is None
            or max_seqlen_q <= 0
        ):
            raise ValueError(
                "Batched metadata requires BNSD or BSND and a positive max_seqlen_q"
            )
        torch._check(sparse_block_idx.ndim == 3)
        torch._check(sparse_block_idx.shape[1] % max_seqlen_q == 0)
        batch = sparse_block_idx.shape[1] // max_seqlen_q
    # Whole rows need 1 word/cut, split rows 2 + combine.
    cuts = (
        (GBSA_ARCH22_CORE_CAPACITY - 1)
        if is_arch22_unified
        else (GBSA_MXFP8_CORE_CAPACITY - 1)
    )
    block_shape_y = (
        int(block_shape[1])
        if block_shape and len(block_shape) >= 2 and block_shape[1] > 0
        else 0
    )
    can_use_l1 = allow_l1 and (
        block_shape_y == 0
        or l1_max_block_shape_y == 0
        or block_shape_y <= l1_max_block_shape_y
    )
    l2_slots = 5 + 6 * cuts
    section_slots = max(l2_slots, 8 * (10 + cuts)) if can_use_l1 else l2_slots

    unit = (
        int(block_shape[0])
        if is_union and block_shape and len(block_shape) >= 1 and block_shape[0] > 0
        else (8 if is_union else 1)
    )
    q_stripe_min = (
        GBSA_ARCH22_Q_STRIPE_MIN_UNITS if is_arch22_unified else GBSA_Q_STRIPE_MIN_UNITS
    )
    l2_sync_min = (
        GBSA_ARCH22_L2_SYNC_MIN_ROWS if is_arch22_unified else GBSA_L2_SYNC_MIN_ROWS
    )
    trigger_units = (q_stripe_min + unit - 1) // unit
    min_l2_width = (l2_sync_min + unit - 1) // unit
    may_have_causal_front = m == int(MaskMode.CAUSAL)

    total_q_units = sparse_block_idx.shape[1] if sparse_block_idx.ndim >= 2 else 0
    if max_seqlen_q is not None and max_seqlen_q > 0:
        q_bound_units = (max_seqlen_q + unit - 1) // unit
    else:
        q_bound_units = total_q_units

    total_stripes = batch
    if q_bound_units > trigger_units and (may_have_causal_front or can_use_l1):
        min_width = min_l2_width
        if can_use_l1:
            group_size = num_heads_q // num_heads_kv
            budget_cap = _partial_budget_cap_slots(group_size, head_dim, unit)
            min_l1_width = (
                min(trigger_units, budget_cap) if budget_cap > 0 else trigger_units
            )
            min_width = (
                min(min_l2_width, min_l1_width)
                if may_have_causal_front
                else min_l1_width
            )
        min_width = max(1, min_width)
        seam_extra = 1 if (may_have_causal_front and can_use_l1) else 0
        per_batch_total = batch * ((q_bound_units - 1) // min_width + 1 + seam_extra)
        if total_q_units > 0:
            sum_bound = total_q_units // min_width + (1 + seam_extra) * batch
            total_stripes = torch.sym_min(per_batch_total, sum_bound)
        else:
            total_stripes = per_batch_total

    capacity = GBSA_METADATA_PREFIX_SIZE + total_stripes * num_heads_kv * section_slots
    torch._check(capacity <= torch.iinfo(torch.int64).max // 4)
    return torch.sym_max(GBSA_METADATA_SIZE, capacity)


class GenericBlockSparseAttentionOpBuilder(OpBuilder):
    def __init__(self):
        super().__init__("generic_block_sparse_attention", category="attention")

    def sources(self):
        return ["csrc/attention/generic_block_sparse_attention.cpp"]

    def schema(self):
        return [
            "generic_block_sparse_attention_metadata("
            "Tensor sparse_block_idx, Tensor sparse_block_count, "
            "int num_heads_q, int num_heads_kv, int head_dim, "
            "int[] block_shape, *, Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_kv=None, "
            "Tensor? seqused_q=None, Tensor? seqused_kv=None, "
            "int? max_seqlen_q=-1, int? max_seqlen_kv=-1, "
            'str? layout_q="TND", str? layout_kv="PA_BBND", int layout_sparse_pattern=4, '
            "int? mask_mode=1, int? quant_mode=0, int? softmax_precision=1, "
            "int? win_left=-1, int? win_right=-1, "
            "int? residual_block_mode=0, bool is_consistent_topk=False) -> Tensor",
            "generic_block_sparse_attention("
            "Tensor q, Tensor k, Tensor v, "
            "Tensor sparse_block_idx, Tensor sparse_block_count, "
            "int[] block_shape, *, "
            "Tensor? metadata=None, "
            "Tensor? attn_mask=None, "
            "Tensor? q_dequant_scale=None, "
            "Tensor? k_dequant_scale=None, "
            "Tensor? v_dequant_scale=None, "
            "Tensor? p_quant_scale=None, "
            "Tensor? cu_seqlens_q=None, "
            "Tensor? cu_seqlens_kv=None, "
            "Tensor? seqused_q=None, "
            "Tensor? seqused_kv=None, "
            "Tensor? block_table=None, "
            'str layout_q="TND", '
            'str layout_kv="PA_BBND", '
            "int layout_sparse_pattern=4, "
            "float softmax_scale=0.0, "
            "int mask_mode=1, "
            "int quant_mode=0, "
            "float dst_type_max=0.0, "
            "int softmax_precision=1, "
            "int win_left=-1, "
            "int win_right=-1, "
            "bool return_softmax_lse=False, "
            "int residual_block_mode=0, "
            "bool is_consistent_topk=False, "
            "ScalarType? attention_out_dtype=None"
            ") -> (Tensor, Tensor)",
        ]

    def register_meta(self):
        @torch.library.register_fake("cann_ops_transformer::" + GBSA_METADATA_OP_NAME)
        def generic_block_sparse_attention_metadata_meta(
            sparse_block_idx: torch.Tensor,
            sparse_block_count: torch.Tensor,
            num_heads_q: int,
            num_heads_kv: int,
            head_dim: int,
            block_shape: List[int],
            *,
            cu_seqlens_q: Optional[torch.Tensor] = None,
            cu_seqlens_kv: Optional[torch.Tensor] = None,
            seqused_q: Optional[torch.Tensor] = None,
            seqused_kv: Optional[torch.Tensor] = None,
            max_seqlen_q: Optional[int] = -1,
            max_seqlen_kv: Optional[int] = -1,
            layout_q: Optional[str] = "TND",
            layout_kv: Optional[str] = "PA_BBND",
            layout_sparse_pattern: Optional[int] = 4,
            mask_mode: Optional[Union[MaskMode, int]] = MaskMode.CAUSAL,
            quant_mode: Optional[Union[QuantMode, int]] = QuantMode.NO_QUANT,
            softmax_precision: Optional[int] = 1,
            win_left: Optional[int] = -1,
            win_right: Optional[int] = -1,
            residual_block_mode: Optional[
                Union[ResidualBlockMode, int]
            ] = ResidualBlockMode.MARKED_BY_SPARSE_BLK_IDX,
            is_consistent_topk: Optional[bool] = False,
        ):
            capacity = _metadata_capacity(
                sparse_block_idx,
                cu_seqlens_q,
                seqused_q,
                num_heads_q,
                num_heads_kv,
                head_dim,
                block_shape,
                layout_q,
                max_seqlen_q,
                mask_mode,
                quant_mode,
            )
            return sparse_block_idx.new_empty((capacity,), dtype=torch.int32)

        @impl(get_as_library(), self.name, "Meta")
        def generic_block_sparse_attention_meta(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            sparse_block_idx: torch.Tensor,
            sparse_block_count: torch.Tensor,
            block_shape: List[int],
            *,
            metadata: Optional[torch.Tensor] = None,
            attn_mask: Optional[torch.Tensor] = None,
            q_dequant_scale: Optional[torch.Tensor] = None,
            k_dequant_scale: Optional[torch.Tensor] = None,
            v_dequant_scale: Optional[torch.Tensor] = None,
            p_quant_scale: Optional[torch.Tensor] = None,
            cu_seqlens_q: Optional[torch.Tensor] = None,
            cu_seqlens_kv: Optional[torch.Tensor] = None,
            seqused_q: Optional[torch.Tensor] = None,
            seqused_kv: Optional[torch.Tensor] = None,
            block_table: Optional[torch.Tensor] = None,
            layout_q: Optional[str] = "TND",
            layout_kv: Optional[str] = "PA_BBND",
            layout_sparse_pattern: Optional[int] = 4,
            softmax_scale: Optional[float] = 0.0,
            mask_mode: Optional[Union[MaskMode, int]] = MaskMode.CAUSAL,
            quant_mode: Optional[Union[QuantMode, int]] = QuantMode.NO_QUANT,
            dst_type_max: Optional[float] = 0.0,
            softmax_precision: Optional[int] = 1,
            win_left: Optional[int] = -1,
            win_right: Optional[int] = -1,
            return_softmax_lse: Optional[bool] = False,
            residual_block_mode: Optional[
                Union[ResidualBlockMode, int]
            ] = ResidualBlockMode.MARKED_BY_SPARSE_BLK_IDX,
            is_consistent_topk: Optional[bool] = False,
            attention_out_dtype: Optional[torch.dtype] = None,
        ):
            if quant_mode == QuantMode.INT8_FULL_QUANT:
                q_heads = q.size(1 if layout_q == "BNSD" else -2)
                kv_heads = k.size(1 if layout_kv in ("BNSD", "PA_BNBD") else -2)
                _check_arch22_int8_shape(
                    q_heads, kv_heads, q.size(-1), block_shape, mask_mode
                )
            is_a4c4 = quant_mode == QuantMode.FP4_E2M1_DYNAMIC_CX
            is_q_fp8_kv_fp4 = (
                quant_mode == QuantMode.Q_FP8_PER_TENSOR_KV_FP4_PER_TOKEN_PER_GROUP
            )
            if is_q_fp8_kv_fp4:
                if k.dtype != v.dtype:
                    raise ValueError(
                        "quant_mode=8 requires K and V to have the same dtype"
                    )
                if k_dequant_scale is None:
                    raise ValueError("quant_mode=8 requires k_dequant_scale")
                if v_dequant_scale is None:
                    raise ValueError("quant_mode=8 requires v_dequant_scale")

            # 与 C++ 实现保持一致：quant_mode != NO_QUANT 时 attention_out_dtype 必填
            if attention_out_dtype is not None:
                out_dtype = attention_out_dtype
            elif quant_mode == QuantMode.NO_QUANT:
                out_dtype = q.dtype
            else:
                raise ValueError(
                    "attention_out_dtype must be specified when quant_mode != NO_QUANT"
                )

            output_shape = list(q.shape)
            if is_a4c4:
                for name, scale in (
                    ("q_dequant_scale", q_dequant_scale),
                    ("k_dequant_scale", k_dequant_scale),
                    ("v_dequant_scale", v_dequant_scale),
                ):
                    if scale is None:
                        raise ValueError(f"quant_mode={quant_mode} requires {name}")
                if not output_shape:
                    raise ValueError(
                        "FP4 output allocation requires Q to have at least one dimension"
                    )
                output_shape[-1] *= 2
            if return_softmax_lse:
                min_rank = 2 if layout_q == "TND" else 3
                if q.dim() < min_rank:
                    raise ValueError(
                        f"Q rank must be at least {min_rank} to allocate softmax_lse"
                    )
            attn = q.new_empty(output_shape, dtype=out_dtype)
            if return_softmax_lse:
                # 与 C++ GenericBlockSparseAttention LSE 分配一致
                if layout_q == "TND":
                    lse_shape = (q.size(0), q.size(1), 1)
                elif layout_q == "BNSD":
                    lse_shape = (q.size(0), q.size(1), q.size(2), 1)
                else:
                    # BSND
                    lse_shape = (q.size(0), q.size(2), q.size(1), 1)
                lse = q.new_empty(lse_shape, dtype=torch.float32)
            else:
                lse = q.new_empty((0,), dtype=torch.float32)
            return attn, lse


generic_block_sparse_attention_op_builder = GenericBlockSparseAttentionOpBuilder()
generic_block_sparse_attention_op_builder._ensure_initialized()


@impl(get_as_library(), GBSA_METADATA_OP_NAME, "PrivateUse1")
def generic_block_sparse_attention_metadata(
    sparse_block_idx: torch.Tensor,
    sparse_block_count: torch.Tensor,
    num_heads_q: int,
    num_heads_kv: int,
    head_dim: int,
    block_shape: List[int],
    *,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_kv: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_kv: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = -1,
    max_seqlen_kv: Optional[int] = -1,
    layout_q: Optional[str] = "TND",
    layout_kv: Optional[str] = "PA_BBND",
    layout_sparse_pattern: Optional[int] = 4,
    mask_mode: Optional[Union[MaskMode, int]] = MaskMode.CAUSAL,
    quant_mode: Optional[Union[QuantMode, int]] = QuantMode.NO_QUANT,
    softmax_precision: Optional[int] = 1,
    win_left: Optional[int] = -1,
    win_right: Optional[int] = -1,
    residual_block_mode: Optional[
        Union[ResidualBlockMode, int]
    ] = ResidualBlockMode.MARKED_BY_SPARSE_BLK_IDX,
    is_consistent_topk: Optional[bool] = False,
):
    max_seqlen_q = -1 if max_seqlen_q is None else max_seqlen_q
    max_seqlen_kv = -1 if max_seqlen_kv is None else max_seqlen_kv
    layout_sparse_pattern = (
        4 if layout_sparse_pattern is None else layout_sparse_pattern
    )
    layout_q = "TND" if layout_q is None else layout_q
    layout_kv = "PA_BBND" if layout_kv is None else layout_kv
    mask_mode = int(MaskMode.CAUSAL) if mask_mode is None else int(mask_mode)
    quant_mode = int(QuantMode.NO_QUANT) if quant_mode is None else int(quant_mode)
    residual_block_mode = (
        int(ResidualBlockMode.MARKED_BY_SPARSE_BLK_IDX)
        if residual_block_mode is None
        else int(residual_block_mode)
    )
    softmax_precision = 1 if softmax_precision is None else softmax_precision
    win_left = -1 if win_left is None else win_left
    win_right = -1 if win_right is None else win_right
    capacity = _metadata_capacity(
        sparse_block_idx,
        cu_seqlens_q,
        seqused_q,
        num_heads_q,
        num_heads_kv,
        head_dim,
        block_shape,
        layout_q,
        max_seqlen_q,
        mask_mode,
        quant_mode,
    )
    op_module = generic_block_sparse_attention_op_builder.load()
    output = sparse_block_idx.new_empty((capacity,), dtype=torch.int32)
    return op_module.generic_block_sparse_attention_metadata(
        sparse_block_idx,
        sparse_block_count,
        cu_seqlens_q,
        cu_seqlens_kv,
        seqused_q,
        seqused_kv,
        max_seqlen_q,
        max_seqlen_kv,
        num_heads_q,
        num_heads_kv,
        head_dim,
        block_shape,
        layout_q,
        layout_kv,
        layout_sparse_pattern,
        mask_mode,
        quant_mode,
        softmax_precision,
        win_left,
        win_right,
        residual_block_mode,
        is_consistent_topk,
        output,
    )


_generic_block_sparse_attention_metadata = generic_block_sparse_attention_metadata


@torch.library.register_kernel("cann_ops_transformer::" + GBSA_METADATA_OP_NAME, None)
def generic_block_sparse_attention_metadata_fallback(
    sparse_block_idx: torch.Tensor,
    sparse_block_count: torch.Tensor,
    num_heads_q: int,
    num_heads_kv: int,
    head_dim: int,
    block_shape: List[int],
    *,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_kv: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_kv: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = -1,
    max_seqlen_kv: Optional[int] = -1,
    layout_q: Optional[str] = "TND",
    layout_kv: Optional[str] = "PA_BBND",
    layout_sparse_pattern: Optional[int] = 4,
    mask_mode: Optional[Union[MaskMode, int]] = MaskMode.CAUSAL,
    quant_mode: Optional[Union[QuantMode, int]] = QuantMode.NO_QUANT,
    softmax_precision: Optional[int] = 1,
    win_left: Optional[int] = -1,
    win_right: Optional[int] = -1,
    residual_block_mode: Optional[
        Union[ResidualBlockMode, int]
    ] = ResidualBlockMode.MARKED_BY_SPARSE_BLK_IDX,
    is_consistent_topk: Optional[bool] = False,
):
    return _generic_block_sparse_attention_metadata(
        sparse_block_idx,
        sparse_block_count,
        num_heads_q,
        num_heads_kv,
        head_dim,
        block_shape,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
        seqused_q=seqused_q,
        seqused_kv=seqused_kv,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_kv=max_seqlen_kv,
        layout_sparse_pattern=layout_sparse_pattern,
        layout_q=layout_q,
        layout_kv=layout_kv,
        mask_mode=mask_mode,
        quant_mode=quant_mode,
        softmax_precision=softmax_precision,
        win_left=win_left,
        win_right=win_right,
        residual_block_mode=residual_block_mode,
        is_consistent_topk=is_consistent_topk,
    )


@impl(get_as_library(), generic_block_sparse_attention_op_builder.name, "PrivateUse1")
def generic_block_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sparse_block_idx: torch.Tensor,
    sparse_block_count: torch.Tensor,
    block_shape: List[int],
    *,
    metadata: Optional[torch.Tensor] = None,
    attn_mask: Optional[torch.Tensor] = None,
    q_dequant_scale: Optional[torch.Tensor] = None,
    k_dequant_scale: Optional[torch.Tensor] = None,
    v_dequant_scale: Optional[torch.Tensor] = None,
    p_quant_scale: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_kv: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_kv: Optional[torch.Tensor] = None,
    block_table: Optional[torch.Tensor] = None,
    layout_q: Optional[str] = "TND",
    layout_kv: Optional[str] = "PA_BBND",
    layout_sparse_pattern: Optional[int] = 4,
    softmax_scale: Optional[float] = 0.0,
    mask_mode: Optional[Union[MaskMode, int]] = MaskMode.CAUSAL,
    quant_mode: Optional[Union[QuantMode, int]] = QuantMode.NO_QUANT,
    dst_type_max: Optional[float] = 0.0,
    softmax_precision: Optional[int] = 1,
    win_left: Optional[int] = -1,
    win_right: Optional[int] = -1,
    return_softmax_lse: Optional[bool] = False,
    residual_block_mode: Optional[
        Union[ResidualBlockMode, int]
    ] = ResidualBlockMode.MARKED_BY_SPARSE_BLK_IDX,
    is_consistent_topk: Optional[bool] = False,
    attention_out_dtype: Optional[torch.dtype] = None,
):
    """Compute GBSA; quant_mode=4 (A4C4 CX) uses dst_type_max as P's CX.

    Pass 0 for the default CX=6, or a finite value in [6, 12].
    Other quantization modes require dst_type_max=0.
    """
    op_module = generic_block_sparse_attention_op_builder.load()
    return op_module.generic_block_sparse_attention(
        q,
        k,
        v,
        sparse_block_idx,
        sparse_block_count,
        block_shape,
        metadata,
        attn_mask,
        q_dequant_scale,
        k_dequant_scale,
        v_dequant_scale,
        p_quant_scale,
        cu_seqlens_q,
        cu_seqlens_kv,
        seqused_q,
        seqused_kv,
        block_table,
        layout_q,
        layout_kv,
        layout_sparse_pattern,
        softmax_scale,
        mask_mode,
        quant_mode,
        dst_type_max,
        softmax_precision,
        win_left,
        win_right,
        return_softmax_lse,
        residual_block_mode,
        is_consistent_topk,
        attention_out_dtype,
    )


generic_block_sparse_attention = (
    torch.ops.cann_ops_transformer.generic_block_sparse_attention
)
generic_block_sparse_attention_metadata = (
    torch.ops.cann_ops_transformer.generic_block_sparse_attention_metadata
)

generic_block_sparse_attention.MaskMode = MaskMode
generic_block_sparse_attention.QuantMode = QuantMode
generic_block_sparse_attention.ResidualBlockMode = ResidualBlockMode
generic_block_sparse_attention_metadata.MaskMode = MaskMode
generic_block_sparse_attention_metadata.QuantMode = QuantMode
generic_block_sparse_attention_metadata.ResidualBlockMode = ResidualBlockMode
