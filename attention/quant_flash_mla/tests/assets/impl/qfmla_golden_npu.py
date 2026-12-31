#!/usr/bin/python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Optional FP8/HiFP8 composed reference; imports NPU support only on use."""

import logging
import torch

logger = logging.getLogger(__name__)


def fp8_matmul(left, right):
    """Raw FP8 product using unit E8M0 scales; MLA descales stay outside."""
    import torch_npu

    m, k = left.shape
    if right.ndim != 2 or right.shape[0] != k:
        raise ValueError("NPU smallop requires compatible rank-2 matrices")
    n = right.shape[1]
    # Pad only temporary operands, never the actual TTK inputs.
    mp, kp, np = ((m + 63) // 64 * 64, (k + 63) // 64 * 64, (n + 31) // 32 * 32)
    a = torch.zeros((mp, kp), dtype=torch.float32)
    b = torch.zeros((kp, np), dtype=torch.float32)
    a[:m, :k] = left.cpu()
    b[:k, :n] = right.cpu()
    a = a.to(torch.float8_e4m3fn).npu()
    b = b.to(torch.float8_e4m3fn).npu()
    # E8M0 byte 127 represents 2**0. Match QFA group32 scale packing.
    sa = torch.full((mp, kp // 64, 2), 127, dtype=torch.uint8).npu()
    sb = torch.full((kp // 64, np, 2), 127, dtype=torch.uint8).npu()
    out = torch_npu.npu_quant_matmul(
        a,
        b,
        sb,
        pertoken_scale=sa,
        output_dtype=torch.float32,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        scale_dtype=torch_npu.float8_e8m0fnu,
        group_sizes=[1, 1, 32],
    )
    return out[:m, :n].cpu()


def hif8_matmul(left, right):
    """HiFP8 product with unit FP32 scales, without E4M3 conversion."""
    import torch_npu
    import generate_hifloat8_data as codec

    m, k = left.shape
    if right.ndim != 2 or right.shape[0] != k:
        raise ValueError("NPU smallop requires compatible rank-2 matrices")
    n = right.shape[1]
    mp, kp, np = ((m + 63) // 64 * 64, (k + 63) // 64 * 64, (n + 31) // 32 * 32)
    a = torch.zeros((mp, kp), dtype=torch.uint8)
    b = torch.zeros((kp, np), dtype=torch.uint8)
    # The shared engine already decoded Q/K/V and quantized P. Re-encoding
    # these representable HiFP8 values preserves their finite byte semantics.
    a[:m, :k] = codec.trans_float_tensor_to_hifuint8(
        left.cpu().float().contiguous(), round_mode="round", over_mode=True
    )
    b[:k, :n] = codec.trans_float_tensor_to_hifuint8(
        right.cpu().float().contiguous(), round_mode="round", over_mode=True
    )
    out = torch_npu.npu_quant_matmul(
        a.npu(),
        b.npu(),
        torch.ones(np, dtype=torch.float32).npu(),
        pertoken_scale=torch.ones(mp, dtype=torch.float32).npu(),
        output_dtype=torch.float32,
        x1_dtype=torch_npu.hifloat8,
        x2_dtype=torch_npu.hifloat8,
    )
    return out[:m, :n].cpu()


def _npu_exp(tensor):
    """Use device Exp rounding before P is quantized to FP8/HiFP8."""
    return torch.exp(tensor.npu()).to(device=tensor.device)


def run(reference, tensors, cfg, device_id=None):
    """Generate target-device metadata and execute the shared online reference."""
    import torch_npu  # Registers torch.npu and the quantized matmul operator.

    if reference.QFMLA_QUANT_MODE not in (0, 1):
        raise ValueError("npu_smallop supports quant_mode=0 (HiFP8) and 1 (FP8 E4M3FN)")
    if not torch.npu.is_available():
        raise RuntimeError("npu_smallop requires an available NPU")
    if device_id is None:
        device_id = int(torch.npu.current_device())
    else:
        device_id = int(device_id)
        torch.npu.set_device(device_id)
    if not any(cfg["cache_seqlens_vals"]):
        # No attention tasks exist. Match the existing reference's empty-KV
        # initialization without launching a metadata task for an empty domain.
        q, _, v = tensors[:3]
        logger.info("[NPU_SMALLOP] all KV lengths are zero; no QK/PV tasks")
        return (
            torch.zeros((*q.shape[:3], v.shape[-1]), dtype=torch.float32),
            torch.full((*q.shape[:3], 1), float("inf"), dtype=torch.float32),
        )
    is_hif8 = reference.QFMLA_QUANT_MODE == 0
    if is_hif8:
        tensors = (
            tuple(reference.hif8_dequant_to_float(t) for t in tensors[:3]) + tensors[3:]
        )
    else:
        # CPU advanced indexing of Float8_e4m3fn is unavailable in some
        # supported PyTorch builds. FP32 represents finite FP8 values exactly;
        # fp8_matmul converts them back only for the NPU quantized operands.
        tensors = (
            tuple(t.to(device="cpu", dtype=torch.float32) for t in tensors[:3])
            + tensors[3:]
        )
    sections = reference._build_qfmla_section_info_by_meta(
        cfg["seqused_q_vals"],
        cfg["cache_seqlens_vals"],
        cfg["cu_seqlens_q_vals"],
    )
    logger.info(
        "[NPU_SMALLOP] metadata from device %s; quant_mode=%s m_base=%s s2_base=%s; QK/PV=npu_quant_matmul Exp=NPU",
        device_id,
        reference.QFMLA_QUANT_MODE,
        sections[0],
        sections[1],
    )
    return reference._fp8_fullquant_mla_golden_sectioned(
        *tensors,
        cfg["seqused_q_vals"],
        cfg["cache_seqlens_vals"],
        sections,
        matmul=hif8_matmul if is_hif8 else fp8_matmul,
        exp=_npu_exp,
    )
