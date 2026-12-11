#!/usr/bin/python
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

import math

import torch


SUPPORTED_LAYOUT_QUERY = {"BSND", "TND"}
SUPPORTED_LAYOUT_KV = {"BSND", "TND", "PA_BSND"}
SUPPORTED_Q_TYPE = {torch.float16, torch.bfloat16}
SUPPORTED_G = set(range(1, 129))


def _check_actual_seq(actual_seq, B, upper_bound, name):
    # TND/动态有效长场景下，需要保证 actual_seq 与 batch 和长度约束一致。
    if actual_seq is None:
        return
    if len(actual_seq) != B:
        raise ValueError(f"{name} must have B={B} elements, got {len(actual_seq)}")
    for i, seq in enumerate(actual_seq):
        if int(seq) <= 0:
            raise ValueError(f"{name}[{i}] must be greater than 0, got {seq}")
        if upper_bound is not None and int(seq) > upper_bound:
            raise ValueError(f"{name}[{i}] must not exceed {upper_bound}, got {seq}")


def check_valid_param(params):
    # 按 sparse_flash_attention tiling 约束校验测试参数。
    if len(params) == 21:
        (
            Testcase_Name,
            layout_query,
            layout_kv,
            q_type,
            B,
            S1,
            S2,
            N1,
            N2,
            D,
            K,
            scale_value,
            sparse_block_size,
            rope_head_dim,
            sparse_mode,
            attention_mode,
            return_softmax_lse,
            block_size,
            block_num,
            actual_seq_q,
            actual_seq_kv,
        ) = params
        use_sinks = False
    else:
        (
            Testcase_Name,
            layout_query,
            layout_kv,
            q_type,
            B,
            S1,
            S2,
            N1,
            N2,
            D,
            K,
            scale_value,
            sparse_block_size,
            rope_head_dim,
            sparse_mode,
            attention_mode,
            return_softmax_lse,
            use_sinks,
            block_size,
            block_num,
            actual_seq_q,
            actual_seq_kv,
        ) = params

    if q_type not in SUPPORTED_Q_TYPE:
        raise ValueError(
            f"q_type must be torch.float16 or torch.bfloat16, got {q_type}"
        )
    if layout_query not in SUPPORTED_LAYOUT_QUERY:
        raise ValueError(
            f"layout_query must be one of {sorted(SUPPORTED_LAYOUT_QUERY)}, got {layout_query}"
        )
    if layout_kv not in SUPPORTED_LAYOUT_KV:
        raise ValueError(
            f"layout_kv must be one of {sorted(SUPPORTED_LAYOUT_KV)}, got {layout_kv}"
        )
    if layout_kv != "PA_BSND" and layout_kv != layout_query:
        raise ValueError(
            f"layout_kv ({layout_kv}) must match layout_query ({layout_query}) outside PA_BSND"
        )
    for name, value in (
        ("B", B),
        ("S1", S1),
        ("S2", S2),
        ("N1", N1),
        ("N2", N2),
        ("D", D),
        ("K", K),
    ):
        if int(value) <= 0:
            raise ValueError(f"{name} must be greater than 0, got {value}")

    if N2 != 1:
        raise ValueError(f"N2 must be 1, got {N2}")
    if N1 % N2 != 0:
        raise ValueError(f"N1 ({N1}) must be divisible by N2 ({N2})")
    if (N1 // N2) not in SUPPORTED_G:
        raise ValueError(
            f"g=N1/N2 must be one of {sorted(SUPPORTED_G)}, got {N1 // N2}"
        )
    if D != 512:
        raise ValueError(f"D must be 512, got {D}")
    if rope_head_dim != 64:
        raise ValueError(f"rope_head_dim must be 64, got {rope_head_dim}")
    if attention_mode != 2:
        raise ValueError(f"attention_mode must be 2, got {attention_mode}")
    if sparse_mode not in (0, 3):
        raise ValueError(f"sparse_mode must be 0 or 3, got {sparse_mode}")
    if (
        sparse_block_size <= 0
        or sparse_block_size > 128
        or (sparse_block_size & (sparse_block_size - 1)) != 0
    ):
        raise ValueError(
            f"sparse_block_size must be a power of two in [1, 128], got {sparse_block_size}"
        )

    max_sparse_block_count = math.ceil(S2 / sparse_block_size)
    if K > max_sparse_block_count:
        raise ValueError(
            f"K ({K}) must not exceed ceil(S2 / sparse_block_size)={max_sparse_block_count}"
        )

    if layout_query == "TND" or actual_seq_q is not None:
        _check_actual_seq(actual_seq_q, B, S1, "actual_seq_q")
    if layout_kv == "TND" or actual_seq_kv is not None:
        if layout_kv == "PA_BSND":
            _check_actual_seq(actual_seq_kv, B, None, "actual_seq_kv")
        else:
            _check_actual_seq(actual_seq_kv, B, S2, "actual_seq_kv")

    if layout_kv == "PA_BSND":
        if block_size is None or int(block_size) <= 0:
            raise ValueError("PA_BSND requires block_size to be a positive integer")
        if block_size % 16 != 0:
            raise ValueError(
                f"block_size must be a multiple of 16 in PA_BSND, got {block_size}"
            )
        if block_size % sparse_block_size != 0:
            raise ValueError(
                f"block_size ({block_size}) must be divisible by sparse_block_size ({sparse_block_size}) in PA_BSND"
            )
        if block_num is None or int(block_num) <= 0:
            raise ValueError("PA_BSND requires block_num to be a positive integer")
        if actual_seq_kv is not None:
            needed_blocks = sum(
                math.ceil(int(seq) / block_size) for seq in actual_seq_kv
            )
            if block_num < needed_blocks:
                raise ValueError(
                    f"block_num ({block_num}) is less than the required number of physical blocks ({needed_blocks})"
                )
    elif block_num is not None and int(block_num) <= 0:
        raise ValueError(
            f"block_num must be greater than 0 when provided, got {block_num}"
        )

    if scale_value <= 0:
        raise ValueError(f"scale_value must be greater than 0, got {scale_value}")
