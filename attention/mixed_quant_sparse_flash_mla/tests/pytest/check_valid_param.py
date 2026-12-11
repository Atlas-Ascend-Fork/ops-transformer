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

import logging
import math
import torch

logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
logger = logging.getLogger(__name__)


def check_valid_param(params):
    int8_kv = torch.int8 in (params.get("ori_kv_type"), params.get("cmp_kv_type"))
    if int8_kv:
        # Pure SWA passes no cmp_kv: the cmp side stays absent instead of int8.
        has_cmp_kv = params.get("cmp_kv_type") is not None
        if (
            params.get("ori_kv_type") != torch.int8
            or (has_cmp_kv and params.get("cmp_kv_type") != torch.int8)
            or (not has_cmp_kv and params.get("template_run_mode") != "SWA")
        ):
            raise ValueError("INT8 CSA requires both KV inputs to use int8")
        if params.get("q_type") not in (torch.float16, torch.bfloat16):
            raise ValueError("INT8 CSA Q must be float16 or bfloat16")
        if params.get("quant_mode") != 1:
            raise ValueError("INT8 CSA requires quant_mode=1")
        if (params.get("tile_size"), params.get("rope_head_dim")) != (64, 64):
            raise ValueError("INT8 CSA requires tile_size=64 and rope_head_dim=64")
        if params.get("template_run_mode") not in ("CSA", "SWA"):
            raise ValueError("INT8 path requires CSA or SWA template_run_mode")
        if params.get("topk_value_mode", 1) != 1:
            raise ValueError("INT8 path requires topk_value_mode=1")
        if params.get("D") != 512 or params.get("N2") != 1:
            raise ValueError("INT8 CSA requires D=512 and one KV head")
        if params.get("layout_kv") not in (params.get("layout_q"), "PA_BBND"):
            raise ValueError("INT8 CSA requires matching Q/KV layouts or PA_BBND KV")
        if params.get("batch_consistency"):
            raise ValueError("INT8 CSA does not support batch consistency")
        if params.get("ori_mask_mode") not in (0, 3, 4) or params.get(
            "cmp_mask_mode"
        ) not in (0, 3):
            raise ValueError(
                "INT8 CSA supports ori_mask_mode=0/3/4 and cmp_mask_mode=0/3"
            )
        if (
            not 1 <= params.get("cmp_ratio", 0) <= 128
            or not 1 <= params.get("N1", 0) <= 128
        ):
            raise ValueError("INT8 CSA requires cmp_ratio and Q head count in [1, 128]")
    elif params.get("q_type") not in [torch.bfloat16]:
        raise ValueError("q_type should be: bfloat16")

    if params.get("layout_q") not in ["BSND", "TND"]:
        raise ValueError(f"Unsupported Q shape: {params.get('layout_q')}")

    if params.get("layout_kv") not in ["BSND", "PA_BBND", "TND"]:
        raise ValueError(f"Unsupported KV shape: {params.get('layout_kv')}")

    if params.get("template_run_mode") not in [
        "CSA",
        "HCA",
        "SWA",
        "ORI_SPARSE",
        "ORI_CMP_SPARSE",
    ]:
        raise ValueError(
            f"Unsupported template_run_mode: {params.get('template_run_mode')}"
        )

    template_run_mode = params.get("template_run_mode")
    ori_mask_mode = params.get("ori_mask_mode")
    cmp_mask_mode = params.get("cmp_mask_mode")

    if template_run_mode in ("ORI_SPARSE", "ORI_CMP_SPARSE"):
        if ori_mask_mode != 0 and ori_mask_mode != 3 and ori_mask_mode != 4:
            raise ValueError(
                f"ori_mask_mode must be 0, 3, or 4 in ORI_SPARSE or ORI_CMP_SPARSE mode, got {ori_mask_mode}"
            )
        if cmp_mask_mode != 0 and cmp_mask_mode != 3:
            raise ValueError(
                f"cmp_mask_mode must be 0 or 3 in ORI_SPARSE or ORI_CMP_SPARSE mode, got {cmp_mask_mode}"
            )

    B = params.get("B")
    cmp_ratio = params.get("cmp_ratio")

    if params.get("layout_q") == "TND":
        cu_seqlens_q = params.get("cu_seqlens_q")
        T1 = params.get("T1")
        if cu_seqlens_q is None or T1 is None:
            raise ValueError("cu_seqlens_q and T1 are required when layout_q is TND")
        if cu_seqlens_q[-1] != T1:
            raise ValueError(
                f"Last cu_seqlens_q value ({cu_seqlens_q[-1]}) does not match T1 ({T1})"
            )
        if len(cu_seqlens_q) != B + 1:
            raise ValueError(
                f"cu_seqlens_q must have B+1 elements ({B + 1}), got {len(cu_seqlens_q)}"
            )

    if params.get("layout_kv") == "TND":
        cu_seqlens_ori_kv = params.get("cu_seqlens_ori_kv")
        if cu_seqlens_ori_kv is None:
            raise ValueError("cu_seqlens_ori_kv is required when layout_kv is TND")
        T2 = cu_seqlens_ori_kv[-1]
        if len(cu_seqlens_ori_kv) != B + 1:
            raise ValueError(
                f"cu_seqlens_ori_kv must have B+1 elements ({B + 1}), got {len(cu_seqlens_ori_kv)}"
            )
        if not all(
            cu_seqlens_ori_kv[i] <= cu_seqlens_ori_kv[i + 1]
            for i in range(len(cu_seqlens_ori_kv) - 1)
        ):
            raise ValueError(
                f"cu_seqlens_ori_kv must be non-decreasing: {cu_seqlens_ori_kv}"
            )

        cu_seqlens_cmp_kv = params.get("cu_seqlens_cmp_kv")
        if cu_seqlens_cmp_kv is not None:
            T3 = cu_seqlens_cmp_kv[-1]
            if len(cu_seqlens_cmp_kv) != B + 1:
                raise ValueError(
                    f"cu_seqlens_cmp_kv must have B+1 elements ({B + 1}), got {len(cu_seqlens_cmp_kv)}"
                )
            if not all(
                cu_seqlens_cmp_kv[i] <= cu_seqlens_cmp_kv[i + 1]
                for i in range(len(cu_seqlens_cmp_kv) - 1)
            ):
                raise ValueError(
                    f"cu_seqlens_cmp_kv must be non-decreasing: {cu_seqlens_cmp_kv}"
                )
            if params.get("quant_mode") != 4 and cmp_ratio not in (None, 1):
                expected_T3 = math.floor(T2 / cmp_ratio)
                if T3 != expected_T3:
                    raise ValueError(
                        f"cu_seqlens_cmp_kv ends at {T3}, expected {expected_T3} (T2={T2}, cmp_ratio={cmp_ratio})"
                    )
