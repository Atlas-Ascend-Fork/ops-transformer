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
import torch

logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
logger = logging.getLogger(__name__)


def check_valid_param(params):
    if params.get("q_type") not in [torch.uint8]:
        raise ValueError("q_type should be: uint8")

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
