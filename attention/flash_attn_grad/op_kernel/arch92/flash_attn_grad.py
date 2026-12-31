# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""FlashAttnGrad arch92 public ABI; dispatch only the ordinary non-deterministic GS1S2 kernel."""

import os
import sys
import pypto_pro.language as pl

_KERNEL_DIR = os.path.dirname(os.path.abspath(__file__))
if _KERNEL_DIR not in sys.path:
    sys.path.insert(0, _KERNEL_DIR)
from fag_kernel import flash_attn_grad_arch92
from fag_tiling import FlashAttnGradTilingData, FlashAttnGradTilingKey, Tmpl
from fag_common import QKDXV_RES_READY, QKDXV_RES_RELEASE
from fag_common import CUBE_BASEM, CUBE_BASEN, TILE_D, TILE_M, TILE_N


@pl.jit(
    auto_mutex=True, tiling_key=FlashAttnGradTilingKey, datatype={"q": "input_dtype"}
)
def flash_attn_grad(
    # 输入顺序严格对齐 op_host/flash_attn_grad_def.cpp 的 Input() 声明
    q: pl.Ptr[pl.DT_UINT8],
    k: pl.Ptr[pl.DT_UINT8],
    v: pl.Ptr[pl.DT_UINT8],
    dout: pl.Ptr[pl.DT_UINT8],
    attn_out: pl.Ptr[pl.DT_UINT8],
    softmax_lse: pl.Ptr[pl.DT_UINT8],
    cu_seqlens_q: pl.Ptr[pl.DT_UINT8],
    cu_seqlens_kv: pl.Ptr[pl.DT_UINT8],
    seqused_q: pl.Ptr[pl.DT_UINT8],
    seqused_kv: pl.Ptr[pl.DT_UINT8],
    sinks: pl.Ptr[pl.DT_UINT8],
    attn_mask: pl.Ptr[pl.DT_UINT8],
    metadata: pl.Ptr[pl.DT_UINT8],
    seed: pl.Ptr[pl.DT_UINT8],
    offset: pl.Ptr[pl.DT_UINT8],
    dq: pl.Ptr[pl.DT_UINT8],
    dk: pl.Ptr[pl.DT_UINT8],
    dv: pl.Ptr[pl.DT_UINT8],
    dsink: pl.Ptr[pl.DT_UINT8],
    workspace: pl.Ptr[pl.DT_UINT8],
    tiling: FlashAttnGradTilingData,
):
    # todo:后续根据条件选择kernel入口
    flash_attn_grad_arch92(
        q,
        k,
        v,
        dout,
        attn_out,
        softmax_lse,
        cu_seqlens_q,
        cu_seqlens_kv,
        seqused_q,
        seqused_kv,
        attn_mask,
        metadata,
        sinks,
        seed,
        offset,
        dq,
        dk,
        dv,
        dsink,
        workspace,
        tiling,
        d_align,
        dv_align,
        swizzle,
        deter,
        sink,
    )
