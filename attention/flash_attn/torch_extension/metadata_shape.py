# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
METADATA_STRIDE = 16
FAG_METADATA_SIZE = 416  # Includes the ordinary fallback flag at word 412.


def calculate_batch_size(batch_size, cu_seqlens_q, seqused_q):
    if seqused_q is not None:
        return seqused_q.size(0)
    elif cu_seqlens_q is not None and cu_seqlens_q.size(0) > 0:
        return cu_seqlens_q.size(0) - 1

    if batch_size is None:
        raise ValueError(
            "When seqused_q and cu_seqlens_q are not provided, batch_size must be provided"
        )
    elif batch_size < 0:
        raise ValueError(
            f"When seqused_q and cu_seqlens_q are not provided, "
            f"batch_size must be greater than 0, but got {batch_size}"
        )
    return batch_size


def _fag_deter_elems(
    batch_size,
    num_heads_q,
    num_heads_kv,
    max_seqlen_q,
    max_seqlen_kv,
    is_grad_enabled=False,
):
    """Bound both independent schedule extensions, including their 64-byte alignment.

    The WJF deterministic plan and LWY TND plan are generated together: the
    metadata operator must not predict the later FlashAttnGrad execution mode.
    """
    return 15 + 5904 + 15 + 518 + 32 * batch_size + 290 if is_grad_enabled else 0


def calculate_metadata_size(
    batch_size,
    num_heads_kv,
    num_heads_q=None,
    max_seqlen_q=None,
    max_seqlen_kv=None,
    is_grad_enabled=False,
    *,
    core_nums,
):
    """计算 metadata tensor 的对齐后大小"""
    align_size = 4096
    head_size = 1 * METADATA_STRIDE
    aic_num, aiv_num = core_nums
    fa_size = aic_num * METADATA_STRIDE * batch_size * num_heads_kv
    fd_size = aiv_num * METADATA_STRIDE * batch_size * num_heads_kv

    metadata_size = head_size + fa_size + fd_size
    metadata_size += FAG_METADATA_SIZE  # FAG (Flash Attn Grad) metadata size
    metadata_size += _fag_deter_elems(
        batch_size,
        num_heads_q,
        num_heads_kv,
        max_seqlen_q,
        max_seqlen_kv,
        is_grad_enabled,
    )
    return ((metadata_size + align_size - 1) // align_size) * align_size
