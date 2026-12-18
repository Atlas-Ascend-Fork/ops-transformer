# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""根据当前流的可用向量核数启动 Commit，并提供 Native 导出入口。"""

import cannbotdsl
import torch
from cannbotdsl import TensorSpec, dtypes
from cannbotdsl.aot import compile_cache, export

if __package__:
    from .commit_recurrent_kda_kernel import (
        CommitRecurrentKDAKernel,
        SMALL_BATCH_HEAD_LIMIT,
        MEDIUM_BATCH_HEAD_LIMIT,
        SMALL_BATCH_ROW_BLOCK,
        TILE,
        VL,
    )
else:
    from commit_recurrent_kda_kernel import (
        CommitRecurrentKDAKernel,
        SMALL_BATCH_HEAD_LIMIT,
        MEDIUM_BATCH_HEAD_LIMIT,
        SMALL_BATCH_ROW_BLOCK,
        TILE,
        VL,
    )


def _available_vector_cores(ref: torch.Tensor) -> int:
    """Commit 只使用 AIV，取设备和当前流配额的较小值。"""
    hardware = torch.npu.get_device_properties(ref.device)
    info = cannbotdsl.get_platform_info(stream=torch.npu.current_stream(ref.device))
    if info.npu_arch != "dav-3510":
        raise ValueError("commit_recurrent_kda requires an arch35 device")
    available = min(int(hardware.vector_core_num), int(info.vector_core_num))
    if available < 1:
        raise ValueError("commit_recurrent_kda requires at least one available AIV")
    return available


def _commit_launch_blocks(batch_size: int, num_heads: int, vector_cores: int) -> int:
    """按互不重叠的检查点行块数限制启动的 AIV 数。"""
    batch_heads = batch_size * num_heads
    if batch_heads <= SMALL_BATCH_HEAD_LIMIT:
        row_block = SMALL_BATCH_ROW_BLOCK
    elif batch_heads <= MEDIUM_BATCH_HEAD_LIMIT:
        row_block = VL
    else:
        row_block = TILE
    total_items = batch_heads * (TILE // row_block)
    return min(total_items, vector_cores)


def _commit_specification():
    cp = cannbotdsl.Dim("checkpoint_span", min=1)
    us = cannbotdsl.Dim("replay_u_span", min=1)
    ks = cannbotdsl.Dim("replay_k_span", min=1)
    ds = cannbotdsl.Dim("replay_decay_span", min=1)
    b = cannbotdsl.Dim("batch", min=1)
    return (
        TensorSpec((cp,), dtypes.float32),
        TensorSpec((us,), dtypes.float32),
        TensorSpec((ks,), dtypes.float16),
        TensorSpec((ds,), dtypes.float32),
        TensorSpec((b,), dtypes.int32),
        TensorSpec((b,), dtypes.int32),
        # checkpoint、U、K、decay 的 PA 步长。
        dtypes.int64,
        dtypes.int64,
        dtypes.int64,
        dtypes.int64,
        # head 数、记录长度 S、启动核数。
        dtypes.int64,
        dtypes.int64,
        dtypes.int64,
    )


@compile_cache
def _compile_commit_kernel():
    return cannbotdsl.compile(CommitRecurrentKDAKernel().run, *_commit_specification())


def _arch35_launch_blocks(checkpoint_state, batch, heads):
    return _commit_launch_blocks(
        batch, heads, _available_vector_cores(checkpoint_state)
    )


def commit_recurrent_kda(
    checkpoint_state: torch.Tensor,
    replay_u: torch.Tensor,
    replay_k: torch.Tensor,
    replay_decay: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    state_indices: torch.Tensor,
) -> None:
    if __package__:
        from .commit_recurrent_kda_runtime import _run_commit
    else:
        from commit_recurrent_kda_runtime import _run_commit

    _run_commit(
        checkpoint_state,
        replay_u,
        replay_k,
        replay_decay,
        num_accepted_tokens,
        state_indices,
        launch_blocks=_arch35_launch_blocks,
        compiled_kernel=_compile_commit_kernel,
    )


@export("commit_recurrent_kda")
def export_commit_recurrent_kda():
    _compile_commit_kernel()
