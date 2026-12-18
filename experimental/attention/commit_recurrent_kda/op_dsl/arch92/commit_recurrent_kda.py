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
    from .commit_recurrent_kda_kernel import CommitRecurrentKDAKernel, ROW_BLOCKS
else:
    from commit_recurrent_kda_kernel import CommitRecurrentKDAKernel, ROW_BLOCKS


def _commit_specification():
    checkpoint_span = cannbotdsl.Dim("checkpoint_span", min=1)
    replay_u_span = cannbotdsl.Dim("replay_u_span", min=1)
    replay_k_span = cannbotdsl.Dim("replay_k_span", min=1)
    replay_decay_span = cannbotdsl.Dim("replay_decay_span", min=1)
    batch = cannbotdsl.Dim("batch", min=1)
    return (
        TensorSpec((checkpoint_span,), dtypes.float32),
        TensorSpec((replay_u_span,), dtypes.float32),
        TensorSpec((replay_k_span,), dtypes.float16),
        TensorSpec((replay_decay_span,), dtypes.float32),
        TensorSpec((batch,), dtypes.int32),
        TensorSpec((batch,), dtypes.int32),
        dtypes.int64,
        dtypes.int64,
        dtypes.int64,
        dtypes.int64,
        dtypes.int64,
        dtypes.int64,
        dtypes.int64,
    )


@compile_cache
def _compile_kernel():
    return cannbotdsl.compile(CommitRecurrentKDAKernel().run, *_commit_specification())


def _launch_blocks(checkpoint_state, batch, heads):
    stream = torch.npu.current_stream(checkpoint_state.device)
    info = cannbotdsl.get_platform_info(stream=stream)
    if info.npu_arch != "dav-9201":
        raise ValueError("commit_recurrent_kda requires an arch92 device")
    hardware = torch.npu.get_device_properties(checkpoint_state.device)
    available = min(int(hardware.vector_core_num), int(info.vector_core_num))
    if available <= 0:
        raise ValueError("commit_recurrent_kda requires at least one available AIV")
    return min(batch * heads * ROW_BLOCKS, available)


def commit_recurrent_kda(
    checkpoint_state,
    replay_u,
    replay_k,
    replay_decay,
    num_accepted_tokens,
    state_indices,
):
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
        launch_blocks=_launch_blocks,
        compiled_kernel=_compile_kernel,
    )


@export("commit_recurrent_kda")
def export_commit_recurrent_kda():
    _compile_kernel()
