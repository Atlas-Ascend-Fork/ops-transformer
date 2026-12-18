# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Torch registration for Commit Recurrent KDA."""

import cannbotdsl
import torch
from cann_ops_transformer.op_builder import get_as_library

# Meta tensors have no NPU architecture. Both targets use the same metadata contract.
from .op_dsl.arch35.commit_recurrent_kda_validation import InputValidation


def _implementation_for_device(checkpoint_state):
    stream = torch.npu.current_stream(checkpoint_state.device)
    arch = cannbotdsl.get_platform_info(stream=stream).npu_arch
    if arch == "dav-3510":
        from .op_dsl.arch35 import commit_recurrent_kda as arch35

        return arch35
    if arch == "dav-9201":
        from .op_dsl.arch92 import commit_recurrent_kda as arch92

        return arch92
    raise ValueError("Commit Recurrent KDA supports arch35 and arch92 only")


_GRAPH_LIBRARY = get_as_library()
_GRAPH_LIBRARY.define(
    "commit_recurrent_kda(Tensor(a!) checkpoint_state, Tensor replay_u, Tensor replay_k, "
    "Tensor replay_decay, Tensor num_accepted_tokens, Tensor state_indices) -> ()"
)


@torch.library.impl(_GRAPH_LIBRARY, "commit_recurrent_kda", "Meta")
def _commit_recurrent_kda_meta(
    checkpoint_state,
    replay_u,
    replay_k,
    replay_decay,
    num_accepted_tokens,
    state_indices,
):
    InputValidation.commit_metadata(locals())


@torch.library.impl(_GRAPH_LIBRARY, "commit_recurrent_kda", "PrivateUse1")
def commit_recurrent_kda(
    checkpoint_state: torch.Tensor,
    replay_u: torch.Tensor,
    replay_k: torch.Tensor,
    replay_decay: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    state_indices: torch.Tensor,
) -> None:
    _implementation_for_device(checkpoint_state).commit_recurrent_kda(
        checkpoint_state,
        replay_u,
        replay_k,
        replay_decay,
        num_accepted_tokens,
        state_indices,
    )
