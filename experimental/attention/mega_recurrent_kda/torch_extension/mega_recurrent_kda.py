# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Torch registration and checked eager API for the DSL implementation."""

from importlib import import_module
from inspect import signature
from pathlib import Path

import torch
from torch._subclasses.functional_tensor import FunctionalTensorMode
from cann_ops_transformer.op_builder import get_as_library


def _device_arch(hidden_states):
    if not isinstance(hidden_states, torch.Tensor) or hidden_states.device.type not in (
        "npu",
        "privateuseone",
    ):
        # 无需查询物理设备即可检查输入。
        return "arch35"
    import cannbotdsl

    stream = torch.npu.current_stream(hidden_states.device)
    arch = cannbotdsl.get_platform_info(stream=stream).npu_arch
    if arch == "dav-3510":
        return "arch35"
    if arch == "dav-9201":
        return "arch92"
    raise ValueError("Mega Recurrent KDA supports arch35 and arch92 only")


def _implementation_for_device(hidden_states):
    if not isinstance(hidden_states, torch.Tensor):
        return _load_implementation("arch35")
    return _load_implementation(_device_arch(hidden_states))


def _load_implementation(arch):
    prefix = ".op_dsl" if (Path(__file__).parent / "op_dsl").is_dir() else "..op_dsl"
    return import_module(f"{prefix}.{arch}.mega_recurrent_kda", __package__)


def __getattr__(name):
    if name == "InputValidation":
        return _load_implementation("arch35").InputValidation
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_GRAPH_LIBRARY = get_as_library()
_STATE_OUTPUTS = ("conv_state", "replay_u", "replay_k", "replay_decay")
_ARGUMENTS = (
    "Tensor hidden_states, Tensor qkv_projection_weight, "
    "Tensor decay_projection_a_weight, Tensor decay_projection_b_weight, Tensor beta_projection_weight, "
    "Tensor? output_gate_projection_weight, Tensor output_norm_weight, Tensor output_projection_weight, "
    "Tensor conv1d_weight, Tensor(a!) conv_state, Tensor checkpoint_state, Tensor(b!) replay_u, "
    "Tensor(c!) replay_k, Tensor(d!) replay_decay, Tensor state_indices, Tensor conv_num_accepted_tokens, "
    "Tensor A_log, Tensor dt_bias, float scale, float lower_bound, float rms_norm_eps=1e-5, "
    "Tensor? cu_seqlens=None, Tensor? output_gate_a_projection_weight=None, "
    "Tensor? output_gate_b_projection_weight=None, Tensor? mx_scale=None"
)
_GRAPH_LIBRARY.define(
    f"mega_recurrent_kda({_ARGUMENTS}) -> (Tensor, Tensor(a!), Tensor(b!), Tensor(c!), Tensor(d!))"
)
_GRAPH_LIBRARY.define(f"mega_recurrent_kda.out_only({_ARGUMENTS}) -> Tensor")


def _storage_span(name, tensor):
    # FakeTensor 没有可用的设备指针。共享存储时以存储起点为基准，跳过状态池槽间空隙。
    item_size = tensor.element_size()
    start = tensor.storage_offset() * item_size
    size = tensor.numel() * item_size
    if name not in _STATE_OUTPUTS and name != "checkpoint_state":
        return start, start + size, size, size
    slots = tensor.shape[0]
    width = size // slots
    step = tensor.stride(0) * item_size
    return start, start + (slots - 1) * step + width, width, step


def _check_graph_aliases(tensors, validation):
    # 功能化可能复制可写输入，须在复制前检查原始状态池是否与其他输入重叠。
    shared = {}
    for name, tensor in tensors.items():
        others = shared.setdefault(tensor.untyped_storage(), [])
        for other in others:
            if name not in _STATE_OUTPUTS and other not in _STATE_OUTPUTS:
                continue
            if validation._overlap(
                _storage_span(name, tensor), _storage_span(other, tensors[other])
            ):
                raise ValueError(
                    f"{other} and {name} overlap in memory. Use separate buffers"
                )
        others.append(name)


@torch.library.impl(_GRAPH_LIBRARY, "mega_recurrent_kda", "Meta")
def _mega_recurrent_kda_meta(
    hidden_states,
    qkv_projection_weight,
    decay_projection_a_weight,
    decay_projection_b_weight,
    beta_projection_weight,
    output_gate_projection_weight,
    output_norm_weight,
    output_projection_weight,
    conv1d_weight,
    conv_state,
    checkpoint_state,
    replay_u,
    replay_k,
    replay_decay,
    state_indices,
    conv_num_accepted_tokens,
    A_log,
    dt_bias,
    scale,
    lower_bound,
    rms_norm_eps=1e-5,
    cu_seqlens=None,
    output_gate_a_projection_weight=None,
    output_gate_b_projection_weight=None,
    mx_scale=None,
):
    arguments = locals()
    validation = _implementation_for_device(hidden_states).InputValidation
    if hasattr(validation, "validate_inputs"):
        tensors = validation.validate_inputs(arguments)
    else:
        tensors = validation.mega_metadata(arguments)
    _check_graph_aliases(tensors, validation)
    return (
        torch.empty_like(hidden_states, device="meta"),
        conv_state,
        replay_u,
        replay_k,
        replay_decay,
    )


@torch.library.impl(_GRAPH_LIBRARY, "mega_recurrent_kda", "PrivateUse1")
def mega_recurrent_kda(
    hidden_states: torch.Tensor,
    qkv_projection_weight: torch.Tensor,
    decay_projection_a_weight: torch.Tensor,
    decay_projection_b_weight: torch.Tensor,
    beta_projection_weight: torch.Tensor,
    output_gate_projection_weight: torch.Tensor | None,
    output_norm_weight: torch.Tensor,
    output_projection_weight: torch.Tensor,
    conv1d_weight: torch.Tensor,
    conv_state: torch.Tensor,
    checkpoint_state: torch.Tensor,
    replay_u: torch.Tensor,
    replay_k: torch.Tensor,
    replay_decay: torch.Tensor,
    state_indices: torch.Tensor,
    conv_num_accepted_tokens: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: float,
    lower_bound: float,
    rms_norm_eps: float = 1e-05,
    cu_seqlens: torch.Tensor | None = None,
    output_gate_a_projection_weight: torch.Tensor | None = None,
    output_gate_b_projection_weight: torch.Tensor | None = None,
    mx_scale: torch.Tensor | None = None,
):
    arch = _device_arch(hidden_states)
    implementation = _load_implementation(arch)
    is_arch35 = arch == "arch35"
    if not is_arch35 and mx_scale is not None:
        raise ValueError("MXFP8 E4M3 is supported only on arch35")
    if not is_arch35 and (
        output_gate_a_projection_weight is not None
        or output_gate_b_projection_weight is not None
    ):
        raise ValueError("Low-rank output gate is currently supported only on arch35")
    extra = (
        {}
        if not is_arch35
        else dict(
            output_gate_a_projection_weight=output_gate_a_projection_weight,
            output_gate_b_projection_weight=output_gate_b_projection_weight,
            mx_scale=mx_scale,
        )
    )
    return implementation.mega_recurrent_kda(
        hidden_states,
        qkv_projection_weight,
        decay_projection_a_weight,
        decay_projection_b_weight,
        beta_projection_weight,
        output_gate_projection_weight,
        output_norm_weight,
        output_projection_weight,
        conv1d_weight,
        conv_state,
        checkpoint_state,
        replay_u,
        replay_k,
        replay_decay,
        state_indices,
        conv_num_accepted_tokens,
        A_log,
        dt_bias,
        scale,
        lower_bound,
        rms_norm_eps,
        cu_seqlens,
        **extra,
    )


@torch.library.impl(_GRAPH_LIBRARY, "mega_recurrent_kda.out_only", "Meta")
def _out_only_meta(*args, **kwargs):
    return _mega_recurrent_kda_meta(*args, **kwargs)[0]


@torch.library.impl(_GRAPH_LIBRARY, "mega_recurrent_kda.out_only", "PrivateUse1")
def _out_only(*args, **kwargs):
    return mega_recurrent_kda(*args, **kwargs)[0]


@torch.library.register_torch_dispatch(
    "cann_ops_transformer::mega_recurrent_kda", FunctionalTensorMode, lib=_GRAPH_LIBRARY
)
def _functionalize_mega(mode, _func, _types, args, kwargs):
    # 图编译时让 PyTorch 跟踪四个可写输入，避免把它们作为带别名的输出交给功能化处理。
    # 返回原输入以保留五输出接口，后续读取能看到本次写入。
    arguments = signature(mega_recurrent_kda).bind(*args, **kwargs).arguments
    with mode:
        out = torch.ops.cann_ops_transformer.mega_recurrent_kda.out_only(
            *args, **kwargs
        )
    return (out, *(arguments[name] for name in _STATE_OUTPUTS))
