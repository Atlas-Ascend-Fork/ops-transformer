# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Torch dispatcher bindings for the Flash KDA DSL entry points."""

from importlib import import_module
from pathlib import Path
import os

import torch

from cann_ops_transformer.op_builder import get_as_library


_DEFAULT_HEAD_DIM = 128
_DEFAULT_SCALE = _DEFAULT_HEAD_DIM**-0.5

_library = get_as_library()
_forward_args = (
    "Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor? metadata, "
    "Tensor? initial_state=None, Tensor? A_log=None, Tensor? dt_bias=None, "
    "Tensor? cu_seqlens=None, int[]? cu_seqlens_cpu=None, Tensor? seqused=None, *, "
    f"float? scale={_DEFAULT_SCALE!r}, bool output_final_state=False, "
    "bool return_intermediate_states=False, bool use_qk_l2norm_in_kernel=True, "
    "bool use_gate_in_kernel=True, bool use_beta_sigmoid_in_kernel=True, "
    'bool allow_neg_eigval=False, bool disable_recompute=False, float? lower_bound=None, str layout="TND"'
)
_library.define(f"flash_kda({_forward_args}) -> (Tensor, Tensor?, Tensor?)")
_forward_outputs = ", ".join(["Tensor"] + ["Tensor?"] * 15)
_library.define(f"flash_kda_fwd({_forward_args}) -> ({_forward_outputs})")
_library.define(
    f"flash_kda_fwd._autograd({_forward_args}, bool needs_backward=False)"
    f" -> ({_forward_outputs})"
)
_library.define(
    "flash_kda_metadata(Tensor? cu_seqlens=None, Tensor? seqused=None, *, "
    "int batch_size, int nheads_qk, int nheads_v, int seqlens, int headdim_qk=128, "
    'int headdim_v=128, bool enable_grad=False, str layout="TND") -> Tensor'
)


_DSL_PREFIX = ".op_dsl" if (Path(__file__).parent / "op_dsl").is_dir() else "..op_dsl"
_needs_backward = import_module(f"{_DSL_PREFIX}._mode", __package__)._needs_backward


def _architecture(tensor=None):
    """Select the tensor's NPU, or the current NPU for scalar metadata calls."""
    requested = os.environ.get("FLASH_KDA_ARCH")
    if requested not in (None, "arch35", "arch92"):
        raise ValueError("FLASH_KDA_ARCH must be arch35 or arch92")
    device = getattr(tensor, "fake_device", getattr(tensor, "device", None))
    if device is not None and device.type not in ("npu", "privateuseone"):
        return requested or "arch35"
    if requested is not None and getattr(tensor, "fake_device", None) is not None:
        return requested
    npu = getattr(torch, "npu", None)
    if npu is None or not npu.is_available():
        return requested or "arch35"
    from cannbotdsl import get_platform_info

    device = npu.current_device() if device is None else device
    with npu.device(device):
        # The DSL hardware snapshot is process-wide, so query the selected
        # device explicitly before choosing a device-specific module.
        target = get_platform_info(force_refresh=True).npu_arch
    selected = {"dav-3510": "arch35", "dav-9201": "arch92"}.get(target)
    if selected is None:
        raise ValueError(f"FlashKDA DSL does not support NPU architecture {target!r}")
    if requested is not None and requested != selected:
        raise ValueError(
            f"FLASH_KDA_ARCH={requested} does not match NPU architecture {target}"
        )
    return selected


def _dsl_module(name, tensor=None, *, architecture=None):
    if architecture is None:
        architecture = _architecture(tensor)
    return import_module(f"{_DSL_PREFIX}.{architecture}.{name}", __package__)


def _grad_ops():
    namespace = torch.ops.cann_ops_transformer
    if not hasattr(namespace, "flash_kda_grad"):
        raise RuntimeError(
            "FlashKDA training requires the flash_kda_grad torch extension"
        )
    return namespace


def _backward_adapter():
    if _DSL_PREFIX == ".op_dsl":
        module = "..flash_kda_grad.flash_kda_grad"
    else:
        module = "...flash_kda_grad.torch_extension.flash_kda_grad"
    return import_module(module, __package__)


def _backward_metadata_capacity(architecture):
    return _backward_adapter()._metadata_capacity(architecture)


def _split_metadata(architecture, metadata, spec, needs_backward):
    batch, _, heads, length, layout = spec
    metadata_capacity_upper_bound = _dsl_module(
        "flash_kda_metadata", architecture=architecture
    ).metadata_capacity_upper_bound
    capacity = metadata_capacity_upper_bound(
        batch,
        length,
        is_packed=layout == "TND",
        value_heads=heads,
    )
    if metadata.numel() == capacity:
        if needs_backward:
            raise ValueError("training requires flash_kda_metadata(enable_grad=True)")
        return metadata, None
    backward_capacity = _backward_metadata_capacity(architecture)
    expected = capacity + backward_capacity
    if metadata.numel() != expected:
        raise ValueError(
            f"metadata size does not match FlashKDA input dimensions: "
            f"expected {expected} ({capacity} forward + {backward_capacity} backward), "
            f"got {metadata.numel()}"
        )
    return _split_combined_metadata(metadata, backward_capacity)


def _forward_schedule_attribute(metadata):
    if hasattr(metadata, "_flash_kda_arch92_schedule"):
        return "_flash_kda_arch92_schedule"
    return "_flash_kda_schedule"


def _split_combined_metadata(metadata, backward_capacity):
    capacity = metadata.numel() - backward_capacity
    forward, backward = metadata.split((capacity, backward_capacity))
    attribute = _forward_schedule_attribute(metadata)
    schedule = getattr(metadata, attribute, None)
    if schedule is not None and schedule["owner"] == id(metadata):
        setattr(forward, attribute, dict(schedule, owner=id(forward)))
        backward_info = schedule.get("backward_host_info")
        version = None if metadata.is_inference() else metadata._version
        if backward_info is not None and schedule["versions"][0] == version:
            backward._kda_metadata_host_info = (version, backward_info)
    return forward, backward


def _round_recomputed_u_pre(forward_metadata):
    """Read the forward template at real backward dispatch, never in Meta.

    Returns:
        False (0): persistent forward, never round recomputed u_pre.
        True (1): staged forward, round recomputed u_pre for all heads.
        1 + split_v (> 1): hybrid forward, round recomputed u_pre only for
            tail staged heads (head >= split_v) while keeping prefix persistent
            heads (head < split_v) in FP32 to match forward rounding.
    """
    meta = _dsl_module("flash_kda_metadata", forward_metadata)
    attribute = _forward_schedule_attribute(forward_metadata)
    schedule = getattr(forward_metadata, attribute, None)
    template = (
        schedule["template"]
        if schedule is not None
        else int(forward_metadata[meta.HEADER_TEMPLATE].item())
    )
    if template == meta.TEMPLATE_STAGED:
        return True
    hybrid_template = getattr(meta, "TEMPLATE_HYBRID", None)
    if hybrid_template is not None and template == hybrid_template:
        hybrid_info = schedule.get("hybrid") if schedule is not None else None
        split_v = (
            int(hybrid_info["split_v"])
            if hybrid_info is not None
            else int(forward_metadata[meta.HYBRID_SPLIT_V].item())
        )
        return 1 + split_v
    return False


def _flash_kda_fwd(
    q,
    k,
    v,
    g,
    beta,
    metadata,
    initial_state=None,
    A_log=None,
    dt_bias=None,
    cu_seqlens=None,
    cu_seqlens_cpu=None,
    seqused=None,
    *,
    _selected_arch=None,
    **options,
):
    flash_kda_fwd = _dsl_module(
        "flash_kda", q, architecture=_selected_arch
    )._flash_kda_fwd_impl

    return flash_kda_fwd(
        q,
        k,
        v,
        g,
        beta,
        metadata,
        initial_state,
        A_log,
        dt_bias,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        seqused=seqused,
        **options,
    )


def _flash_kda(*args, **kwargs):
    return _flash_kda_fwd(*args, **kwargs)[:3]


def _flash_kda_fwd_autograd(
    q,
    k,
    v,
    g,
    beta,
    metadata,
    initial_state=None,
    A_log=None,
    dt_bias=None,
    cu_seqlens=None,
    cu_seqlens_cpu=None,
    seqused=None,
    *,
    needs_backward=False,
    **options,
):
    # Keep the original Tensor at the dispatch boundary. Capture must recover
    # its schedule before creating the view consumed by the forward kernel.
    # The dispatcher may omit keywords that match their schema defaults.
    options = {
        "scale": _DEFAULT_SCALE,
        "output_final_state": False,
        "return_intermediate_states": False,
        "use_qk_l2norm_in_kernel": True,
        "use_gate_in_kernel": True,
        "use_beta_sigmoid_in_kernel": True,
        "allow_neg_eigval": False,
        "disable_recompute": False,
        "lower_bound": None,
        "layout": "TND",
        **options,
    }
    architecture = _architecture(q)
    validate_inputs = _dsl_module(
        "flash_kda_validation", architecture=architecture
    ).validate_inputs
    spec = validate_inputs(
        q,
        k,
        v,
        g,
        beta,
        initial_state,
        A_log,
        dt_bias,
        metadata=metadata,
        cu_seqlens=cu_seqlens,
        seqused=seqused,
        cu_seqlens_cpu=cu_seqlens_cpu,
        **options,
    )
    forward, _ = _split_metadata(architecture, metadata, spec, needs_backward)
    return _flash_kda_fwd(
        q,
        k,
        v,
        g,
        beta,
        forward,
        initial_state,
        A_log,
        dt_bias,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        seqused=seqused,
        _selected_arch=architecture,
        needs_backward=needs_backward,
        **options,
    )


@torch.no_grad()
def _metadata(
    cu_seqlens=None,
    seqused=None,
    *,
    batch_size,
    nheads_qk,
    nheads_v,
    seqlens,
    headdim_qk=128,
    headdim_v=128,
    enable_grad=False,
    layout="TND",
):
    # The caller selects training independently of PyTorch grad mode.
    reference = cu_seqlens if cu_seqlens is not None else seqused
    architecture = _architecture(reference)
    metadata_module = _dsl_module("flash_kda_metadata", architecture=architecture)

    sizes = dict(
        batch_size=batch_size,
        seqlens=seqlens,
        headdim_qk=headdim_qk,
        headdim_v=headdim_v,
        layout=layout,
    )
    forward = metadata_module.flash_kda_fwd_metadata(
        cu_seqlens,
        seqused,
        nheads_qk=nheads_qk,
        nheads_v=nheads_v,
        enable_grad=enable_grad,
        **sizes,
    )
    if not enable_grad:
        return forward
    attribute = _forward_schedule_attribute(forward)
    schedule = getattr(forward, attribute, None)
    backward_adapter = _backward_adapter()
    if forward.is_meta:
        backward = forward.new_empty(
            (backward_adapter._metadata_capacity(architecture),)
        )
    else:
        backward_cu, backward_used = cu_seqlens, seqused
        if layout == "TND":
            # Forward already checked that seqused agrees with cu_seqlens.
            backward_used = None
        elif cu_seqlens is not None:
            # Forward accepts padded prefix lengths. Grad accepts per-batch lengths.
            backward_cu = None
            if backward_used is None:
                backward_used = (
                    torch.tensor(
                        schedule["lengths"], dtype=torch.int32, device=forward.device
                    )
                    if schedule is not None
                    else cu_seqlens.diff()
                )
        backward = backward_adapter._metadata_for_architecture(
            architecture,
            backward_cu,
            backward_used,
            nheads_qk=nheads_qk,
            nheads_v=nheads_v,
            **sizes,
        )
    metadata = torch.cat((forward, backward))
    if schedule is not None:
        schedule = dict(
            schedule,
            owner=id(metadata),
            versions=metadata_module._schedule_versions(metadata, cu_seqlens, seqused),
        )
        if not forward.is_meta:
            # The graph's Tensor slice is a new wrapper and has no host cache
            # of its own. Snapshot the real header while readback is allowed.
            grad_metadata = backward_adapter._kernel_module(
                "flash_kda_grad_metadata", architecture
            )
            schedule["backward_host_info"] = grad_metadata.metadata_host_info(backward)
        setattr(metadata, attribute, schedule)
    return metadata


class _FlashKDAEntry(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        g,
        beta,
        metadata,
        initial_state,
        A_log,
        dt_bias,
        cu_seqlens,
        seqused,
        options,
        needs_backward,
    ):
        outputs = torch.ops.cann_ops_transformer.flash_kda_fwd._autograd(
            q,
            k,
            v,
            g,
            beta,
            metadata,
            initial_state,
            A_log,
            dt_bias,
            cu_seqlens=cu_seqlens,
            seqused=seqused,
            needs_backward=needs_backward,
            **options,
        )
        q_norm, q_rstd, k_norm, k_rstd = outputs[11:15]
        if options.get("use_qk_l2norm_in_kernel", True):
            if any(t is None for t in (q_norm, q_rstd, k_norm, k_rstd)):
                raise RuntimeError(
                    "FlashKDA autograd requires forward Q/K L2Norm caches"
                )
            q, k = q_norm, k_norm
        else:
            # With external normalization, q/k are already the operands
            # consumed by forward. The caller's graph owns the chain rule.
            q_rstd, k_rstd = None, None
        layout = options["layout"]
        if layout == "TND":
            length, heads = v.shape[:2]
            matrix_shape = (heads, length, 64)
        else:
            batch, first, second = v.shape[:3]
            heads, length = (first, second) if layout == "BNSD" else (second, first)
            matrix_shape = (batch, heads, length, 64)
        if any(t is None or t.shape != matrix_shape for t in outputs[3:5]):
            raise RuntimeError(
                "FlashKDA autograd requires forward Aqk/Akk in BNSC or NTC layout"
            )
        if needs_backward and options.get("disable_recompute", False):
            states = outputs[2]
            if states is None or states.dtype != torch.bfloat16:
                raise RuntimeError(
                    "Saved-cache FlashKDA autograd requires BF16 chunk_states"
                )

        ctx.save_for_backward(
            v,
            g,
            beta,
            metadata if needs_backward else None,
            initial_state,
            A_log,
            dt_bias,
            *outputs[2:11],
            q,
            q_rstd,
            k,
            k_rstd,
            outputs[15],
            cu_seqlens,
            seqused,
        )
        ctx.options = options
        ctx.set_materialize_grads(False)
        if outputs[2] is not None:
            ctx.mark_non_differentiable(outputs[2])
        return outputs[:3]

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, do, dht, _):
        (
            v,
            g,
            beta,
            metadata,
            initial_state,
            A_log,
            dt_bias,
            states,
            Aqk,
            Akk,
            w,
            u,
            qg,
            kg,
            v_new,
            gamma,
            q,
            q_rstd,
            k,
            k_rstd,
            beta_activated,
            cu_seqlens,
            seqused,
        ) = ctx.saved_tensors
        options = dict(ctx.options)
        options.pop("output_final_state", None)
        options.pop("return_intermediate_states", None)
        options.pop("cu_seqlens_cpu", None)
        if do is None:
            # Only the final state contributed to the loss. The grad op requires do.
            output = v.transpose(1, 2) if options.get("layout") == "BNSD" else v
            do = torch.zeros_like(output, memory_format=torch.contiguous_format)
        dq, dk, dv, dh0, dg, dbeta, da, dbias = _grad_ops().flash_kda_grad._autograd(
            q,
            k,
            v,
            g,
            beta,
            do,
            dht=dht,
            Aqk=Aqk,
            Akk=Akk,
            metadata=metadata,
            initial_state=initial_state,
            chunk_states=states,
            w=w,
            u=u,
            qg=qg,
            kg=kg,
            v_new=v_new,
            g_cumsum=gamma,
            q_rstd=q_rstd,
            k_rstd=k_rstd,
            beta_sigmoid=beta_activated,
            A_log=A_log,
            dt_bias=dt_bias,
            cu_seqlens=cu_seqlens,
            seqused=seqused,
            **options,
        )
        gradients = (
            dq,
            dk,
            dv,
            dg,
            dbeta,
            None,
            dh0,
            da,
            dbias,
            None,
            None,
            None,
            None,
        )
        # The asynchronous workspace lease retains the kernel argument tensors.
        # Return separate Tensor wrappers so AccumulateGrad can adopt gradients
        # without cloning solely because the original wrappers are still held.
        # detach() shares the same storage, shape and strides; the lease keeps
        # that storage alive until the kernel finishes. No data copy is made.
        return tuple(
            grad.detach() if needed and grad is not None else None
            for grad, needed in zip(gradients, ctx.needs_input_grad)
        )


def _flash_kda_autograd(
    q,
    k,
    v,
    g,
    beta,
    metadata,
    initial_state=None,
    A_log=None,
    dt_bias=None,
    cu_seqlens=None,
    cu_seqlens_cpu=None,
    seqused=None,
    *,
    scale=_DEFAULT_SCALE,
    output_final_state=False,
    return_intermediate_states=False,
    use_qk_l2norm_in_kernel=True,
    use_gate_in_kernel=True,
    use_beta_sigmoid_in_kernel=True,
    allow_neg_eigval=False,
    disable_recompute=False,
    lower_bound=None,
    layout="TND",
):
    options = dict(
        scale=scale,
        output_final_state=output_final_state,
        return_intermediate_states=return_intermediate_states,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        disable_recompute=disable_recompute,
        lower_bound=lower_bound,
        layout=layout,
    )
    inputs = (
        q,
        k,
        v,
        g,
        beta,
        metadata,
        initial_state,
        A_log,
        dt_bias,
        cu_seqlens,
        seqused,
    )
    # Function.forward runs with grad mode disabled. Capture the caller's mode
    # here so forward can require a backward metadata slice before kernel launch.
    needs_backward = _needs_backward(q, k, v, g, beta, initial_state, A_log, dt_bias)
    return _FlashKDAEntry.apply(
        *inputs, dict(options, cu_seqlens_cpu=cu_seqlens_cpu), needs_backward
    )


# The DSL entry points implement both eager execution and Meta output inference.
for _key in ("PrivateUse1", "Meta"):
    _library.impl("flash_kda", _flash_kda, _key)
    _library.impl("flash_kda_fwd", _flash_kda_fwd, _key)
    _library.impl("flash_kda_fwd._autograd", _flash_kda_fwd_autograd, _key)
    _library.impl("flash_kda_metadata", _metadata, _key)
# Dense layouts also support scalar-only metadata generation, with no tensor dispatch key.
_library.impl("flash_kda_metadata", _metadata, "CompositeExplicitAutograd")
_library.impl("flash_kda", _flash_kda_autograd, "Autograd")

flash_kda = torch.ops.cann_ops_transformer.flash_kda.default
flash_kda_fwd = torch.ops.cann_ops_transformer.flash_kda_fwd.default
flash_kda_metadata = torch.ops.cann_ops_transformer.flash_kda_metadata.default
