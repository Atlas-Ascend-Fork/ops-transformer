# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Torch dispatcher schemas and training autograd for the GDN forward operator.

Registration does not import the DSL compiler. Entry-module imports are
delayed until dispatch; the compute kernel is loaded only for NPU execution.
No CPU Golden is registered as an operator kernel.
"""

from importlib import import_module

import torch
from cann_ops_transformer.op_builder import get_as_library

_library = get_as_library()
_FORWARD_ARGS = (
    "Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor metadata, "
    "Tensor? initial_state=None, Tensor? A_log=None, Tensor? dt_bias=None, "
    "Tensor? cu_seqlens=None, int[]? cu_seqlens_cpu=None, Tensor? seqused=None, *, "
    "float? scale=0.08838834764831845, bool output_final_state=False, "
    "bool return_intermediate_states=False, bool use_qk_l2norm_in_kernel=False, "
    "bool use_gate_in_kernel=False, bool use_beta_sigmoid_in_kernel=False, "
    'bool allow_neg_eigval=False, bool disable_recompute=True, str layout="TND"'
)
_library.define(f"flash_gdn({_FORWARD_ARGS}) -> (Tensor, Tensor?, Tensor?)")
_library.define(
    f"flash_gdn_fwd({_FORWARD_ARGS}) -> ("
    + ", ".join(["Tensor"] + ["Tensor?"] * 13)
    + ")"
)
_library.define(
    "flash_gdn_metadata(Tensor? cu_seqlens=None, Tensor? seqused=None, *, "
    "int batch_size, int nheads_qk, int nheads_v, int seqlens, "
    'int headdim_qk=128, int headdim_v=128, bool enable_grad=False, str layout="TND") -> Tensor'
)


def _dsl_module(name):
    # Source checkout: op_dsl is a sibling of torch_extension. The wheel
    # collector flattens the adapter into the operator package instead.
    prefix = "..op_dsl" if __package__.endswith(".torch_extension") else ".op_dsl"
    return import_module(f"{prefix}.{name}", package=__package__)


def _grad_ops():
    namespace = torch.ops.cann_ops_transformer
    if not hasattr(namespace, "flash_gdn_grad") or not hasattr(
        namespace, "flash_gdn_grad_metadata"
    ):
        raise RuntimeError(
            "FlashGDN training requires the flash_gdn_grad torch extension"
        )
    return namespace


def _forward_metadata(metadata):
    """Keep forward-only calls on the original fast path, including inference."""
    capacity = getattr(metadata, "_flash_gdn_forward_words", None)
    if capacity is None:
        return metadata
    forward = metadata[:capacity]
    schedule = getattr(metadata, "_flash_gdn_schedule", None)
    if schedule is not None and schedule["owner"] == id(metadata):
        forward._flash_gdn_schedule = dict(schedule, owner=id(forward))
    return forward


def _split_metadata(v, metadata, cu_seqlens, layout):
    if layout not in ("TND", "BNSD", "BSND"):
        raise ValueError(f"layout expected BNSD/BSND/TND, got {layout!r}")
    if layout == "TND" and cu_seqlens is None:
        raise ValueError("cu_seqlens is required for TND")
    batch = cu_seqlens.numel() - 1 if layout == "TND" else v.shape[0]
    heads = v.shape[2 if layout == "BSND" else 1]
    length = v.shape[0 if layout == "TND" else 1 if layout == "BSND" else 2]
    capacity = _dsl_module("flash_gdn_metadata").metadata_capacity_upper_bound(
        batch,
        length,
        is_packed=layout == "TND",
        value_heads=heads,
    )
    if metadata.numel() == capacity:
        raise ValueError("training requires flash_gdn_metadata(enable_grad=True)")
    if metadata.numel() != capacity + 8 + batch * heads * 7:
        raise ValueError("metadata size does not match FlashGDN input dimensions")
    if getattr(metadata, "_flash_gdn_forward_words", None) == capacity:
        return _forward_metadata(metadata), metadata._flash_gdn_backward
    # A copied tensor has no producer identity and cannot be used for capture.
    return metadata[:capacity], metadata[capacity:]


def _route(q, k, v, g, beta, metadata, *args, **kwargs):
    flash_gdn = _dsl_module("flash_gdn").flash_gdn

    return flash_gdn(q, k, v, g, beta, _forward_metadata(metadata), *args, **kwargs)


def _forward(q, k, v, g, beta, metadata, *args, **kwargs):
    flash_gdn_fwd = _dsl_module("flash_gdn").flash_gdn_fwd

    return flash_gdn_fwd(q, k, v, g, beta, _forward_metadata(metadata), *args, **kwargs)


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
    metadata_module = _dsl_module("flash_gdn_metadata")
    build_grad = enable_grad and not torch.is_inference_mode_enabled()
    forward = metadata_module.flash_gdn_fwd_metadata(
        cu_seqlens,
        seqused,
        batch_size=batch_size,
        nheads_qk=nheads_qk,
        nheads_v=nheads_v,
        seqlens=seqlens,
        headdim_qk=headdim_qk,
        headdim_v=headdim_v,
        enable_grad=build_grad,
        layout=layout,
    )
    if not build_grad:
        return forward
    schedule = getattr(forward, "_flash_gdn_schedule", None)
    backward = _grad_ops().flash_gdn_grad_metadata(
        batch_size,
        nheads_qk,
        nheads_v,
        seqlens,
        cu_seqlens=cu_seqlens,
        seqused=seqused,
        headdim_qk=headdim_qk,
        headdim_v=headdim_v,
        layout=layout,
    )
    metadata = torch.cat((forward, backward))
    metadata._flash_gdn_forward_words = forward.numel()
    # Reuse one view across warmup and graph capture. Detach removes the
    # reference to the base tensor but retains its shared version counter.
    tail = metadata[forward.numel() :].detach()
    metadata._flash_gdn_backward = tail
    record = getattr(backward, "_gdn_graph_metadata", None)
    if record is not None and record["owner"] == id(backward):
        tail._gdn_graph_metadata = dict(
            record,
            owner=id(tail),
            versions=(tail._version, *record["versions"][1:]),
            info=None,
        )
    if schedule is not None:
        metadata._flash_gdn_schedule = dict(
            schedule,
            owner=id(metadata),
            versions=metadata_module._schedule_versions(metadata, cu_seqlens, seqused),
        )
    return metadata


class _FlashGDNEntry(torch.autograd.Function):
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
    ):
        forward_impl = _dsl_module("flash_gdn").flash_gdn_fwd
        layout = options.get("layout", "TND")
        forward, backward = _split_metadata(v, metadata, cu_seqlens, layout)
        # Route autograd through recompute mode because flash_gdn_fwd returns
        # 14 slots without qg/kg caches.
        # Function.forward runs under no_grad. Preserve the public training
        # chunk_states contract independently of backward's recompute mode.
        fwd_options = dict(
            options,
            disable_recompute=False,
            return_intermediate_states=options["disable_recompute"],
        )
        with torch._C._AutoDispatchBelowAutograd():
            outputs = forward_impl(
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
                seqused=seqused,
                **fwd_options,
            )
        # Both padded layouts return BSND. The raw kernel only writes live
        # tokens; a training loss may reduce the entire output, including padding.
        if seqused is not None and layout != "TND":
            out = outputs[0]
            positions = torch.arange(
                out.shape[1], device=out.device, dtype=seqused.dtype
            )
            padding = positions[None, :] >= seqused[:, None]
            out.masked_fill_(padding[:, :, None, None], 0)
        q_norm, q_rstd, k_norm, k_rstd = outputs[9:13]
        if options.get("use_qk_l2norm_in_kernel", False):
            if any(t is None for t in (q_norm, q_rstd, k_norm, k_rstd)):
                raise RuntimeError(
                    "FlashGDN autograd requires forward Q/K L2Norm caches"
                )
            q, k = q_norm, k_norm
        else:
            # With external normalization, q/k are already the operands
            # consumed by forward. The caller's graph owns the chain rule.
            q_rstd, k_rstd = None, None
        heads = v.shape[2 if layout == "BSND" else 1]
        if layout == "TND":
            matrix_shape = (heads, v.shape[0], 64)
        else:
            length = v.shape[2 if layout == "BNSD" else 1]
            matrix_shape = (v.shape[0], heads, length, 64)
        if outputs[3] is None or outputs[3].shape != matrix_shape:
            raise RuntimeError(
                "FlashGDN autograd requires forward Akk in BNSC or NTC layout"
            )

        ctx.save_for_backward(
            v,
            g,
            beta,
            backward,
            initial_state,
            A_log,
            dt_bias,
            cu_seqlens,
            seqused,
            outputs[3],  # Akk
            q,
            q_rstd,
            k,
            k_rstd,
            outputs[13],  # beta_activated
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
            cu_seqlens,
            seqused,
            Akk,
            q,
            q_rstd,
            k,
            k_rstd,
            beta_activated,
        ) = ctx.saved_tensors
        options = dict(ctx.options)
        options.pop("output_final_state", None)
        options.pop("return_intermediate_states", None)
        options.pop("cu_seqlens_cpu", None)
        options["disable_recompute"] = False
        layout = options.get("layout", "TND")
        if do is None:
            if layout == "BNSD":
                do = v.new_zeros((v.shape[0], v.shape[2], v.shape[1], v.shape[3]))
            else:
                do = torch.zeros_like(v)

        if (
            initial_state is not None
            and dht is not None
            and dht.dtype != initial_state.dtype
        ):
            dht = dht.to(initial_state.dtype)

        use_gate = options.get("use_gate_in_kernel", False)

        dq, dk, dv, dh0, dg, dbeta, da, dbias = _grad_ops().flash_gdn_grad(
            q,
            k,
            v,
            g,
            beta,
            do.contiguous(),
            Akk,
            metadata,
            dht=dht.contiguous() if dht is not None else None,
            initial_state=initial_state,
            q_rstd=q_rstd,
            k_rstd=k_rstd,
            beta_sigmoid=beta_activated,
            A_log=A_log if use_gate else None,
            dt_bias=dt_bias if use_gate else None,
            cu_seqlens=cu_seqlens,
            seqused=seqused,
            **options,
        )
        if (
            initial_state is not None
            and dh0 is not None
            and dh0.dtype != initial_state.dtype
        ):
            dh0 = dh0.to(initial_state.dtype)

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
        )
        return tuple(
            grad if needed else None
            for grad, needed in zip(gradients, ctx.needs_input_grad)
        )


def _flash_gdn_autograd(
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
    scale=0.08838834764831845,
    output_final_state=False,
    return_intermediate_states=False,
    use_qk_l2norm_in_kernel=False,
    use_gate_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    disable_recompute=True,
    layout="TND",
):
    options = {
        "scale": scale,
        "output_final_state": output_final_state,
        "return_intermediate_states": return_intermediate_states,
        "use_qk_l2norm_in_kernel": use_qk_l2norm_in_kernel,
        "use_gate_in_kernel": use_gate_in_kernel,
        "use_beta_sigmoid_in_kernel": use_beta_sigmoid_in_kernel,
        "allow_neg_eigval": allow_neg_eigval,
        "disable_recompute": disable_recompute,
        "layout": layout,
    }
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
    if _dsl_module("flash_gdn")._needs_backward(
        q, k, v, g, beta, initial_state, A_log, dt_bias
    ):
        return _FlashGDNEntry.apply(
            *inputs, dict(options, cu_seqlens_cpu=cu_seqlens_cpu)
        )
    with torch._C._AutoDispatchBelowAutograd():
        return torch.ops.cann_ops_transformer.flash_gdn.default(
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
            cu_seqlens_cpu,
            seqused,
            **options,
        )


def _guard(name):
    def implementation(*args, **kwargs):
        tensors = [x for x in (*args, *kwargs.values()) if isinstance(x, torch.Tensor)]
        if _dsl_module("flash_gdn")._needs_backward(*tensors):
            raise NotImplementedError(
                "flash_gdn_fwd: Use flash_gdn for autograd; flash_gdn_fwd exposes raw forward caches"
            )
        with torch._C._AutoDispatchBelowAutograd():
            return getattr(torch.ops.cann_ops_transformer, name).default(
                *args, **kwargs
            )

    return implementation


for _key in ("PrivateUse1", "Meta"):
    _library.impl("flash_gdn", _route, _key)
    _library.impl("flash_gdn_fwd", _forward, _key)
_library.impl("flash_gdn", _flash_gdn_autograd, "Autograd")
_library.impl("flash_gdn_fwd", _guard("flash_gdn_fwd"), "Autograd")
_library.impl("flash_gdn_metadata", _metadata, "CompositeExplicitAutograd")
for _key in ("PrivateUse1", "Meta"):
    _library.impl("flash_gdn_metadata", _metadata, _key)

flash_gdn = torch.ops.cann_ops_transformer.flash_gdn.default
flash_gdn_fwd = torch.ops.cann_ops_transformer.flash_gdn_fwd.default
flash_gdn_metadata = torch.ops.cann_ops_transformer.flash_gdn_metadata.default
