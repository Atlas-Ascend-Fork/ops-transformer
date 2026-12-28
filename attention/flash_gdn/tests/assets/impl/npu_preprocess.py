# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Build dynamic FlashGDN metadata and manage inference/grad mode before operator calls."""

from contextlib import ExitStack
import logging
import os

import torch

from . import gdn_runtime as runtime
from . import inputs as inputs_mod

METADATA_INDEX = 5
_MODE_STACK = None
_ACTIVE_CASE = None


def reset_mode():
    """Exit any inference/grad context entered by a prior npu_preprocess call."""
    global _MODE_STACK
    if _MODE_STACK is not None:
        stack = _MODE_STACK
        _MODE_STACK = None
        stack.close()


def enter_mode(c):
    """Enter the testcase's requested inference_mode and grad state."""
    global _MODE_STACK
    reset_mode()
    inference = bool(c.get("inference", True))
    no_grad = bool(c.get("no_grad", True))
    stack = ExitStack()
    stack.enter_context(torch.inference_mode(inference))
    if inference or no_grad:
        stack.enter_context(torch.no_grad())
    else:
        stack.enter_context(torch.enable_grad())
    if torch.is_inference_mode_enabled() != inference:
        stack.close()
        raise AssertionError("FlashGDN inference_mode state mismatch")
    _MODE_STACK = stack


def set_active_case(config):
    global _ACTIVE_CASE
    _ACTIVE_CASE = config


def clear_active_case():
    global _ACTIVE_CASE
    _ACTIVE_CASE = None


def get_active_case():
    return _ACTIVE_CASE


def _metadata_slot_declared(tensor_dtypes):
    if tensor_dtypes is None:
        return True
    if (
        not isinstance(tensor_dtypes, (tuple, list))
        or len(tensor_dtypes) <= METADATA_INDEX
    ):
        raise ValueError("tensor_dtypes must declare the FlashGDN metadata slot")
    return tensor_dtypes[METADATA_INDEX] is not None


def _expect_error_metadata_declared(tensor_dtypes):
    if tensor_dtypes is None:
        return True
    if (
        not isinstance(tensor_dtypes, (tuple, list))
        or len(tensor_dtypes) <= METADATA_INDEX
    ):
        return False
    return tensor_dtypes[METADATA_INDEX] is not None


def _safe_dim(tensor, axis):
    if (
        not isinstance(tensor, torch.Tensor)
        or axis is None
        or not -tensor.ndim <= axis < tensor.ndim
    ):
        return None
    return int(tensor.shape[axis])


def _resolve_expect_error_device(tensors):
    for tensor in tensors:
        if isinstance(tensor, torch.Tensor):
            return tensor.device
    return torch.device("npu")


def _perf_template():
    raw = os.environ.get("GDN_PERF_TEMPLATE", "auto").strip().lower()
    if raw not in ("auto", "staged", "persistent"):
        raise ValueError("GDN_PERF_TEMPLATE must be auto, staged, or persistent")
    return None if raw == "auto" else raw


def _copy_metadata_inplace(metadata, generated):
    generated = generated.to(dtype=metadata.dtype, device=metadata.device)
    if metadata.is_inference() and not torch.is_inference_mode_enabled():
        with torch.inference_mode(True):
            metadata.resize_(generated.shape)
            metadata.copy_(generated)
    else:
        metadata.resize_(generated.shape)
        metadata.copy_(generated)


def _build_expect_error_metadata(
    *,
    q,
    k,
    v,
    g,
    beta,
    initial_state,
    cu_seqlens,
    seqused,
    layout,
    kwargs,
):
    """Build dynamic metadata for expect_error cases without running inputs.configuration()."""
    inference = bool(kwargs.get("inference", True))
    raw_enable_grad = kwargs.get("enable_grad")
    enable_grad = False if raw_enable_grad is None else bool(raw_enable_grad)

    packed = layout == "TND"
    head_axis = 1 if layout in ("BNSD", "TND") else 2

    if kwargs.get("batch_size") is not None:
        batch_size = kwargs["batch_size"]
    elif packed:
        if isinstance(initial_state, torch.Tensor) and initial_state.ndim >= 1:
            batch_size = int(initial_state.shape[0])
        elif isinstance(cu_seqlens, torch.Tensor) and cu_seqlens.ndim >= 1:
            batch_size = int(cu_seqlens.shape[0]) - 1
        else:
            batch_size = None
    else:
        batch_size = _safe_dim(q, 0)

    if kwargs.get("seqlens") is not None:
        seqlens = kwargs["seqlens"]
    elif packed:
        seqlens = _safe_dim(q, 0)
    elif layout == "BNSD":
        seqlens = _safe_dim(q, 2)
    else:
        seqlens = _safe_dim(q, 1)

    nheads_qk = (
        kwargs["nheads_qk"]
        if kwargs.get("nheads_qk") is not None
        else _safe_dim(q, head_axis)
    )
    nheads_v = (
        kwargs["nheads_v"]
        if kwargs.get("nheads_v") is not None
        else _safe_dim(v, head_axis)
    )
    headdim_qk = (
        kwargs["headdim_qk"]
        if kwargs.get("headdim_qk") is not None
        else _safe_dim(q, -1)
    )
    headdim_v = (
        kwargs["headdim_v"] if kwargs.get("headdim_v") is not None else _safe_dim(v, -1)
    )

    target_device = _resolve_expect_error_device(
        (q, k, v, g, beta, initial_state, cu_seqlens, seqused)
    )
    dims = (batch_size, nheads_qk, nheads_v, seqlens, headdim_qk, headdim_v)
    if any(dim is None for dim in dims):
        # Missing/malformed tensors without explicit dim attrs: pass an empty
        # placeholder so TTK invokes the main op and lets it reject the inputs.
        return {"metadata": torch.empty(0, dtype=torch.int32, device=target_device)}

    generated = runtime.produce_metadata(
        cu_seqlens=cu_seqlens,
        seqused=seqused,
        batch_size=batch_size,
        nheads_qk=nheads_qk,
        nheads_v=nheads_v,
        seqlens=seqlens,
        headdim_qk=headdim_qk,
        headdim_v=headdim_v,
        enable_grad=enable_grad,
        layout=layout,
    )
    if generated.dtype != torch.int32 or generated.device != target_device:
        generated = generated.to(dtype=torch.int32, device=target_device)
    logging.info(
        "[%s] prepared dynamic FlashGDN expect_error metadata: shape=%s inference=%s enable_grad=%s",
        kwargs.get("testcase_name", ""),
        tuple(generated.shape),
        inference,
        enable_grad,
    )
    return {"metadata": generated}


def _produce_for_config(inputs, c, *, template=None):
    target_device = (
        inputs[0].device
        if inputs
        and isinstance(inputs[0], torch.Tensor)
        and inputs[0].device.type in ("npu", "privateuseone")
        else torch.device("npu")
    )
    cu = inputs[9] if len(inputs) > 9 and c["has_cu"] else None
    used = inputs[10] if len(inputs) > 10 and c["has_used"] else None
    if cu is not None and cu.device != target_device:
        cu = cu.to(target_device)
    if used is not None and used.device != target_device:
        used = used.to(target_device)
    return runtime.produce_metadata(
        cu_seqlens=cu,
        seqused=used,
        batch_size=c["batch_size"],
        nheads_qk=c["nheads_qk"],
        nheads_v=c["nheads_v"],
        seqlens=c["seqlens"],
        headdim_qk=c["headdim_qk"],
        headdim_v=c["headdim_v"],
        enable_grad=c["enable_grad"],
        layout=c["layout"],
        template=template,
    )


def run(
    q=None,
    k=None,
    v=None,
    g=None,
    beta=None,
    metadata=None,
    initial_state=None,
    A_log=None,
    dt_bias=None,
    cu_seqlens=None,
    cu_seqlens_cpu=None,
    seqused=None,
    *,
    scale=None,
    output_final_state=False,
    return_intermediate_states=False,
    use_qk_l2norm_in_kernel=False,
    use_gate_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    disable_recompute=True,
    layout="TND",
    **kwargs,
):
    """Build dynamic NPU metadata (returning ``{"metadata": tensor}`` for ``(-1,)`` CSVs).

    When a pre-allocated ``metadata`` tensor is passed (legacy fixed-shape CSV),
    updates it in-place and returns ``None``.
    """
    reset_mode()
    cu_seqlens_cpu, seqused = inputs_mod.normalize_length_args(cu_seqlens_cpu, seqused)
    runtime.load()
    if inputs_mod.expect_error(kwargs):
        clear_active_case()
        enter_mode(
            {
                "inference": bool(kwargs.get("inference", True)),
                "no_grad": bool(kwargs.get("no_grad", True)),
            },
        )
        if metadata is not None or not _expect_error_metadata_declared(
            kwargs.get("tensor_dtypes")
        ):
            return None
        try:
            return _build_expect_error_metadata(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=initial_state,
                cu_seqlens=cu_seqlens,
                seqused=seqused,
                layout=layout,
                kwargs=kwargs,
            )
        except Exception:
            reset_mode()
            raise

    attrs, inputs, c = inputs_mod.extract_op_inputs_and_config(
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
        scale=scale,
        output_final_state=output_final_state,
        return_intermediate_states=return_intermediate_states,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        disable_recompute=disable_recompute,
        layout=layout,
        extra_kwargs=kwargs,
    )
    set_active_case(c)

    forced_template = (
        _perf_template()
        if (c["suite"] == "performance" or "GDN_PERF_TEMPLATE" in os.environ)
        else None
    )

    enter_mode(c)
    try:
        if metadata is None:
            if not _metadata_slot_declared(kwargs.get("tensor_dtypes")):
                return None
            generated = _produce_for_config(inputs, c, template=forced_template)
            if generated.dtype != torch.int32 or generated.device != q.device:
                generated = generated.to(dtype=torch.int32, device=q.device)
            logging.info(
                "[%s] prepared dynamic FlashGDN metadata: shape=%s inference=%s enable_grad=%s",
                c["id"],
                tuple(generated.shape),
                c["inference"],
                c["enable_grad"],
            )
            return {"metadata": generated}

        generated = _produce_for_config(inputs, c, template=forced_template)
        _copy_metadata_inplace(metadata, generated)
        logging.info(
            "[%s] prepared FlashGDN metadata: shape=%s inference=%s enable_grad=%s",
            c["id"],
            tuple(metadata.shape),
            c["inference"],
            c["enable_grad"],
        )
        return None
    except Exception:
        reset_mode()
        raise


def run_adapter(
    q=None,
    k=None,
    v=None,
    g=None,
    beta=None,
    metadata=None,
    initial_state=None,
    A_log=None,
    dt_bias=None,
    cu_seqlens=None,
    cu_seqlens_cpu=None,
    seqused=None,
    **kwargs,
):
    """Materialize dynamic ``(-1,)`` metadata for ``spec.flash_gdn`` suites.

    Unlike direct ``run()``, adapter suites manage inference/grad context
    locally inside ``gdn_ttk_ops.flash_gdn``, so this hook never leaves
    ``inference_mode`` active.
    """
    cu_seqlens_cpu, seqused = inputs_mod.normalize_length_args(cu_seqlens_cpu, seqused)
    if cu_seqlens_cpu is not None:
        kwargs = dict(kwargs, cu_seqlens_cpu=cu_seqlens_cpu)
    reset_mode()
    runtime.load()
    if inputs_mod.expect_error(kwargs):
        clear_active_case()
        if metadata is not None or not _expect_error_metadata_declared(
            kwargs.get("tensor_dtypes")
        ):
            return None
        layout = kwargs.get("layout", "TND")
        with torch.inference_mode(bool(kwargs.get("inference", True))), torch.no_grad():
            return _build_expect_error_metadata(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=initial_state,
                cu_seqlens=cu_seqlens,
                seqused=seqused,
                layout=layout,
                kwargs=kwargs,
            )
    if metadata is not None:
        return None
    if not _metadata_slot_declared(kwargs.get("tensor_dtypes")):
        return None
    inputs = [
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
    ]
    c = inputs_mod.configuration(inputs, kwargs)
    set_active_case(c)
    if c["suite"] in ("meta", "meta_negative"):
        return {
            "metadata": torch.empty(
                (inputs_mod.metadata_capacity(c),),
                dtype=torch.int32,
                device=q.device,
            )
        }
    with torch.inference_mode(c["inference"]), torch.no_grad():
        generated = _produce_for_config(inputs, c)
    if generated.dtype != torch.int32 or generated.device != q.device:
        generated = generated.to(dtype=torch.int32, device=q.device)
    logging.info(
        "[%s] prepared dynamic FlashGDN adapter metadata: shape=%s suite=%s inference=%s",
        c["id"],
        tuple(generated.shape),
        c["suite"],
        c["inference"],
    )
    return {"metadata": generated}
