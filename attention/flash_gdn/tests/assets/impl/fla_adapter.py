# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CUDA FLA peer for FlashGDN; no NPU, TTK, or DSL dependency.

``forward`` returns public ``(out, final_state, chunk_states)``.
``FLAThirdParty.forward_public`` preserves the 3-slot public tuple for direct
operator calls; ``FLAThirdParty.__call__`` packs valid regions for adapter suites.
"""

from functools import lru_cache
import importlib
import logging
import math
import os
from pathlib import Path
import sys

import torch

from . import inputs as inputs_mod
from . import output_contract


def enabled():
    value = os.environ.get("GDN_CROSS_CHECK_BACKEND", "cpu").lower()
    if value not in ("cpu", "fla"):
        raise ValueError("GDN_CROSS_CHECK_BACKEND must be cpu or fla")
    return value == "fla"


@lru_cache(None)
def chunk_entry():
    root = os.environ.get("FLA_ROOT")
    if root:
        folder = Path(root).expanduser().resolve()
        if not (folder / "fla/ops/gated_delta_rule/chunk.py").is_file():
            raise ValueError("FLA_ROOT must point to flash-linear-attention")
        sys.path.insert(0, str(folder))
    os.environ["FLA_DISABLE_BACKEND_DISPATCH"] = "1"
    backends = importlib.import_module("fla.backends")
    if not backends._DISPATCH_DISABLED:
        raise RuntimeError("Start Python with FLA_DISABLE_BACKEND_DISPATCH=1")
    module = importlib.import_module("fla.ops.gated_delta_rule.chunk")
    if root and not Path(module.__file__).resolve().is_relative_to(folder):
        raise RuntimeError("FLA was already imported from a different source tree")
    logging.info("FlashGDN FLA CUDA source=%s", module.__file__)
    return module.chunk_gated_delta_rule


def _lengths(batch, storage, packed, cu_seqlens, seqused, valid_lengths):
    lengths = None
    for name, tensor in (("cu_seqlens", cu_seqlens), ("seqused", seqused)):
        if tensor is None:
            continue
        if tensor.ndim != 1 or tensor.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"{name} must be a one-dimensional integer tensor")
        values = tensor.detach().cpu().tolist()
        if name == "cu_seqlens":
            if len(values) < 2 or values[0] != 0:
                raise ValueError(
                    "cu_seqlens must start at zero and describe a sequence"
                )
            values = [b - a for a, b in zip(values, values[1:])]
        if lengths is not None and lengths != values:
            raise ValueError("cu_seqlens and seqused disagree")
        lengths = values
    if valid_lengths is not None:
        values = list(valid_lengths)
        if lengths is not None and lengths != values:
            raise ValueError("valid_lengths disagrees with length tensors")
        lengths = values
    if lengths is None:
        lengths = [storage] * batch
    if not lengths or any(type(n) is not int or not 0 < n <= storage for n in lengths):
        raise ValueError("lengths must be positive integers within storage")
    if packed:
        if sum(lengths) != storage:
            raise ValueError("TND lengths must cover all tokens")
    elif len(lengths) != batch:
        raise ValueError("length count must equal batch size")
    return lengths


def forward(
    q,
    k,
    v,
    g,
    beta,
    metadata=None,
    initial_state=None,
    A_log=None,
    dt_bias=None,
    cu_seqlens=None,
    seqused=None,
    *,
    layout="TND",
    scale=None,
    output_final_state=False,
    return_intermediate_states=False,
    use_qk_l2norm_in_kernel=False,
    use_gate_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    disable_recompute=True,
    inference=None,
    valid_lengths=None,
):
    """Use CUDA FLA with GDN's public layouts and V-first state convention."""
    del metadata
    if layout not in ("TND", "BNSD", "BSND"):
        raise ValueError("layout must be TND, BNSD or BSND")
    if q.device.type != "cuda":
        raise RuntimeError("FLA GDN requires a CUDA GPU; no CPU/NPU fallback")
    rank = 3 if layout == "TND" else 4
    if any(x.ndim != rank or x.dtype != torch.bfloat16 for x in (q, k, v)):
        raise ValueError("Q/K/V must be BF16 with rank matching layout")
    if k.shape != q.shape:
        raise ValueError("Q/K shapes must match")
    for name, value in (
        ("k", k),
        ("v", v),
        ("g", g),
        ("beta", beta),
        ("initial_state", initial_state),
    ):
        if value is not None and value.device != q.device:
            raise ValueError(f"{name} must reside on the same CUDA device as q")
    if layout == "BNSD":
        q, k, v = [x.transpose(1, 2) for x in (q, k, v)]
    packed = layout == "TND"
    if packed:
        q, k, v, g, beta = [x.unsqueeze(0) for x in (q, k, v, g, beta)]
    batch, storage, hq, dk = q.shape
    hv, dv = v.shape[2:]
    if dk != 128 or dv != 128 or hv < hq or hv % hq or v.shape[:2] != q.shape[:2]:
        raise ValueError("GDN requires Dk=Dv=128 and Hv a positive multiple of Hq")
    if g.shape != v.shape[:3] or beta.shape != g.shape:
        raise ValueError("g/beta must have shape [B,S,Hv] or [T,Hv]")
    if any(x.dtype not in (torch.bfloat16, torch.float32) for x in (g, beta)):
        raise ValueError("g/beta must be BF16 or FP32")
    lengths = _lengths(batch, storage, packed, cu_seqlens, seqused, valid_lengths)
    if initial_state is not None and (
        initial_state.shape != (len(lengths), hv, dv, dk)
        or initial_state.dtype not in (torch.float32, torch.bfloat16)
    ):
        raise ValueError("initial_state must be BF16 or FP32 [N,Hv,Dv,Dk]")
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError("allow_neg_eigval requires beta sigmoid fusion")
    if scale is not None and (isinstance(scale, bool) or not math.isfinite(scale)):
        raise ValueError("scale must be finite")
    if use_gate_in_kernel:
        for name, value in (("A_log", A_log), ("dt_bias", dt_bias)):
            if value is None and name == "dt_bias":
                continue
            if (
                value is None
                or value.shape != (hv,)
                or value.dtype != torch.float32
                or value.device != q.device
            ):
                raise ValueError(f"{name} must be FP32 [Hv] on the same CUDA device")
    inference = (
        torch.is_inference_mode_enabled() if inference is None else bool(inference)
    )
    # This reference runs under no_grad, even outside inference_mode.
    want_chunks = return_intermediate_states
    entry = chunk_entry()
    with torch.inference_mode(inference), torch.no_grad():
        out = torch.zeros_like(v)
        finals = []
        count = (storage + 63) // 64
        shape = (
            (count + len(lengths), hv, dv, dk) if packed else (batch, count, hv, dv, dk)
        )
        chunks = (
            torch.zeros(shape, dtype=torch.bfloat16, device=q.device)
            if want_chunks
            else None
        )
        offset = 0
        for b, length in enumerate(lengths):
            start, physical = (offset, 0) if packed else (0, b)
            parts = [
                x[physical : physical + 1, start : start + length].contiguous()
                for x in (q, k, v, g, beta)
            ]
            state = (
                None
                if initial_state is None
                else initial_state[b : b + 1].float().contiguous().clone()
            )
            result = entry(
                *parts,
                scale=scale,
                initial_state=state,
                output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                use_gate_in_kernel=use_gate_in_kernel,
                A_log=A_log if use_gate_in_kernel else None,
                dt_bias=dt_bias if use_gate_in_kernel else None,
                use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
                allow_neg_eigval=allow_neg_eigval,
                state_v_first=True,
                return_intermediate_states=want_chunks,
                chunk_size=64,
            )
            if len(result) != (3 if want_chunks else 2):
                raise RuntimeError("FLA returned an unexpected output count")
            if result[0].shape != parts[2].shape or result[0].dtype != torch.bfloat16:
                raise RuntimeError("FLA output shape/dtype mismatch")
            out[physical : physical + 1, start : start + length] = result[0]
            if output_final_state:
                if (
                    result[1] is None
                    or result[1].shape != (1, hv, dv, dk)
                    or result[1].dtype != torch.float32
                ):
                    raise RuntimeError("FLA final_state must be FP32 [1,Hv,Dv,Dk]")
                finals.append(
                    result[1]
                    if initial_state is None
                    else result[1].to(initial_state.dtype)
                )
            if want_chunks:
                n = (length + 63) // 64
                if (
                    result[2].shape != (1, n, hv, dv, dk)
                    or result[2].dtype != torch.bfloat16
                ):
                    raise RuntimeError("FLA chunk_states shape/dtype mismatch")
                if packed:
                    base = start // 64 + b
                    chunks[base : base + n] = result[2][0]
                else:
                    chunks[b, :n] = result[2][0]
            offset += length
        torch.cuda.synchronize(q.device)
    return out[0] if packed else out, torch.cat(finals) if finals else None, chunks


class FLAThirdParty:
    """Accuracy/profiling peer with the 11-input GDN calling convention."""

    def forward_public(
        self,
        q,
        k,
        v,
        g,
        beta,
        metadata=None,
        initial_state=None,
        A_log=None,
        dt_bias=None,
        cu_seqlens=None,
        seqused=None,
        *,
        cu_seqlens_cpu=None,
        **kwargs,
    ):
        del cu_seqlens_cpu
        if "lower_bound" in kwargs:
            raise TypeError("GDN forward does not accept lower_bound")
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
        if c["suite"] not in ("accuracy", "performance"):
            raise ValueError("FLA peer supports accuracy and performance cases only")
        f = inputs_mod.effective(c)
        result = forward(
            q,
            k,
            v,
            g,
            beta,
            metadata=metadata,
            initial_state=initial_state if c["has_initial_state"] else None,
            A_log=A_log if f["use_gate_in_kernel"] else None,
            dt_bias=(
                dt_bias
                if f["use_gate_in_kernel"] and c["dt_bias_mode"] != "none"
                else None
            ),
            cu_seqlens=cu_seqlens if c["has_cu"] else None,
            seqused=seqused if c["has_used"] else None,
            layout=c["layout"],
            scale=f["scale"],
            output_final_state=f["output_final_state"],
            return_intermediate_states=f["return_intermediate_states"],
            use_qk_l2norm_in_kernel=f["use_qk_l2norm_in_kernel"],
            use_gate_in_kernel=f["use_gate_in_kernel"],
            use_beta_sigmoid_in_kernel=f["use_beta_sigmoid_in_kernel"],
            allow_neg_eigval=f["allow_neg_eigval"],
            disable_recompute=f["disable_recompute"],
            inference=c["inference"],
            valid_lengths=c["valid_lengths"],
        )
        output_contract.check(result, inputs, c, forward=False)
        return result

    def __call__(
        self,
        q,
        k,
        v,
        g,
        beta,
        metadata=None,
        initial_state=None,
        A_log=None,
        dt_bias=None,
        cu_seqlens=None,
        cu_seqlens_cpu=None,
        seqused=None,
        **kwargs,
    ):
        cu_seqlens_cpu, seqused = inputs_mod.normalize_length_args(
            cu_seqlens_cpu, seqused
        )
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
        result = self.forward_public(
            q,
            k,
            v,
            g,
            beta,
            metadata=metadata,
            initial_state=initial_state,
            A_log=A_log,
            dt_bias=dt_bias,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            seqused=seqused,
            **kwargs,
        )
        return output_contract.pack(result, c)
