# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Deterministic, mutually consistent CPU inputs for FlashAttnGrad tests."""

import math

import torch

from . import fusionop_enabled
from .golden import forward_saved


def _padded_last_dim_view(tensor):
    storage = torch.zeros(
        (*tensor.shape[:-1], tensor.shape[-1] + 1), dtype=tensor.dtype
    )
    view = storage[..., : tensor.shape[-1]]
    view.copy_(tensor)
    return view


def _list(case, key, count, default):
    vals = case.get(key)
    vals = [default] * count if vals is None else [int(x) for x in vals]
    if len(vals) != count or any(x < 0 for x in vals):
        raise ValueError(f"{key} must contain {count} nonnegative physical lengths")
    return vals


def _cum(lengths):
    return torch.tensor(
        [0] + list(torch.tensor(lengths).cumsum(0).tolist()), dtype=torch.int32
    )


def make_inputs(case):
    """13 CPU inputs in the real Torch schema order; dynamic metadata is None."""
    layout = str(case.get("layout", "BSND"))
    if layout not in ("BSND", "BNSD", "TND"):
        raise ValueError(f"unsupported layout {layout}")
    dtype_name = str(case.get("dtype", "float16")).lower()
    dtype = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }.get(dtype_name)
    if dtype is None:
        raise ValueError(f"unsupported FAG dtype {dtype_name}")
    batch, s1, s2 = (
        int(case.get("B", 1)),
        int(case.get("S1", 64)),
        int(case.get("S2", 64)),
    )
    n1, n2 = int(case.get("N1", 4)), int(case.get("N2", 4))
    dim, dim_v = int(case.get("D", 128)), int(case.get("Dv", case.get("D", 128)))
    if batch < 1 or n2 < 1 or n1 < 1 or n1 % n2 or min(s1, s2) < 0:
        raise ValueError("invalid FAG batch/sequence/head dimensions")
    if not (1 <= dim <= 768 and (dim_v == dim or (dim, dim_v) == (192, 128))):
        raise ValueError("unsupported FAG D/Dv combination")
    physical_q = _list(case, "q_lengths", batch, s1)
    physical_k = _list(case, "kv_lengths", batch, s2)
    if layout != "TND" and (physical_q != [s1] * batch or physical_k != [s2] * batch):
        raise ValueError(
            "fixed layouts have uniform physical lengths; use seqused for effective prefixes"
        )

    def lengths(key, physical):
        values = case.get(key)
        if values is None:
            return None
        result = [int(x) for x in values]
        if len(result) != batch or any(
            x < 0 or x > p for x, p in zip(result, physical)
        ):
            raise ValueError(f"invalid {key}")
        return torch.tensor(result, dtype=torch.int32)

    used_q, used_k = lengths("seqused_q", physical_q), lengths("seqused_kv", physical_k)
    fusionop = fusionop_enabled()
    seed = int(case.get("seed", 42))
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def shape(heads, physical, dim_):
        if layout == "TND":
            return (sum(physical), heads, dim_)
        if layout == "BNSD":
            return (batch, heads, physical[0], dim_)
        return (batch, physical[0], heads, dim_)

    def truncated_normal(dims):
        # Inverse-CDF sampling is torch.nn.init.trunc_normal_'s algorithm,
        # with an explicit local generator to avoid changing global RNG state.
        lo = (1.0 + math.erf(-3.0 / math.sqrt(2.0))) / 2.0
        hi = (1.0 + math.erf(3.0 / math.sqrt(2.0))) / 2.0
        uniform = torch.empty(dims, dtype=torch.float32).uniform_(
            2.0 * lo - 1.0, 2.0 * hi - 1.0, generator=generator
        )
        return uniform.erfinv_().mul_(math.sqrt(2.0)).clamp_(-3.0, 3.0).to(dtype)

    def random_tensor(heads, physical, width, offset):
        if fusionop:
            # FusionOp range_type=0 samples BNSD before converting to the API layout.
            b, s = (1, sum(physical)) if layout == "TND" else (batch, physical[0])
            values = torch.randn(
                (b, heads, s, width),
                dtype=torch.float32,
                generator=generator.manual_seed(seed + offset),
            ).to(dtype)
            if layout != "BNSD":
                values = values.transpose(1, 2).contiguous()
            if layout == "TND":
                values = values.squeeze(0)
        else:
            values = truncated_normal(shape(heads, physical, width))
        return (
            _padded_last_dim_view(values)
            if case.get("noncontiguous", False)
            else values
        )

    q = random_tensor(n1, physical_q, dim, 0)
    k = random_tensor(n2, physical_k, dim, 1)
    v = random_tensor(n2, physical_k, dim_v, 2)
    dout = random_tensor(n1, physical_q, dim_v, 3)
    sinks = None
    if case.get("use_sinks", False):
        if fusionop:
            generator.manual_seed(seed + 100)
        noise = torch.randn((n1,), dtype=torch.float32, generator=generator)
        if fusionop:
            sinks = noise * 0.3
        else:
            sinks = noise * 0.5 + float(case.get("sink_scale", 1.0))
    mode = int(case.get("mask_mode", 0))
    attn_mask = (
        torch.triu(torch.ones((2048, 2048), dtype=torch.int8), diagonal=1)
        if mode in (3, 4)
        else None
    )
    inputs = [
        q,
        k,
        v,
        dout,
        None,
        None,
        _cum(physical_q) if layout == "TND" else None,
        _cum(physical_k) if layout == "TND" else None,
        used_q,
        used_k,
        sinks,
        attn_mask,
        None,
    ]
    attrs = dict(
        softmax_scale=float(case.get("softmax_scale", 0.0)),
        mask_mode=mode,
        win_left=int(case.get("win_left", -1)),
        win_right=int(case.get("win_right", -1)),
        max_seqlen_q=max(physical_q),
        max_seqlen_kv=max(physical_k),
        layout_q=layout,
        layout_kv=layout,
        layout_out=layout,
    )
    output, lse = forward_saved(inputs, **attrs)
    # FusionOp materializes FP32 output before saving the operator input.
    output = (output.float() if fusionop else output).to(dtype)
    inputs[4] = (
        _padded_last_dim_view(output) if case.get("noncontiguous", False) else output
    )
    inputs[5] = lse.to(torch.float32)
    return tuple(inputs)
