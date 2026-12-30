# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent low-precision benchmarks for three-way comparison.

The default CPU path uses Q/K/V/dOut and saved out/LSE from the actual input
tensors. Arithmetic/accumulation is FP32; P and unscaled dS are rounded to the
input dtype before gradient matmuls, as in the SFAG benchmark. Scaling follows
the gradient matmul. dSink uses unrounded P/dP and remains FP32.
"""

import torch

from . import fusionop_enabled
from .reference_common import batch_views, prepare, row_blocks, score_mask, stats_batch


@torch.no_grad()
def backward(inputs, *, sink_stats=None, **attrs):
    data = prepare(inputs, attrs)
    if fusionop_enabled():
        from .fusionop_reference import backward_npu

        return backward_npu(data)

    accum_q = torch.zeros_like(data["q"], dtype=torch.float32)
    accum_k = torch.zeros_like(data["k"], dtype=torch.float32)
    accum_v = torch.zeros_like(data["v"], dtype=torch.float32)
    accum_sink = (
        None
        if data["sinks"] is None
        else torch.zeros_like(data["sinks"], dtype=torch.float32)
    )
    if accum_sink is not None and sink_stats is not None:
        # Collect the scale of the signed reduction before cancellation.
        sink_stats["row_l1"] = torch.zeros_like(accum_sink, dtype=torch.float64)
        sink_stats["rows"] = 0
    dtype = data["q"].dtype
    for batch in range(data["batches"]):
        nq, nk = data["used_q"][batch], data["used_k"][batch]
        if nq == 0 or nk == 0:
            continue
        q, dout, saved_out, grad_q = batch_views(
            data, [data["q"], data["dout"], data["attn_out"], accum_q], batch
        )
        k, v, grad_k, grad_v = batch_views(
            data, [data["k"], data["v"], accum_k, accum_v], batch, query_side=False
        )
        saved_lse = stats_batch(
            data["softmax_lse"],
            data["layout"],
            batch,
            data["cq"][batch],
            data["physical_q"][batch],
        )
        for hq in range(data["n_q"]):
            hkv = hq // data["group"]
            key = k[hkv, :nk].float()
            value = v[hkv, :nk].float()
            for start, stop in row_blocks(nq):
                query = q[hq, start:stop].float()
                upstream = dout[hq, start:stop].float()
                norm = saved_lse[hq, start:stop].float()
                allowed = score_mask(
                    start, stop, nq, nk, data["mode"], data["left"], data["right"]
                )
                logits = torch.matmul(query, key.transpose(0, 1)) * data["scale"]
                probability = torch.exp(logits - norm.unsqueeze(1))
                probability.masked_fill_(~allowed, 0.0)
                grad_probability = torch.matmul(upstream, value.transpose(0, 1))
                sfmg = torch.sum(
                    upstream * saved_out[hq, start:stop].float(), dim=-1, keepdim=True
                )
                grad_scores = probability * (grad_probability - sfmg)
                if accum_sink is not None:
                    sink_probability = torch.exp(data["sinks"][hq].float() - norm)
                    terms = sink_probability * torch.sum(
                        probability * grad_probability, dim=-1
                    )
                    accum_sink[hq] -= terms.sum()
                    if sink_stats is not None:
                        sink_stats["row_l1"][hq] += terms.abs().sum(dtype=torch.float64)
                        if hq == 0:  # The visibility mask is shared across heads.
                            sink_stats["rows"] += int(allowed.any(dim=1).sum())
                rounded_p = probability.to(dtype).float()
                rounded_ds = grad_scores.to(dtype).float()
                grad_q[hq, start:stop] = torch.matmul(rounded_ds, key) * data["scale"]
                grad_k[hkv, :nk] += (
                    torch.matmul(rounded_ds.transpose(0, 1), query) * data["scale"]
                )
                grad_v[hkv, :nk] += torch.matmul(rounded_p.transpose(0, 1), upstream)
    return [
        accum_q.to(data["q"].dtype),
        accum_k.to(data["k"].dtype),
        accum_v.to(data["v"].dtype),
        accum_sink,
    ]
