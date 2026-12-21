# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent NPU benchmark following FusionOp flash_attn_libs.block_bnsd_attention_bw_xpu.

Compute each effective sequence separately. Keep all query heads together for
the BMMs and preserve the per-tile, per-batch reduction order for dSink.
"""

import torch

from .reference_common import batch_views, score_mask, stats_batch

_TILE = 512


def _bmm(lhs, rhs):
    return torch.bmm(lhs, rhs, out_dtype=torch.float32)


def _batch(data, q, k, v, dout, saved, lse, sinks):
    nq, nk = q.shape[1], k.shape[1]
    group = data["group"]
    scale = data["scale"]
    dq, dk, dv = (torch.zeros_like(t, dtype=torch.float32) for t in (q, k, v))
    dsink = torch.zeros_like(sinks) if sinks is not None else None

    def sum_heads(grad):
        return grad.unflatten(0, (data["n_k"], group)).sum(1)

    for i in range(0, nq, _TILE):
        end = min(i + _TILE, nq)
        qi, dy = q[:, i:end], dout[:, i:end]
        norm = lse[:, i:end, None]
        delta = (saved[:, i:end].float() * dy.float()).sum(-1, keepdim=True)
        if sinks is not None:
            sink_prob = (sinks[:, None, None] - norm).exp()
        for j in range(0, nk, _TILE):
            stop = min(j + _TILE, nk)
            kj = k[:, j:stop].repeat_interleave(group, dim=0)
            vj = v[:, j:stop].repeat_interleave(group, dim=0)
            p = _bmm(qi, kj.transpose(1, 2)).mul_(scale).sub_(norm).exp_()
            if data["mode"]:
                valid = score_mask(
                    i,
                    end,
                    nq,
                    nk,
                    data["mode"],
                    data["left"],
                    data["right"],
                    kv_begin=j,
                    kv_end=stop,
                )
                p.masked_fill_(~valid.to(q.device), 0.0)
            dp = _bmm(dy, vj.transpose(1, 2))
            if dsink is not None:
                # Reduce all (query, key) contributions at once before rounding P.
                dsink.sub_((sink_prob * (p * dp)).unsqueeze(0).sum((0, 2, 3)))
            ds = dp.sub_(delta).mul_(p).to(q.dtype)
            dq[:, i:end].add_(_bmm(ds, kj).mul_(scale))
            dk[:, j:stop].add_(sum_heads(_bmm(ds.transpose(1, 2), qi).mul_(scale)))
            dv[:, j:stop].add_(sum_heads(_bmm(p.transpose(1, 2).to(dy.dtype), dy)))
    return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), dsink


def backward_npu(data):
    """Use the worker's current device, never the operator under test."""
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        raise RuntimeError("FAG_TEST_PROFILE=fusionop requires torch_npu and an NPU")
    device = torch.device("npu", torch.npu.current_device())
    dq, dk, dv = (torch.zeros_like(data[name]) for name in ("q", "k", "v"))
    sinks = data["sinks"]
    dsink = torch.zeros_like(sinks) if sinks is not None else None
    if sinks is not None:
        sinks = sinks.to(device)
    for b in range(data["batches"]):
        nq, nk = data["used_q"][b], data["used_k"][b]
        if not nq or not nk:
            continue
        q, dout, saved, gq = batch_views(
            data, [data["q"], data["dout"], data["attn_out"], dq], b
        )
        k, v, gk, gv = batch_views(
            data, [data["k"], data["v"], dk, dv], b, query_side=False
        )
        lse = stats_batch(
            data["softmax_lse"], data["layout"], b, data["cq"][b], data["physical_q"][b]
        )
        tensors = (
            q[:, :nq],
            k[:, :nk],
            v[:, :nk],
            dout[:, :nq],
            saved[:, :nq],
            lse[:, :nq],
        )
        grads = _batch(data, *(t.contiguous().to(device) for t in tensors), sinks)
        gq[:, :nq], gk[:, :nk], gv[:, :nk] = (t.cpu() for t in grads[:3])
        if dsink is not None:
            dsink.add_(grads[3].cpu())
    return [dq, dk, dv, dsink]
