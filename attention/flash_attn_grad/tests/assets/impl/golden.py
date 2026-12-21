# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""FP64 FlashAttnGrad formula using the actual saved out and natural-log LSE.

Formula source: FAG_PTO_TEST/test_flash_attn_grad-binary-msprof.py,
_golden_head_rows/_build_sequence_case_data. Here arithmetic is CPU FP64,
independent of device implementation, partitioning and intermediate rounding.
FAG LSE includes the sink contribution, unlike the SFAG example's LSE mode.
"""

import torch

from . import fusionop_enabled
from .reference_common import batch_views, prepare, row_blocks, score_mask, stats_batch


@torch.no_grad()
def forward_saved(inputs, **attrs):
    """Return FP64 output/LSE. Caller alone applies public saved-state dtypes."""
    data = prepare(inputs, attrs, require_saved=False)
    output = torch.zeros_like(data["dout"], dtype=torch.float64)
    lse = torch.full(data["lse_shape"], float("inf"), dtype=torch.float64)
    for batch in range(data["batches"]):
        nq, nk = data["used_q"][batch], data["used_k"][batch]
        if not nq:
            continue
        q, out = batch_views(data, [data["q"], output], batch)
        k, v = batch_views(data, [data["k"], data["v"]], batch, query_side=False)
        saved = stats_batch(
            lse, data["layout"], batch, data["cq"][batch], data["physical_q"][batch]
        )
        for head in range(data["n_q"]):
            kh, vh = (
                k[head // data["group"], :nk].double(),
                v[head // data["group"], :nk].double(),
            )
            sink = None if data["sinks"] is None else data["sinks"][head].double()
            if not nk:
                if sink is not None:
                    saved[head, :nq] = sink
                continue
            for begin, end in row_blocks(nq):
                valid = score_mask(
                    begin, end, nq, nk, data["mode"], data["left"], data["right"]
                )
                scores = (q[head, begin:end].double() @ kh.T) * data["scale"]
                scores.masked_fill_(~valid, -torch.inf)
                row_lse = torch.logsumexp(scores, dim=-1)
                if sink is not None:
                    row_lse = torch.logaddexp(row_lse, sink)
                # No valid KV and no sink uses the FAG zero-row convention.
                finite_row = torch.isfinite(row_lse)
                safe_lse = torch.where(finite_row, row_lse, torch.zeros_like(row_lse))
                p = torch.where(
                    valid & finite_row[:, None], (scores - safe_lse[:, None]).exp(), 0.0
                )
                out[head, begin:end] = p @ vh
                saved[head, begin:end] = torch.where(
                    finite_row, row_lse, torch.full_like(row_lse, torch.inf)
                )
    return output, lse


@torch.no_grad()
def backward(inputs, **attrs):
    """FP64 gradients, preserving saved-state quantization as part of the input."""
    data = prepare(inputs, attrs)
    fusionop = fusionop_enabled()
    dq, dk, dv = [
        torch.zeros_like(data[name], dtype=torch.float64) for name in ("q", "k", "v")
    ]
    dsink = (
        None
        if data["sinks"] is None
        else torch.zeros_like(data["sinks"], dtype=torch.float64)
    )
    for batch in range(data["batches"]):
        nq, nk = data["used_q"][batch], data["used_k"][batch]
        if not nq or not nk:
            continue
        q, dout, out, gq = batch_views(
            data, [data["q"], data["dout"], data["attn_out"], dq], batch
        )
        k, v, gk, gv = batch_views(
            data, [data["k"], data["v"], dk, dv], batch, query_side=False
        )
        lse = stats_batch(
            data["softmax_lse"],
            data["layout"],
            batch,
            data["cq"][batch],
            data["physical_q"][batch],
        )
        for head in range(data["n_q"]):
            kv_head = head // data["group"]
            kh, vh = k[kv_head, :nk].double(), v[kv_head, :nk].double()
            for begin, end in row_blocks(nq):
                qh, dh = q[head, begin:end].double(), dout[head, begin:end].double()
                saved_lse = lse[head, begin:end].double()
                valid = score_mask(
                    begin, end, nq, nk, data["mode"], data["left"], data["right"]
                )
                scores = (qh @ kh.T) * data["scale"]
                p = torch.where(valid, (scores - saved_lse[:, None]).exp(), 0.0)
                dp = dh @ vh.T
                delta = (dh * out[head, begin:end].double()).sum(dim=-1, keepdim=True)
                ds = p * (dp - delta)
                gq[head, begin:end] = (ds @ kh) * data["scale"]
                gk[kv_head, :nk] += (ds.T @ qh) * data["scale"]
                gv[kv_head, :nk] += p.T @ dh
                if dsink is not None:
                    p_sink = (data["sinks"][head].double() - saved_lse).exp()
                    if fusionop:
                        # FusionOp multiplies each contribution before reducing keys.
                        dsink[head] -= (p_sink[:, None] * (p * dp)).sum()
                    else:
                        dsink[head] -= (p_sink * (p * dp).sum(dim=-1)).sum()
    return [dq, dk, dv, dsink]
