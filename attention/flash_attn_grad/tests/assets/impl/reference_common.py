# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Layout/sequence helpers shared by the two independent arithmetic paths.

Only geometry is shared: the FP64 formula and FP32/rounded benchmark each
implement their own backward arithmetic. No NPU operator is called here.
"""

import math

import torch


INPUT_NAMES = (
    "q",
    "k",
    "v",
    "dout",
    "attn_out",
    "softmax_lse",
    "cu_seqlens_q",
    "cu_seqlens_kv",
    "seqused_q",
    "seqused_kv",
    "sinks",
    "attn_mask",
    "metadata",
)
ATTRIBUTE_NAMES = (
    "softmax_scale",
    "mask_mode",
    "win_left",
    "win_right",
    "max_seqlen_q",
    "max_seqlen_kv",
    "layout_q",
    "layout_kv",
    "layout_out",
)
ROW_TILE = 128  # A CPU memory bound; unrelated to device tiling.


def as_inputs(inputs):
    if isinstance(inputs, dict):
        values = {name: inputs.get(name) for name in INPUT_NAMES}
    else:
        if len(inputs) != len(INPUT_NAMES):
            raise ValueError(f"expected 13 FAG input slots, got {len(inputs)}")
        values = dict(zip(INPUT_NAMES, inputs))
    for name, tensor in values.items():
        if tensor is not None:
            if not torch.is_tensor(tensor):
                tensor = torch.as_tensor(tensor)
            values[name] = tensor.detach().cpu()
    for name in INPUT_NAMES[:4]:
        if values[name] is None:
            raise ValueError(f"missing required input {name}")
    return values


def _lengths(tensor, count, name, physical):
    if tensor is None:
        return list(physical)
    if tensor.ndim != 1 or tensor.numel() != count:
        raise ValueError(f"{name} must have shape [{count}]")
    vals = [int(x) for x in tensor.tolist()]
    if any(x < 0 or x > cap for x, cap in zip(vals, physical)):
        raise ValueError(f"{name} exceeds physical sequence length")
    return vals


def _cumulative(tensor, total, name):
    if tensor is None or tensor.ndim != 1 or tensor.numel() < 2:
        raise ValueError(f"TND requires {name} with shape [B+1]")
    vals = [int(x) for x in tensor.tolist()]
    if vals[0] != 0 or vals[-1] != total or any(b < a for a, b in zip(vals, vals[1:])):
        raise ValueError(f"invalid {name}")
    return vals, [b - a for a, b in zip(vals, vals[1:])]


def prepare(inputs, attrs, *, require_saved=True):
    """Validate the saved-state contract and return physical/effective geometry."""
    data = as_inputs(inputs)
    layout = str(attrs.get("layout_q", "BSND"))
    if layout not in ("BSND", "BNSD", "TND"):
        raise ValueError(f"unsupported layout {layout}")
    if (
        attrs.get("layout_kv", layout) != layout
        or attrs.get("layout_out", layout) != layout
    ):
        raise ValueError("this FAG contract requires identical q/kv/output layouts")
    q, k, v, dout = (data[name] for name in INPUT_NAMES[:4])
    expected_ndim = 3 if layout == "TND" else 4
    if any(t.ndim != expected_ndim for t in (q, k, v, dout)):
        raise ValueError(f"{layout} requires rank {expected_ndim} tensors")
    haxis = 1 if layout in ("BNSD", "TND") else 2
    n_q, n_k = q.shape[haxis], k.shape[haxis]
    if n_k <= 0 or n_q <= 0 or n_q % n_k:
        raise ValueError("query head count must be a positive multiple of KV heads")
    if q.shape[-1] != k.shape[-1] or k.shape[:-1] != v.shape[:-1]:
        raise ValueError("incompatible q/k/v shapes")
    if q.shape[:-1] != dout.shape[:-1] or dout.shape[-1] != v.shape[-1]:
        raise ValueError("dout must follow query geometry and value head dimension")
    if layout == "TND":
        cq, physical_q = _cumulative(data["cu_seqlens_q"], q.shape[0], "cu_seqlens_q")
        ck, physical_k = _cumulative(data["cu_seqlens_kv"], k.shape[0], "cu_seqlens_kv")
        if len(cq) != len(ck):
            raise ValueError(
                "Q and KV cumulative lengths must describe the same batches"
            )
        batches = len(physical_q)
        lse_shape = (n_q, q.shape[0])
    else:
        if q.shape[0] != k.shape[0]:
            raise ValueError("Q and KV batch counts differ")
        batches = q.shape[0]
        saxis = 2 if layout == "BNSD" else 1
        physical_q = [q.shape[saxis]] * batches
        physical_k = [k.shape[saxis]] * batches
        cq, ck = [0] * batches, [0] * batches
        lse_shape = (batches, n_q, q.shape[saxis])
    used_q = _lengths(data["seqused_q"], batches, "seqused_q", physical_q)
    used_k = _lengths(data["seqused_kv"], batches, "seqused_kv", physical_k)
    if require_saved:
        if data["attn_out"] is None or data["softmax_lse"] is None:
            raise ValueError("FAG backward requires saved attn_out and softmax_lse")
        if (
            data["attn_out"].shape != dout.shape
            or tuple(data["softmax_lse"].shape) != lse_shape
        ):
            raise ValueError("saved attn_out or softmax_lse shape is inconsistent")
    if data["sinks"] is not None and tuple(data["sinks"].shape) != (n_q,):
        raise ValueError("sinks must have shape [Nq]")
    mode = int(attrs.get("mask_mode", 0))
    left, right = int(attrs.get("win_left", -1)), int(attrs.get("win_right", -1))
    if mode not in (0, 3, 4) or left < -1 or right < -1:
        raise ValueError("unsupported mask/window configuration")
    scale = float(attrs.get("softmax_scale", 0.0))
    if scale == 0.0:
        scale = 1.0 / math.sqrt(q.shape[-1])
    if not math.isfinite(scale):
        raise ValueError("softmax_scale must be finite")
    data.update(
        layout=layout,
        n_q=n_q,
        n_k=n_k,
        group=n_q // n_k,
        batches=batches,
        physical_q=physical_q,
        physical_k=physical_k,
        cq=cq,
        ck=ck,
        used_q=used_q,
        used_k=used_k,
        lse_shape=lse_shape,
        scale=scale,
        mode=mode,
        left=left,
        right=right,
    )
    return data


def tensor_batch(tensor, layout, batch, offset, length):
    """Return a writable [heads, physical_tokens, dim] view."""
    if layout == "TND":
        return tensor[offset : offset + length].transpose(0, 1)
    return tensor[batch] if layout == "BNSD" else tensor[batch].transpose(0, 1)


def stats_batch(tensor, layout, batch, offset, length):
    return tensor[:, offset : offset + length] if layout == "TND" else tensor[batch]


def batch_views(data, tensors, batch, *, query_side=True):
    prefix = "q" if query_side else "k"
    offset = data["c" + prefix][batch]
    length = data["physical_" + prefix][batch]
    return [tensor_batch(t, data["layout"], batch, offset, length) for t in tensors]


def score_mask(
    begin, end, q_used, kv_used, mode, left=-1, right=-1, *, kv_begin=0, kv_end=None
):
    """Logical attention mask, right-bottom aligned using effective lengths."""
    if kv_end is None:
        kv_end = kv_used
    rows = torch.arange(begin, end, dtype=torch.int64)[:, None]
    cols = torch.arange(kv_begin, kv_end, dtype=torch.int64)[None, :]
    if mode == 0 or (mode == 4 and left == right == -1):
        return torch.ones((end - begin, kv_end - kv_begin), dtype=torch.bool)
    center = rows + kv_used - q_used
    if mode == 3:
        return cols <= center
    valid = torch.ones((end - begin, kv_end - kv_begin), dtype=torch.bool)
    if left != -1:
        valid &= cols >= center - left
    if right != -1:
        valid &= cols <= center + right
    return valid


def row_blocks(count):
    for begin in range(0, count, ROW_TILE):
        yield begin, min(begin + ROW_TILE, count)
