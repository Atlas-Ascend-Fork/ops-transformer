#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""norm_rope_concat_grad 的 TTK 多路径 TestSpec golden。

前向：query/key 各自 Norm（norm_type/norm_added_type: 0=NONE, 1=LAYER_NORM,
2=LAYER_NORM_AFFINE）后按 concat_order 在 sequence 维拼接，转置为
(B, H, S_total, D) 后对前 seqRope 个位置施加 RoPE（rope_type: 0=NONE,
1=INTERLEAVE, 2=HALF），value 不做 Norm/RoPE 仅拼接。

反向：对 gradQueryOutput/gradKeyOutput 先做 RoPE 反向，再按 concat_order
切分主路/encoder 路，最后做 Norm 反向；value 梯度按 concat_order 切分透传。
LayerNorm 反向（Mean 在最后一维）：
    xhat = (x - mean) * rstd
    dxhat = g * weight (AFFINE) 或 g (非 AFFINE)
    grad_x = rstd * (dxhat - mean_D(dxhat) - xhat * mean_D(dxhat * xhat))
    grad_weight = sum_{B,S,H}(g * xhat), grad_bias = sum_{B,S,H}(g) (仅 AFFINE)
RoPE 反向（负号掩码）：
    INTERLEAVE: grad = g*cos + swap_adj(g*sin) * (+1,-1,...)
    HALF:       grad = g*cos + swap_half(g*sin) * (+1,...,-1,...)

非 AFFINE 的 grad_norm_* 输出及缺失 encoder/value 输出返回 None（与用例中
None 占位对应）。所有路径统一升 FP32 计算，再转回主输入 dtype。
"""

__spec__ = {
    "norm_rope_concat_grad": "NormRopeConcatGradKernelSpec",
    "aclnnNormRopeConcatBackward": "AclnnNormRopeConcatBackwardSpec",
}

import numpy as np

try:
    from ml_dtypes import bfloat16 as _bf16
except ImportError:  # pragma: no cover
    _bf16 = None


def _dtype_name(obj):
    if obj is None:
        return None
    if isinstance(obj, np.ndarray):
        return str(obj.dtype)
    import torch

    if isinstance(obj, torch.Tensor):
        return str(obj.dtype).replace("torch.", "")
    return str(getattr(obj, "dtype", ""))


def _to_f32(obj):
    if obj is None:
        return None
    if isinstance(obj, np.ndarray):
        return obj if obj.dtype == np.float32 else obj.astype(np.float32)
    import torch

    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().float().numpy()
    return np.asarray(obj, dtype=np.float32)


def _output_target(obj):
    name = _dtype_name(obj)
    if name and "bfloat16" in name:
        return "bfloat16"
    if name and ("float16" in name or "half" in name):
        return "float16"
    return "float32"


def _cast_out(arr, target):
    if arr is None:
        return None
    if target == "bfloat16":
        if _bf16 is None:
            return arr.astype(np.float32)
        return arr.astype(_bf16)
    if target == "float16":
        return arr.astype(np.float16)
    return arr.astype(np.float32)


def _rope_backward(g, sin, cos, rope_type):
    rope_type = int(rope_type)
    if rope_type == 0:
        return g
    if sin is None or cos is None:
        raise ValueError("ropeType != 0 需要 ropeSin/ropeCos")
    r = min(sin.shape[0], g.shape[2])
    if r <= 0:
        return g
    out = g.copy()
    sub = g[:, :, :r, :]
    s = sin[:r]
    c = cos[:r]
    gs = sub * s
    if rope_type == 1:
        rot = np.empty_like(gs)
        rot[..., 0::2] = gs[..., 1::2]
        rot[..., 1::2] = -gs[..., 0::2]
    elif rope_type == 2:
        half = gs.shape[-1] // 2
        rot = np.concatenate((gs[..., half:], -gs[..., :half]), axis=-1)
    else:
        raise ValueError(f"非法 ropeType={rope_type}")
    out[:, :, :r, :] = sub * c + rot
    return out


def _norm_grad(g, x, mean, rstd, weight, norm_type):
    norm_type = int(norm_type)
    if norm_type == 0:
        return g, None, None
    if mean is None or rstd is None:
        raise ValueError("normType != 0 需要 norm mean/rstd")
    xhat = (x - mean) * rstd
    if norm_type == 2:
        if weight is None:
            raise ValueError("normType == 2 需要 norm weight")
        grad_weight = np.sum(g * xhat, axis=(0, 1, 2))
        grad_bias = np.sum(g, axis=(0, 1, 2))
        dxhat = g * weight
    elif norm_type == 1:
        dxhat = g
        grad_weight = grad_bias = None
    else:
        raise ValueError(f"非法 normType={norm_type}")
    mean_dx = np.mean(dxhat, axis=-1, keepdims=True)
    mean_dx_x = np.mean(dxhat * xhat, axis=-1, keepdims=True)
    grad_x = rstd * (dxhat - mean_dx - xhat * mean_dx_x)
    return grad_x, grad_weight, grad_bias


def _ref_norm_rope_concat_grad(
    inputs, norm_type, norm_added_type, rope_type, concat_order, target
):
    (
        gq_out,
        gk_out,
        gv_out,
        query,
        key,
        enc_q,
        enc_k,
        nq_w,
        nq_mean,
        nq_rstd,
        nk_w,
        nk_mean,
        nk_rstd,
        naq_w,
        naq_mean,
        naq_rstd,
        nak_w,
        nak_mean,
        nak_rstd,
        rope_sin,
        rope_cos,
    ) = inputs
    norm_type = int(norm_type)
    norm_added_type = int(norm_added_type)
    rope_type = int(rope_type)
    concat_order = int(concat_order)

    f = _to_f32
    gq_out, gk_out, gv_out = f(gq_out), f(gk_out), f(gv_out)
    query, key, enc_q, enc_k = f(query), f(key), f(enc_q), f(enc_k)
    nq_w, nq_mean, nq_rstd = f(nq_w), f(nq_mean), f(nq_rstd)
    nk_w, nk_mean, nk_rstd = f(nk_w), f(nk_mean), f(nk_rstd)
    naq_w, naq_mean, naq_rstd = f(naq_w), f(naq_mean), f(naq_rstd)
    nak_w, nak_mean, nak_rstd = f(nak_w), f(nak_mean), f(nak_rstd)
    rope_sin, rope_cos = f(rope_sin), f(rope_cos)

    def _qk_path(grad_out, x, enc, w, mean, rstd, aw, amean, arstd, ntype, atype):
        g_total = _rope_backward(grad_out, rope_sin, rope_cos, rope_type)
        s = x.shape[1]
        se = enc.shape[1] if enc is not None else 0
        if g_total.shape[2] != s + se:
            raise ValueError(
                f"grad seq {g_total.shape[2]} != main seq {s} + encoder seq {se}"
            )
        if concat_order == 0:
            g_main = g_total[:, :, :s, :]
            g_enc = g_total[:, :, s : s + se, :] if enc is not None else None
        else:
            g_enc = g_total[:, :, :se, :] if enc is not None else None
            g_main = g_total[:, :, se : se + s, :]
        g_main = np.transpose(g_main, (0, 2, 1, 3))
        gx, gw, gb = _norm_grad(g_main, x, mean, rstd, w, ntype)
        gxe = gwe = gbe = None
        if enc is not None:
            g_enc = np.transpose(g_enc, (0, 2, 1, 3))
            gxe, gwe, gbe = _norm_grad(g_enc, enc, amean, arstd, aw, atype)
        return gx, gw, gb, gxe, gwe, gbe

    gq, gq_w, gq_b, geq, geq_w, geq_b = _qk_path(
        gq_out,
        query,
        enc_q,
        nq_w,
        nq_mean,
        nq_rstd,
        naq_w,
        naq_mean,
        naq_rstd,
        norm_type,
        norm_added_type,
    )
    gk, gk_w, gk_b, gek, gek_w, gek_b = _qk_path(
        gk_out,
        key,
        enc_k,
        nk_w,
        nk_mean,
        nk_rstd,
        nak_w,
        nak_mean,
        nak_rstd,
        norm_type,
        norm_added_type,
    )

    sv = key.shape[1]
    sev = enc_k.shape[1] if enc_k is not None else 0
    if gv_out.shape[2] != sv + sev:
        raise ValueError(
            f"gradValue seq {gv_out.shape[2]} != value seq {sv} + encoder seq {sev}"
        )
    if concat_order == 0:
        gv_main = gv_out[:, :, :sv, :]
        gv_enc = gv_out[:, :, sv : sv + sev, :] if enc_k is not None else None
    else:
        gv_enc = gv_out[:, :, :sev, :] if enc_k is not None else None
        gv_main = gv_out[:, :, sev : sev + sv, :]
    gv = np.transpose(gv_main, (0, 2, 1, 3))
    gve = np.transpose(gv_enc, (0, 2, 1, 3)) if gv_enc is not None else None

    results = [
        gq,
        gk,
        gv,
        geq,
        gek,
        gve,
        gq_w,
        gq_b,
        gk_w,
        gk_b,
        geq_w,
        geq_b,
        gek_w,
        gek_b,
    ]
    return [_cast_out(arr, target) for arr in results]


def _pick(kwargs, snake, camel, default=0):
    if snake in kwargs:
        return kwargs[snake]
    if camel in kwargs:
        return kwargs[camel]
    return default


class NormRopeConcatGradKernelSpec:
    """norm_rope_concat_grad 的 Kernel/GEIR 流程 golden（输入为 numpy.ndarray）。"""

    def golden(*args, **kwargs):
        if len(args) < 21:
            raise ValueError(f"norm_rope_concat_grad 需要 21 个输入, 收到 {len(args)}")
        target = _output_target(args[0])
        return _ref_norm_rope_concat_grad(
            args[:21],
            _pick(kwargs, "norm_type", "normType", 0),
            _pick(kwargs, "norm_added_type", "normAddedType", 0),
            _pick(kwargs, "rope_type", "ropeType", 0),
            _pick(kwargs, "concat_order", "concatOrder", 0),
            target,
        )


class AclnnNormRopeConcatBackwardSpec:
    """aclnnNormRopeConcatBackward 的 ACLNN 流程 golden（输入为 torch.Tensor）。"""

    def golden(*args, **kwargs):
        if len(args) < 25:
            raise ValueError(
                f"aclnnNormRopeConcatBackward 需要至少 25 个位置参数, 收到 {len(args)}"
            )
        target = _output_target(args[0])
        return _ref_norm_rope_concat_grad(
            args[:21],
            args[21],
            args[22],
            args[23],
            args[24],
            target,
        )
