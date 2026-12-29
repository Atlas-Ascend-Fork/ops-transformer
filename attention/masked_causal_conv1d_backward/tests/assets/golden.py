#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""MaskedCausalConv1dBackward TestSpec: kernel/GEIR (numpy) + aclnn (torch).

语义 (W=3):
  gradYMasked[i,j] = mask[j,i] * gradY[i,j]
  gradX[i,j]       = sum_{k=0}^{W-1} gradYMasked[i+k,j] * weight[W-1-k]
  gradWeight[k]    = sum_{j,i} gradYMasked[i+W-1-k,j] * x[i,j]

通路注册:
  - Kernel / GEIR: masked_causal_conv1d_backward / MaskedCausalConv1dBackward -> MaskedCausalConv1dBackwardKernelSpec
  - ACLNN:         aclnnMaskedCausalConv1dBackward                            -> AclnnMaskedCausalConv1dBackwardTestSpec
"""

import numpy as np
import torch

try:
    import ml_dtypes  # noqa: F401
except ImportError:  # pragma: no cover
    pass

__spec__ = {
    "masked_causal_conv1d_backward": "MaskedCausalConv1dBackwardKernelSpec",
    "MaskedCausalConv1dBackward": "MaskedCausalConv1dBackwardKernelSpec",
    "aclnnMaskedCausalConv1dBackward": "AclnnMaskedCausalConv1dBackwardTestSpec",
    "torch_npu.npu_masked_causal_conv1d_backward": "E2eMaskedCausalConv1dBackwardTestSpec",
}


class MaskedCausalConv1dBackwardKernelSpec:
    """Kernel / GEIR 通路 — golden 收 numpy.ndarray，返回 [grad_x, grad_weight]。"""

    @staticmethod
    def golden(grad_y, x, weight, mask=None, **kwargs):
        dtype = grad_y.dtype
        g_f = grad_y.astype(np.float32)
        x_f = x.astype(np.float32)
        w_f = weight.astype(np.float32)
        S, B, H = g_f.shape
        W = w_f.shape[0]

        if mask is not None:
            m = np.asarray(mask).astype(bool)
            g_masked = g_f * m.T[..., None]
        else:
            g_masked = g_f

        grad_x = np.zeros((S, B, H), dtype=np.float32)
        for k in range(W):
            if k == 0:
                grad_x += g_masked * w_f[W - 1 - k]
            else:
                grad_x[: S - k] += g_masked[k:] * w_f[W - 1 - k]

        grad_weight = np.zeros((W, H), dtype=np.float32)
        for k in range(W):
            shift = W - 1 - k
            if shift == 0:
                g_used = g_masked
            else:
                g_used = g_masked[shift:]
                if g_used.shape[0] == 0:
                    continue
            grad_weight[k] = np.sum(g_used * x_f[: g_used.shape[0]], axis=(0, 1))

        return [grad_x.astype(dtype, copy=False), grad_weight.astype(dtype, copy=False)]


class AclnnMaskedCausalConv1dBackwardTestSpec:
    """ACLNN 通路 — aclnnMaskedCausalConv1dBackward（torch.Tensor），返回 [gradXOut, gradWeightOut]。"""

    @staticmethod
    def golden(
        gradY, x, weight, maskOptional=None, gradXOut=None, gradWeightOut=None, **kwargs
    ):
        g = gradY.float()
        x_f = x.float()
        w_f = weight.float()
        S = g.shape[0]
        W = w_f.shape[0]

        m = maskOptional if maskOptional is not None else kwargs.get("mask")
        if m is not None:
            g = g * m.to(torch.bool).T.unsqueeze(-1).to(g.dtype)

        grad_x = torch.zeros_like(g)
        for k in range(W):
            if k == 0:
                grad_x = grad_x + g * w_f[W - 1 - k]
            else:
                grad_x[: S - k] = grad_x[: S - k] + g[k:] * w_f[W - 1 - k]

        grad_w = torch.zeros_like(w_f)
        for k in range(W):
            shift = W - 1 - k
            if shift == 0:
                g_used = g
            else:
                g_used = g[shift:]
                if g_used.shape[0] == 0:
                    continue
            grad_w[k] = torch.sum(g_used * x_f[: g_used.shape[0]], dim=(0, 1))

        target = gradXOut.dtype if gradXOut is not None else gradY.dtype
        grad_x = grad_x.to(target)
        grad_w = grad_w.to(target)
        if gradXOut is not None and gradWeightOut is not None:
            gradXOut.copy_(grad_x)
            gradWeightOut.copy_(grad_w)
            return [gradXOut, gradWeightOut]
        return [grad_x, grad_w]


class E2eMaskedCausalConv1dBackwardTestSpec:
    """E2E 通路 — torch_npu.npu_masked_causal_conv1d_backward(grad_output, input, weight, mask=None)。"""

    @staticmethod
    def golden(grad_output, input, weight, mask=None, **kwargs):
        return AclnnMaskedCausalConv1dBackwardTestSpec.golden(
            grad_output, input, weight, maskOptional=mask, **kwargs
        )
