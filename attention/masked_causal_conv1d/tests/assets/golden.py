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
"""MaskedCausalConv1d TestSpec: kernel/GEIR (numpy) + aclnn (torch).

语义 (W=3):
  y[i,j] = mask[j,i] * sum_{k=0}^{W-1} x[i-k,j] * weight[W-1-k]
  x/out: [S,B,H], weight: [W,H], mask: [B,S] bool (optional, None == all true)

通路注册:
  - Kernel / GEIR: masked_causal_conv1d / MaskedCausalConv1d -> MaskedCausalConv1dKernelSpec
  - ACLNN:         aclnnMaskedCausalConv1d                   -> AclnnMaskedCausalConv1dTestSpec
"""

import numpy as np
import torch

try:
    import ml_dtypes  # noqa: F401
except ImportError:  # pragma: no cover
    pass

__spec__ = {
    "masked_causal_conv1d": "MaskedCausalConv1dKernelSpec",
    "MaskedCausalConv1d": "MaskedCausalConv1dKernelSpec",
    "aclnnMaskedCausalConv1d": "AclnnMaskedCausalConv1dTestSpec",
    "torch_npu.npu_masked_causal_conv1d": "E2eMaskedCausalConv1dTestSpec",
}


class MaskedCausalConv1dKernelSpec:
    """Kernel / GEIR 通路 — golden 收 numpy.ndarray。"""

    @staticmethod
    def golden(x, weight, mask=None, **kwargs):
        dtype = x.dtype
        x_f = x.astype(np.float32)
        w_f = weight.astype(np.float32)
        S, B, H = x_f.shape
        W = w_f.shape[0]

        y = np.zeros((S, B, H), dtype=np.float32)
        for k in range(W):
            if k == 0:
                y += x_f * w_f[W - 1 - k]
            else:
                y[k:] += x_f[: S - k] * w_f[W - 1 - k]

        if mask is not None:
            m = np.asarray(mask).astype(bool)
            y *= m.T[..., None]

        return [y.astype(dtype, copy=False)]


class AclnnMaskedCausalConv1dTestSpec:
    """ACLNN 通路 — aclnnMaskedCausalConv1d(x, weight, maskOptional, out)（torch.Tensor）。"""

    @staticmethod
    def golden(x, weight, maskOptional=None, out=None, **kwargs):
        x_f = x.float()
        w_f = weight.float()
        S = x_f.shape[0]
        W = w_f.shape[0]
        y = torch.zeros_like(x_f)
        for k in range(W):
            if k == 0:
                y = y + x_f * w_f[W - 1 - k]
            else:
                y[k:] = y[k:] + x_f[: S - k] * w_f[W - 1 - k]
        m = maskOptional if maskOptional is not None else kwargs.get("mask")
        if m is not None:
            y = y * m.to(torch.bool).T.unsqueeze(-1).to(y.dtype)
        target = out.dtype if out is not None else x.dtype
        y = y.to(target)
        if out is not None:
            out.copy_(y)
            return [out]
        return [y]


class E2eMaskedCausalConv1dTestSpec:
    """E2E 通路 — torch_npu.npu_masked_causal_conv1d(input, weight, mask=None)。"""

    @staticmethod
    def golden(input, weight, mask=None, **kwargs):
        return AclnnMaskedCausalConv1dTestSpec.golden(
            input, weight, maskOptional=mask, **kwargs
        )
