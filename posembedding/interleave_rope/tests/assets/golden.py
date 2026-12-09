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
"""Golden reference for interleave_rope (torch).

InterleaveRope 的语义等价于 RotaryPositionEmbedding 的 mode=3
（interleave-half，950 ACLNN 委托通路即以 mode=3 承接）：

    q  = reshape(x, [..., D//2, 2]).transpose(-1, -2).reshape(x.shape)
       = cat(x[..., ::2], x[..., 1::2])
    y  = q * cos + rotate_half(q) * sin
    rotate_half(q) = cat(-q[..., D//2:], q[..., :D//2])

golden 镜像 NPU kernel 的算术：fp32 中间计算（kernel 对 fp16/bf16 I/O 内部
同样按 fp32 乘加），结果回 cast 输出 dtype，使真实溢出仍以 IEEE 语义饱和为
±inf/nan，与设备输出格式转换一致。

不要用 --golden-mode Promote 运行：Promote 抬档后不回档输出 dtype，设备饱和
场景会假 FAIL。使用默认 --golden-mode Enable + --compare close。bf16 结果以
ml_dtypes.bfloat16 ndarray 返回（torch bf16 tensor 无法 .numpy()）。
"""

__spec__ = {
    "interleave_rope": "InterleaveRopeTestSpec",
    "aclnnInterleaveRope": "AclnnInterleaveRopeTestSpec",
}

import numpy as np
import torch

_TORCH_DTYPE_BY_NAME = {
    "float16": torch.float16,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


def _bf16_np():
    import ml_dtypes

    return np.dtype(ml_dtypes.bfloat16)


def _as_tensor(arr):
    """numpy 入参转 torch；bf16 经 fp32 视图过渡（torch.from_numpy 不认 ml_dtypes）。"""
    if arr is None:
        return None
    if isinstance(arr, torch.Tensor):
        return arr
    if arr.dtype == _bf16_np():
        return torch.from_numpy(arr.view(np.float32))
    return torch.from_numpy(arr).float()


def _interleave_half_forward(x, cos, sin, compute_dtype=torch.float32, out_dtype=None):
    """InterleaveRope 主公式（等价 RPE mode=3）；返回 [y]。"""
    if compute_dtype is not None:
        x, cos, sin = (
            t.to(compute_dtype) if t is not None else None for t in (x, cos, sin)
        )
    x1, x2 = x[..., ::2], x[..., 1::2]
    q = torch.cat((x1, x2), dim=-1)
    rotate_half = torch.cat((-x2, x1), dim=-1)
    y = q * cos + rotate_half * sin
    if out_dtype is not None:
        y = y.to(out_dtype)
    return [y]


def _golden_result(y, out_dtype, to_numpy=False):
    """转换 golden 输出为 ttk 比对消费的形式（bf16 走 ml_dtypes ndarray）。"""
    if isinstance(out_dtype, str):
        out_dtype = _TORCH_DTYPE_BY_NAME.get(out_dtype, y.dtype)
    if out_dtype == torch.bfloat16:
        return y.float().detach().cpu().numpy().astype(_bf16_np())
    y = y.detach().cpu()
    return y.numpy() if to_numpy else y


class _InterleaveRopeXpuRefBase:
    """XPU（GPU）端 third_party 参考实现的公共部分。

    xpu-server 以 spec 模式解析 third_party 时直接实例化本类并调用
    ``__call__``。InterleaveRope 在 GPU 上无对应 API，参考实现复用 golden
    主公式（内部算子与 device 无关）；fp32 中间精度 + 回 cast 输出 dtype，
    与 golden 保持同一算域，保证三方 cross_check 比值语义一致。
    """

    def __init__(self, x, **kwargs):
        self.out_dtype = x.dtype

    def _compute(self, x, cos, sin):
        y = _interleave_half_forward(
            x, cos, sin, compute_dtype=torch.float32, out_dtype=None
        )[0]
        if self.out_dtype == torch.bfloat16:
            y = y.to(torch.bfloat16)
        elif self.out_dtype == torch.float16:
            y = y.half()
        return [y]


class InterleaveRopeKernelXpuRef(_InterleaveRopeXpuRefBase):
    """kernel 通路 third_party：签名对齐 interleave_rope_def.cpp（x, cos, sin）。"""

    def __call__(self, x, cos, sin, **kwargs):
        return self._compute(x, cos, sin)


class AclnnInterleaveRopeXpuRef(_InterleaveRopeXpuRefBase):
    """aclnn 通路 third_party：签名对齐 aclnnInterleaveRopeGetWorkspaceSize。"""

    def __call__(self, x, cos, sin, out=None, **kwargs):
        return self._compute(x, cos, sin)


class InterleaveRopeTestSpec:
    """InterleaveRope 测试规范（kernel 流程，numpy 入参）

    Parameters follow interleave_rope_def.cpp: x, cos, sin。
    """

    def golden(x, cos, sin, **kwargs):
        tensors = [_as_tensor(t) for t in (x, cos, sin)]
        out_dtype = kwargs.get("output_dtypes")
        if isinstance(out_dtype, (list, tuple)) and out_dtype:
            out_dtype = out_dtype[0]
        out_torch = _TORCH_DTYPE_BY_NAME.get(
            str(out_dtype)
        ) or _TORCH_DTYPE_BY_NAME.get(str(getattr(x, "dtype", "")), tensors[0].dtype)
        y = _interleave_half_forward(
            *tensors, compute_dtype=torch.float32, out_dtype=out_torch
        )[0]
        return [_golden_result(y, out_torch, to_numpy=True)]

    third_party = {"torch": InterleaveRopeKernelXpuRef}
    tolerance = {
        "float32": {"standard": "stat_rel_err"},
        "float16": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
    }


class AclnnInterleaveRopeTestSpec:
    """InterleaveRope 测试规范（aclnn 流程，torch 入参）

    Parameters follow aclnnInterleaveRopeGetWorkspaceSize
    (without workspaceSize & executor); all are passed positionally.
    """

    def golden(x, cos, sin, out=None, **kwargs):
        y = _interleave_half_forward(
            x, cos, sin, compute_dtype=torch.float32, out_dtype=x.dtype
        )[0]
        return [_golden_result(y, x.dtype)]

    third_party = {"torch": AclnnInterleaveRopeXpuRef}
    tolerance = {
        "float32": {"standard": "stat_rel_err"},
        "float16": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
    }
