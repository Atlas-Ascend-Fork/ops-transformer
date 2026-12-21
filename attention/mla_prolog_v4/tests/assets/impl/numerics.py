# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Ordinary-precision reference arithmetic for the XPU and the HiF8 code check."""

import torch


def is_arch35(soc):
    family = str(soc).strip().lower().split("_", 1)[0]
    return family in (
        "ascend950",
        "ascend950pr",
        "ascend950dt",
        "dav-3510",
        "arch35",
        "3510",
        "a5",
    )


def qa_mean_square(value, *, arch35=False):
    # Reduce each 64-lane register, then add its FP32 sum in register order.
    sums = value.square().unflatten(-1, (-1, 64))
    if arch35:
        for _ in range(6):
            sums = sums[..., 0::2] + sums[..., 1::2]
    else:
        sums = sums.sum(-1, keepdim=True)
    total = sums[:, 0]
    for segment in sums.unbind(1)[1:]:
        total = total + segment
    return total * (1.0 / value.shape[-1])


def rms_norm(value, gamma, epsilon, *, arch35_qa=False, sqrt_fn=torch.sqrt):
    value = value.float()
    mean = (
        qa_mean_square(value, arch35=True)
        if arch35_qa
        else value.square().mean(-1, keepdim=True)
    )
    root = sqrt_fn(mean + epsilon)
    overflow = root.isinf().flatten()
    if overflow.any():
        # Independently recompute just the overflowing rows, using a power
        # of two to keep the sum in range even on peers without FP64.
        rows = value[overflow] * 2.0**-72
        root[overflow] = (
            rows.square().mean(-1, keepdim=True) + epsilon * 2.0**-144
        ).sqrt() * 2.0**72
    return value / root * gamma.float()
