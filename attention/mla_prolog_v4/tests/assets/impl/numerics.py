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


def rms_norm(value, gamma, epsilon):
    value = value.float()
    root = (value.square().mean(-1, keepdim=True) + epsilon).sqrt()
    overflow = root.isinf().flatten()
    if overflow.any():
        # Independently recompute just the overflowing rows, using a power
        # of two to keep the sum in range even on peers without FP64.
        rows = value[overflow] * 2.0**-72
        root[overflow] = (
            rows.square().mean(-1, keepdim=True) + epsilon * 2.0**-144
        ).sqrt() * 2.0**72
    return value / root * gamma.float()
