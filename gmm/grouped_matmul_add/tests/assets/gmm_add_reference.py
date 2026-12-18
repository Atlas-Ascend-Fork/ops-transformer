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
"""CPU reference shared by the three GMMA (grouped_matmul_add) test entry points.

Semantics (K-axis grouped matmul with in-place fp32 accumulate):

    x         : [K_total, M]   float16 / bfloat16   (transpose_x  == True)
    weight    : [K_total, N]   float16 / bfloat16   (transpose_weight == False)
    group_list: [G]            int64                (cumsum when group_list_type == 0,
                                                     per-group counts when == 1)
    y / yRef  : [G, M, N]      float32              (in-place add operand and output)

    result[g] = x[k0:k1, :].T @ weight[k0:k1, :] + y[g]
"""

import numpy as np


def as_array(value):
    """Best-effort conversion of a framework tensor / ndarray to a float32 numpy view."""
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        try:
            value = value.numpy()
        except (TypeError, RuntimeError):
            # bfloat16 / float8 carriers are not numpy-native; the fp32 upcast
            # is exact for both.
            value = value.float().numpy()
    return np.asarray(value).astype(np.float32)


def counts_of(group_list, group_list_type=0):
    """Decode group_list per its type: 0 = cumsum boundaries, 1 = per-group counts."""
    groups = np.asarray(group_list, dtype=np.int64).reshape(-1)
    return groups if group_list_type == 1 else np.diff(np.r_[0, groups])


def grouped_add(x, weight, group_list, y, group_list_type=0):
    """Compute the reference result; returns [output] as a [G, M, N] float32 ndarray."""
    x = np.asarray(x)
    weight = np.asarray(weight)
    output = y.copy()
    start = 0
    for expert, count in enumerate(counts_of(group_list, group_list_type)):
        stop = start + int(count)
        if count:
            output[expert] += x[start:stop].T @ weight[start:stop]
        start = stop
    return [output]


def balanced_counts(total, experts):
    """A near-uniform K-axis partition (non-decreasing group sizes, all non-negative)."""
    counts = np.full(experts, total // experts, dtype=np.int64)
    counts[: total % experts] += 1
    return counts


def write_groups(target, ttk_group_list, group_list_type, k_total):
    """Fill the group_list tensor in place with a valid K-axis partition.

    ``ttk_group_list`` (from the CSV ``attributes``) wins when present; it must
    already be encoded per the case's group_list_type. Otherwise a balanced
    partition of ``k_total`` is generated and encoded accordingly.
    """
    if ttk_group_list is not None:
        values = np.asarray(ttk_group_list, dtype=np.int64).reshape(-1)
    else:
        values = balanced_counts(int(k_total), int(np.asarray(target).size))
        if group_list_type == 0:
            values = np.cumsum(values)
    if hasattr(target, "new_tensor"):
        target[...] = target.new_tensor(values)
    else:
        target[...] = values
