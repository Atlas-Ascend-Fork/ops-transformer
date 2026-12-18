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
"""GMMA Torch test mirrors the torch_npu in-place API argument order.

    torch_npu.npu_grouped_matmul_add_(self, x, weight, group_list, *,
        transpose_x=True, transpose_weight=False, group_type=2,
        group_list_type=0) -> Tensor

The binding passes ``x`` straight through to aclnn, so the torch-level ``x``
is the same K-major [K, M] matrix as at the aclnn level. ``self`` is the fp32
[G, M, N] in-place add operand: the op is fixed to inplace_add (no out-of-place
variant); the API mutates ``self`` in place and returns it. TTK picks up the
trailing-underscore convention and clones/restores the mutable slot between
profiling rounds; the e2e CSV also declares ``inplace_input_indexes=(0,)``.
"""

from pathlib import Path
from runpy import run_path

_ASSETS = Path(__file__).resolve().parent
_REF = run_path(str(_ASSETS / "gmm_add_reference.py"))
_as_array, _grouped_add, _write_groups = (
    _REF["as_array"],
    _REF["grouped_add"],
    _REF["write_groups"],
)


class InplaceSpec:
    """torch_npu.npu_grouped_matmul_add_ mutates and returns self."""

    @staticmethod
    def customize_inputs(
        y,
        x,
        weight,
        group_list,
        *,
        transpose_x=True,
        transpose_weight=False,
        group_type=2,
        group_list_type=0,
        ttk_group_list=None,
        **kwargs,
    ):
        _write_groups(group_list, ttk_group_list, group_list_type, x.shape[0])

    @staticmethod
    def golden(
        y,
        x,
        weight,
        group_list,
        *,
        transpose_x=True,
        transpose_weight=False,
        group_type=2,
        group_list_type=0,
        ttk_group_list=None,
        **kwargs,
    ):
        return _grouped_add(
            _as_array(x), _as_array(weight), group_list, _as_array(y), group_list_type
        )


__spec__ = {"torch_npu.npu_grouped_matmul_add_": "InplaceSpec"}
