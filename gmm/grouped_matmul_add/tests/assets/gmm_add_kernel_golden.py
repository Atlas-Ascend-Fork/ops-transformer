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
"""GMMA kernel inputs use the raw K-major matrices plus the in-place y operand.

The kernel entry is ``grouped_matmul_add(x, weight, groupList, y, yRef, workspace,
tiling)``: the op declares the same-name input/output ``y``, so TTK binds the
output buffer to the input ``y`` HBM automatically (auto inplace).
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


class KernelSpec:
    @staticmethod
    def customize_inputs(
        x,
        weight,
        group_list,
        y,
        *,
        transpose_x=True,
        transpose_weight=False,
        group_type=2,
        group_list_type=0,
        ttk_group_list=None,
        **kwargs,
    ):
        _write_groups(group_list, ttk_group_list, group_list_type, x.shape[0])
        return x, weight, group_list, y

    @staticmethod
    def golden(
        x,
        weight,
        group_list,
        y,
        *,
        transpose_x=True,
        transpose_weight=False,
        group_type=2,
        group_list_type=0,
        **kwargs,
    ):
        return _grouped_add(
            _as_array(x), _as_array(weight), group_list, _as_array(y), group_list_type
        )


__spec__ = {"grouped_matmul_add": "KernelSpec"}
