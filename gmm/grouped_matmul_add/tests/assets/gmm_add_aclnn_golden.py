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
"""GMMA ACLNN inputs expose a mutable in-place yRef (output = input index 3).

V1: aclnnGroupedMatmulAdd(x, weight, groupList, yRef, transposeX,
                          transposeWeight, groupType)
V2: aclnnGroupedMatmulAddV2(x, weight, groupList, yRef, transposeX,
                            transposeWeight, groupType, groupListType)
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


class AclnnSpec:
    @staticmethod
    def customize_inputs(
        x,
        weight,
        groupList,
        yRef,
        transposeX,
        transposeWeight,
        groupType,
        ttk_group_list=None,
        **kwargs,
    ):
        _write_groups(groupList, ttk_group_list, 0, x.shape[0])

    @staticmethod
    def golden(
        x,
        weight,
        groupList,
        yRef,
        transposeX,
        transposeWeight,
        groupType,
        **kwargs,
    ):
        return _grouped_add(
            _as_array(x), _as_array(weight), groupList, _as_array(yRef), 0
        )


class AclnnV2Spec:
    @staticmethod
    def customize_inputs(
        x,
        weight,
        groupList,
        yRef,
        transposeX,
        transposeWeight,
        groupType,
        groupListType,
        ttk_group_list=None,
        **kwargs,
    ):
        _write_groups(groupList, ttk_group_list, groupListType, x.shape[0])

    @staticmethod
    def golden(
        x,
        weight,
        groupList,
        yRef,
        transposeX,
        transposeWeight,
        groupType,
        groupListType,
        **kwargs,
    ):
        return _grouped_add(
            _as_array(x),
            _as_array(weight),
            groupList,
            _as_array(yRef),
            groupListType,
        )


__spec__ = {
    "aclnnGroupedMatmulAdd": "AclnnSpec",
    "aclnnGroupedMatmulAddV2": "AclnnV2Spec",
}
