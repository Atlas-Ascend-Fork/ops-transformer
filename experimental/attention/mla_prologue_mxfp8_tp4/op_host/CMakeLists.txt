# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

add_op_to_compiled_list()

set(MLA_M8TP4_MODE "1")
if(DEFINED ENV{DSV4_MLA_M8TP4_MODE})
    set(MLA_M8TP4_MODE "$ENV{DSV4_MLA_M8TP4_MODE}")
endif()
if(NOT MLA_M8TP4_MODE MATCHES "^[012]$")
    message(FATAL_ERROR "DSV4_MLA_M8TP4_MODE must be 0, 1 or 2")
endif()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE
        mla_prologue_mxfp8_tp4_def.cpp
    )
endif()

# No hand-written op_api is needed: ops-transformer generates the
# aclnn declaration and implementation from the OpDef.  The infer-shape and
# tiling sources are collected by this common helper.
if(NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE mla_prologue_mxfp8_tp4 ACLNNTYPE aclnn)
endif()

add_ops_compile_options(
    OP_NAME MlaPrologueMxfp8Tp4
    OPTIONS
        --cce-auto-sync=off
        -Wno-deprecated-declarations
        -Werror
        --op_relocatable_kernel_binary=true
        "-DDSV4_MLA_M8TP4_MODE=${MLA_M8TP4_MODE}"
)
