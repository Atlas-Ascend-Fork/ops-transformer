# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# -----------------------------------------------------------------------------------------------------------

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnInner PRIVATE
        all_reduce_mhc_norm_def.cpp
    )

    add_modules_sources(
        OP_API_INDEPENDENT ON
        OP_API_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../op_api
        OP_MC2_ENABLE ON
        OPTYPE all_reduce_mhc_norm all_reduce_mhc_norm
        ACLNNTYPE aclnn aclnn_inner)

    set(SUB_MC2_COMPILE TRUE PARENT_SCOPE)
    set(MC2_OPT ON PARENT_SCOPE)
    set(all_reduce_mhc_norm_depends mc2/common PARENT_SCOPE)
    set(all_reduce_mhc_norm_apt_depends mc2/common PARENT_SCOPE)

    target_include_directories(op_host_aclnnInner PRIVATE
        ${CMAKE_SOURCE_DIR}/mc2/common/op_kernel
        ${CMAKE_SOURCE_DIR}/mc2/common/matmul
        ${CMAKE_SOURCE_DIR}/mc2
    )

    set(CONDITION_UNIT ${ASCEND_COMPUTE_UNIT})
    if("${CONDITION_UNIT}" STREQUAL "ascend950")
        add_ops_compile_options(
            OP_NAME AllReduceMhcNorm
            COMPUTE_UNIT Ascend950PR_9599
            OPTIONS --cce-auto-sync=off
                    -Wno-deprecated-declarations
                    -Werror
                    --op_relocatable_kernel_binary=true
                    -I${CMAKE_SOURCE_DIR}/mc2/common/op_kernel
                    -I${CMAKE_SOURCE_DIR}/mc2/common/matmul
                    -I${CMAKE_SOURCE_DIR}/mc2)
    endif()
endif()
