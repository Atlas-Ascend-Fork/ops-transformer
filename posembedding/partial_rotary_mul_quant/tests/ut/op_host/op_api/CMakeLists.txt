# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

message(STATUS "=== Debug: target_sources add test_partial_rotary_mul_quant")
if(UT_TEST_ALL OR OP_API_UT)
    add_modules_ut_sources(UT_NAME ${OP_API_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR})
    # partial_rotary_mul_quant uses ACLNNTYPE aclnn, so aclnn_partial_rotary_mul_quant.h is
    # generated from the OpDef into ${ASCEND_AUTOGEN_DIR} by the opbuild target.
    target_include_directories(${OP_API_MODULE_NAME}_cases_obj PRIVATE ${ASCEND_AUTOGEN_DIR})
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.19)
        cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}"
            CALL add_dependencies ${OP_API_MODULE_NAME}_cases_obj opbuild_gen_default)
    elseif(TARGET opbuild_gen_default)
        add_dependencies(${OP_API_MODULE_NAME}_cases_obj opbuild_gen_default)
    endif()
endif()
