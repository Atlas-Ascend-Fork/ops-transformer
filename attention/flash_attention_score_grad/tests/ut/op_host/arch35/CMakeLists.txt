# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================


if(UT_TEST_ALL OR OP_HOST_UT)
    add_modules_ut_sources(UT_NAME ${OP_TILING_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR})
    if(TARGET ${OPHOST_NAME}_tiling_obj AND TARGET ${OP_TILING_MODULE_NAME}_cases_obj AND
       "arch35" IN_LIST ARCH_DIRECTORY AND
       (ASCEND_OP_NAME STREQUAL "ALL" OR "flash_attention_score_grad" IN_LIST ASCEND_OP_NAME))
        # Only this Host UT needs the internal member check and the EZ1008 registration from nnopbase.
        set_property(SOURCE
            ${CMAKE_CURRENT_SOURCE_DIR}/../../../../op_host/arch35/flash_attention_score_grad_tiling_normal_regbase.cpp
            TARGET_DIRECTORY ${OPHOST_NAME}_tiling_obj APPEND PROPERTY COMPILE_OPTIONS -fvisibility=default)
        target_link_libraries(${OP_TILING_MODULE_NAME}_cases_obj INTERFACE
            -Wl,--push-state,--no-as-needed nnopbase -Wl,--pop-state)
    endif()
endif()
