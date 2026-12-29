# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

if (BUILD_OPEN_PROJECT)  # custom
    target_sources(op_host_aclnnInner PRIVATE
        mega_moe_def.cpp
    )
    add_modules_sources_with_soc(
        OP_API_INDEPENDENT ON
        OP_API_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../op_api
        OP_MC2_ENABLE ON
        OPTYPE mega_moe ACLNNTYPE aclnn_inner)

    # CI 先加载 tests，再创建 Tiling 目标。仅在 950 Host UT 中补编 arch92，并隔离同名注册。
    if((UT_TEST_ALL OR OP_HOST_UT) AND "arch35" IN_LIST ARCH_DIRECTORY AND
       (ASCEND_OP_NAME STREQUAL "ALL" OR "mega_moe" IN_LIST ASCEND_OP_NAME))
        set(ARCH92_TILING ${CMAKE_CURRENT_SOURCE_DIR}/op_tiling/arch92/mega_moe_tiling.cpp)
        if(NOT "arch92" IN_LIST ARCH_DIRECTORY)
            target_sources(${OPHOST_NAME}_tiling_obj PRIVATE ${ARCH92_TILING})
        endif()
        set_property(SOURCE ${ARCH92_TILING} TARGET_DIRECTORY ${OPHOST_NAME}_tiling_obj
            APPEND PROPERTY COMPILE_OPTIONS -include
            ${CMAKE_CURRENT_SOURCE_DIR}/../tests/ut/op_host/arch92/mega_moe_arch92_ut_register.h)
    endif()

    set(SUB_MC2_COMPILE TRUE PARENT_SCOPE)
    set(MC2_OPT ON PARENT_SCOPE)
    set(mega_moe_depends mc2/common mc2/3rd  PARENT_SCOPE)
    set(mega_moe_apt_depends mc2/common mc2/3rd PARENT_SCOPE)
    set(mega_moe_apt_arch92_depends mc2/common mc2/3rd PARENT_SCOPE)
    set(mega_moe_apt_arch92_dir ${CMAKE_CURRENT_SOURCE_DIR}/.. PARENT_SCOPE)

    set(CONDITION_UNIT ${ASCEND_COMPUTE_UNIT})
    if ("${CONDITION_UNIT}" STREQUAL "ascend950" OR
        "${CONDITION_UNIT}" STREQUAL "ascend960dt")
        add_ops_compile_options(
            OP_NAME MegaMoe
            OPTIONS --cce-auto-sync=off
        )
    else()
        add_ops_compile_options(
            OP_NAME MegaMoe
            OPTIONS --cce-auto-sync=on
            OPTIONS -I${CMAKE_SOURCE_DIR}/mc2/common/op_kernel
            OPTIONS -DCATLASS_ARCH=2201
        )
    endif()

else() # 回黄host
    add_mc2_modules_sources(OPTYPE mega_moe ACLNNTYPE aclnn_inner)
    set(SUB_MC2_COMPILE TRUE PARENT_SCOPE)
endif()

# arch35_92 为共用 kernel 源码目录，不能按硬件架构目录过滤。
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel/arch35_92
        DESTINATION ${IMPL_INSTALL_DIR}/ascendc/mega_moe/op_kernel)

if (BUILD_OPEN_PROJECT OR ENABLE_BUILT_IN)
    set(MEGA_MOE_LAYOUT_INC_INSTALL_DIR ${ACLNN_INC_INSTALL_DIR})
else()
    set(MEGA_MOE_LAYOUT_INC_INSTALL_DIR ${ACLNN_INC_INSTALL_DIR}/aclnnop)
endif()

# Share A2/A3 batch shape selection with the Torch capacity query.
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel/arch22/mega_moe_tiling_a2a3.h
        DESTINATION ${MEGA_MOE_LAYOUT_INC_INSTALL_DIR})
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel/arch22/moe_permute_prologue/moe_permute_prologue_tiling.h
        DESTINATION ${MEGA_MOE_LAYOUT_INC_INSTALL_DIR}/moe_permute_prologue)
