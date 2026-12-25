# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# experimental 算子目录不在 AddOpTestCase 与 gen_tiling_head_file 搜索路径内，
# 按 fused_gdn_gating 先例手工挂载 tikicpulib Ascend910B1 仿真目标；
# 仅对 arch22（non-arch35）启用，避免在 A5 构建下错误编译 arch22 核。
if(UT_TEST_ALL OR OP_KERNEL_UT)
    if(ARCH_DIRECTORY MATCHES "arch22" AND NOT ARCH_DIRECTORY MATCHES "arch35")
        set(opName "exp_quant_sparse_lightning_indexer")
        file(GLOB OPKERNEL_CASES_SRC ${CMAKE_CURRENT_SOURCE_DIR}/test_exp_quant_sparse_lightning_indexer*.cpp)

        foreach(oriSocVersion "Ascend910B1")
            string(REPLACE "ascend" "Ascend" socVersion "${oriSocVersion}")

            add_library(${opName}_${socVersion}_cases_obj OBJECT
                ${OPKERNEL_CASES_SRC}
            )
            target_compile_options(
                ${opName}_${socVersion}_cases_obj PRIVATE
                -g -DUT_SOC_VERSION="${socVersion}"
                -include ${CMAKE_CURRENT_SOURCE_DIR}/exp_qsli_tiling_stub.h
            )
            target_include_directories(
                ${opName}_${socVersion}_cases_obj PRIVATE
                ${ASCEND_DIR}/include/base/context_builder
                ${PROJECT_SOURCE_DIR}/tests/ut/framework_normal/op_kernel
                ${PROJECT_SOURCE_DIR}/tests/ut/framework_normal/common
                ${PROJECT_SOURCE_DIR}/common/include/op_kernel
                ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_kernel
                ${ASCEND_DIR}/${SYSTEM_PREFIX}/asc/impl/basic_api
                ${ASCEND_DIR}/${SYSTEM_PREFIX}/asc
                ${ASCEND_DIR}/${SYSTEM_PREFIX}/asc/include
                ${ASCEND_DIR}/${SYSTEM_PREFIX}/asc/include/basic_api
                ${ASCEND_DIR}/${SYSTEM_PREFIX}/asc/include/adv_api
                ${ASCEND_DIR}/${SYSTEM_PREFIX}/include/ascendc/highlevel_api
            )
            target_link_libraries(
                ${opName}_${socVersion}_cases_obj PRIVATE
                $<BUILD_INTERFACE:intf_llt_pub_asan_cxx17>
                tikicpulib::${socVersion}
                gtest
            )

            if(NOT TARGET ${OP_KERNEL_MODULE_NAME}_${socVersion}_cases_obj)
                add_library(
                    ${OP_KERNEL_MODULE_NAME}_${socVersion}_cases_obj OBJECT
                    $<TARGET_OBJECTS:${opName}_${socVersion}_cases_obj>
                )
            else()
                target_sources(
                    ${OP_KERNEL_MODULE_NAME}_${socVersion}_cases_obj PRIVATE
                    $<TARGET_OBJECTS:${opName}_${socVersion}_cases_obj>
                )
            endif()
            add_dependencies(
                ${OP_KERNEL_MODULE_NAME}_${socVersion}_cases_obj ${opName}_${socVersion}_cases_obj
            )
            target_link_libraries(
                ${OP_KERNEL_MODULE_NAME}_${socVersion}_cases_obj PRIVATE
                $<BUILD_INTERFACE:intf_llt_pub_asan_cxx17>
                $<TARGET_OBJECTS:${opName}_${socVersion}_cases_obj>
            )

            list(FIND fastOpTestSocVersions "${socVersion}" index)
            if(index EQUAL -1)
                set(fastOpTestSocVersions
                    ${fastOpTestSocVersions} ${socVersion}
                    CACHE STRING "fastOp Test SocVersions" FORCE
                )
            endif()
        endforeach()
    endif()
endif()
