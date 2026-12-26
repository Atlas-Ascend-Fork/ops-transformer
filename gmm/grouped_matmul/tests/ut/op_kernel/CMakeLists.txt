# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# Host-only tests of the production adapters; stubs are private to this target.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.16)
    project(grouped_matmul_mx_adapter_ut LANGUAGES CXX)
    enable_testing()
    find_package(GTest REQUIRED)
endif()
if(UT_TEST_ALL OR OP_KERNEL_UT OR CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    find_package(Threads REQUIRED)
    # The test supplies these dependencies before including the real adapter headers.
    # Keep empty include placeholders in the build tree instead of source stub files.
    foreach(header IN ITEMS
        blaze/gemm/block/block_mmad_qgmm_mx.h
        blaze/gemm/kernel/kernel_qgmm_mx.h
        kernel_tiling/kernel_tiling.h
        weight_quant_tool.h)
        get_filename_component(header_dir "${CMAKE_CURRENT_BINARY_DIR}/stubs/${header}" DIRECTORY)
        file(MAKE_DIRECTORY "${header_dir}")
        file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/stubs/${header}" "// Dependencies supplied by test_mx_adapter.cpp\n")
    endforeach()
    add_executable(grouped_matmul_mx_adapter_ut test_mx_adapter.cpp)
    target_compile_features(grouped_matmul_mx_adapter_ut PRIVATE cxx_std_17)
    target_compile_definitions(grouped_matmul_mx_adapter_ut PRIVATE __NPU_ARCH__=9201)
    target_include_directories(grouped_matmul_mx_adapter_ut PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/stubs")
    target_link_libraries(grouped_matmul_mx_adapter_ut PRIVATE GTest::gtest_main GTest::gtest Threads::Threads)
    add_test(NAME grouped_matmul_mx_adapter_ut COMMAND grouped_matmul_mx_adapter_ut)
    add_executable(grouped_matmul_mx_adapter_3510_ut test_mx_adapter.cpp)
    target_compile_features(grouped_matmul_mx_adapter_3510_ut PRIVATE cxx_std_17)
    target_compile_definitions(grouped_matmul_mx_adapter_3510_ut PRIVATE __NPU_ARCH__=3510)
    target_include_directories(grouped_matmul_mx_adapter_3510_ut PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/stubs")
    target_link_libraries(grouped_matmul_mx_adapter_3510_ut PRIVATE GTest::gtest_main GTest::gtest Threads::Threads)
    add_test(NAME grouped_matmul_mx_adapter_3510_ut COMMAND grouped_matmul_mx_adapter_3510_ut)
endif()

if (UT_TEST_ALL OR OP_KERNEL_UT)
    # 算子自己的tiling文件路径
    set(grouped_matmul_tiling_files
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/op_tiling/grouped_matmul_tiling.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/op_tiling/arch35/grouped_no_quant_matmul_tiling.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/op_tiling/arch35/grouped_quant_matmul_tiling.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/op_tiling/arch35/grouped_weight_quant_batch_matmul_tiling.cpp
        )
    # 使用AddOpTestCase
    # param1：算子名称，以kernel方式命名
    # param2：soc版本，多个以分号分隔，例如："Ascend950PR_9599;AscendB1"
    # param3：自定义编译选项，一般填写测试的一种典型数据类型组合，不需要则传入空字符串，例如："-DDTYPE_X=float"，多个使用空格分隔，例如："-DDTYPE_X=float -DDTYPE_Y=float"
    # param4：该算子依赖的所有tiling源码文件
    AddOpTestCase(grouped_matmul "ascend910B1" "-DDTYPE_X=half -DDTYPE_WEIGHT=half -DDTYPE_BIAS=half -DDTYPE_SCALE=uint64_t -DDTYPE_Y=half -DORIG_DTYPE_X=DT_FLOAT16 -DORIG_DTYPE_WEIGHT=DT_FLOAT16 -DORIG_DTYPE_Y=DT_FLOAT16" "${grouped_matmul_tiling_files}")
endif()
