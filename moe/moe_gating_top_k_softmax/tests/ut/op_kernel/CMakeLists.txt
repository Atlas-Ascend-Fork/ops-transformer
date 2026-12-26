# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
if (UT_TEST_ALL OR OP_KERNEL_UT)
    # 需要将Tiling依赖的文件添加到CMakeLists.txt中
    # set(elewise_common_tiling_files
    #         ${CANN_ROOT}/ops/built-in/op_tiling/runtime/elewise_tiling.cc
    #         )
    # 算子自己的tiling文件路径
    set(moe_gating_top_k_softmax_tiling_files
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/moe_gating_top_k_softmax_tiling.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/moe_gating_top_k_softmax_tiling_perf.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/moe_gating_top_k_softmax_tiling_base.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/moe_gating_top_k_softmax_tiling_k_full_load.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/moe_gating_top_k_softmax_tiling_e_k_full_load.cpp
    )
    # AddOpTestCase generates a tiling header and SO in this directory; isolate them per SoC.
    function(add_moe_gating_top_k_softmax_kernel_ut soc_version compile_options)
        string(REPLACE "ascend" "Ascend" target_soc "${soc_version}")
        if(NOT TARGET tikicpulib::${target_soc})
            get_target_property(sdk_target tikicpulib::${soc_version} ALIASED_TARGET)
            if(NOT sdk_target)
                set(sdk_target tikicpulib::${soc_version})
            endif()
            add_library(tikicpulib::${target_soc} ALIAS ${sdk_target})
        endif()
        set(CMAKE_CURRENT_BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/${soc_version}")
        file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
        # 使用AddOpTestCase
        # param1：算子名称，以kernel方式命名
        # param2：soc版本，多个以分号分隔，例如："Ascend950PR_9599;AscendB1"
        # param3：自定义编译选项，一般填写测试的一种典型数据类型组合，不需要则传入空字符串，例如："-DDTYPE_X=float"，多个使用空格分隔，例如："-DDTYPE_X=float -DDTYPE_Y=float"
        # param4：该算子依赖的所有tiling源码文件
        AddOpTestCase(moe_gating_top_k_softmax "${soc_version}" "${compile_options}"
                      "${moe_gating_top_k_softmax_tiling_files}")
        set(moe_gating_top_k_softmax_tiling_tmp
            "moe_gating_top_k_softmax_${target_soc}_tiling_tmp")
        if(TARGET ${moe_gating_top_k_softmax_tiling_tmp})
            set_target_properties(${moe_gating_top_k_softmax_tiling_tmp} PROPERTIES
                LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
            # tiling_tmp.so is dlopen'd by gen_tiling_head_file; the tiling uses Ops::Base::ToString (opbase_util_objs).
            target_sources(${moe_gating_top_k_softmax_tiling_tmp} PRIVATE
                $<$<TARGET_EXISTS:opbase_util_objs>:$<TARGET_OBJECTS:opbase_util_objs>>)
        endif()
    endfunction()

    add_moe_gating_top_k_softmax_kernel_ut("ascend910B1" "-DDTYPE_X=float")
    add_moe_gating_top_k_softmax_kernel_ut("Ascend310P1" "")
endif()
