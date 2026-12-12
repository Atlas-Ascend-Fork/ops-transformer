# ---------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ---------------------------------------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.16)
project(flash_attn_metadata_host LANGUAGES CXX)

set(ctx "${CANN_ROOT}/pkg_inc/aicpu_common/context")
set(libs "${CANN_ROOT}/lib64")
if(NOT EXISTS "${CANN_ROOT}/include/aicpu/cpu_nodedef_builder.h" OR NOT EXISTS "${libs}/libaicpu_context_host.a")
    message(FATAL_ERROR "CANN_ROOT must point to a CANN toolkit with Host AICPU development files")
endif()

add_library(_flash_attn_metadata_host MODULE
    binding.cpp
    ../../op_kernel_aicpu/flash_attn_metadata_aicpu.cpp)
set_target_properties(_flash_attn_metadata_host PROPERTIES PREFIX "" CXX_VISIBILITY_PRESET hidden)
target_compile_features(_flash_attn_metadata_host PRIVATE cxx_std_17)
target_compile_definitions(_flash_attn_metadata_host PRIVATE _GLIBCXX_USE_CXX11_ABI=0)
target_include_directories(_flash_attn_metadata_host PRIVATE
    "${PYTHON_INCLUDE}" "${TORCH_INCLUDE}" ../../op_kernel_aicpu
    "${CANN_ROOT}/include/aicpu" "${ctx}/utils"
    "${CANN_ROOT}/include" "${CANN_ROOT}/pkg_inc/base"
    "${CANN_ROOT}/include/toolchain")
target_link_options(_flash_attn_metadata_host PRIVATE -Wl,-Bsymbolic -Wl,--exclude-libs,ALL)
target_link_libraries(_flash_attn_metadata_host PRIVATE
    "${libs}/libaicpu_nodedef_host.a" "${libs}/libaicpu_context_host.a"
    "${libs}/libhost_ascend_protobuf.a" "${libs}/libc_sec.so" pthread dl)
