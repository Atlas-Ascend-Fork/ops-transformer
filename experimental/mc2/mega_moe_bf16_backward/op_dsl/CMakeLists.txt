# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

add_op_to_compiled_list()
if(NOT BUILD_OPEN_PROJECT OR PREPARE_BUILD OR UT_TEST_ALL OR OP_HOST_UT
    OR OP_API_UT OR OP_KERNEL_UT OR OP_GRAPH_UT OR NOT "ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
    return()
endif()

execute_process(COMMAND "${HI_PYTHON}" -c "from opkit import build"
    RESULT_VARIABLE _opkit_result OUTPUT_QUIET ERROR_QUIET)
if(_opkit_result EQUAL 0)
    enable_cannbotdsl_kernel(mega_moe_bf16_backward "${CMAKE_CURRENT_LIST_DIR}")
    return()
endif()

if(NOT ENABLE_OPS_KERNEL)
    return()
endif()
execute_process(COMMAND "${HI_PYTHON}" -c "from cannbotdsl.aot import build"
    RESULT_VARIABLE _native_result OUTPUT_QUIET ERROR_QUIET)
if(NOT _native_result EQUAL 0)
    message(WARNING "CANNBOT-DSL Native build unavailable for mega_moe_bf16_backward in ${HI_PYTHON}")
    return()
endif()

# The Python Native publisher is included in the CANNBOT-DSL wheel.
set(_entry "${CMAKE_CURRENT_LIST_DIR}/mega_moe_bf16_backward.py")
set(_build_scripts "${OPS_ADV_DIR}/cmake/scripts")
file(GLOB _sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/mega_moe_backward/*.py")
set(_native_dir "${CMAKE_BINARY_DIR}/cannbot_dsl/mega_moe_bf16_backward/native")
set(_manifest "${_native_dir}/manifest.json")
add_custom_command(OUTPUT "${_manifest}"
    COMMAND "${CMAKE_COMMAND}" -E env "ASCEND_HOME_PATH=${ASCEND_CANN_PACKAGE_PATH}"
        TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONDONTWRITEBYTECODE=1
        "PYTHONPATH=${_build_scripts}:$ENV{PYTHONPATH}"
        "${HI_PYTHON}" "${_entry}" "${_native_dir}"
    DEPENDS "${_entry}" ${_sources} "${_build_scripts}/build_cannbotdsl.py"
    VERBATIM)
add_custom_target(mega_moe_bf16_backward_cannbotdsl DEPENDS "${_manifest}")
set_property(GLOBAL APPEND PROPERTY CANNBOTDSL_KERNEL_TARGETS mega_moe_bf16_backward_cannbotdsl)
set_property(GLOBAL APPEND PROPERTY CANNBOTDSL_KERNEL_STAMPS "${_manifest}")

if(ENABLE_BUILT_IN)
    set(_native_install "opp/built-in/op_impl/cannbotdsl")
else()
    set(_native_install "packages/vendors/${VENDOR_NAME}_transformer/op_impl/cannbotdsl")
endif()
install(DIRECTORY "${_native_dir}/" DESTINATION "${_native_install}/mega_moe_bf16_backward")
