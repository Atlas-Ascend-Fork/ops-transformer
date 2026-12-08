# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# moonep_prefetch_weight DSL operator. The de-facto op name (folder name, entry module
# name and AOT export task name) is moonep_prefetch_weight; enable_cannbotdsl_kernel
# expects ${source_dir}/<op_name>.py to exist.
add_op_to_compiled_list()
if(NOT BUILD_OPEN_PROJECT OR PREPARE_BUILD OR UT_TEST_ALL OR OP_HOST_UT
    OR OP_API_UT OR OP_KERNEL_UT OR OP_GRAPH_UT OR NOT "ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
    return()
endif()

# The operator module imports shared infrastructure (moonep_context /
# moonep_comm / moonep_layout) from mc2/moonep/op_dsl by flat module name, but
# enable_cannbotdsl_kernel only puts this operator dir on the build PYTHONPATH.
# Add op_dsl so the shared infra resolves during DSL compilation.
set(_MOONEP_OP_DSL "${CMAKE_CURRENT_LIST_DIR}/../moonep/op_dsl")
if(IS_DIRECTORY "${_MOONEP_OP_DSL}")
    set(ENV{PYTHONPATH} "${_MOONEP_OP_DSL}:$ENV{PYTHONPATH}")
endif()

execute_process(COMMAND "${HI_PYTHON}" -c "from opkit import build"
    RESULT_VARIABLE _opkit_result OUTPUT_QUIET ERROR_QUIET)
if(_opkit_result EQUAL 0)
    enable_cannbotdsl_kernel(moonep_prefetch_weight "${CMAKE_CURRENT_LIST_DIR}")
    return()
endif()

if(NOT ENABLE_OPS_KERNEL)
    return()
endif()
execute_process(COMMAND "${HI_PYTHON}" -c "from cannbotdsl.aot import build"
    RESULT_VARIABLE _native_result OUTPUT_QUIET ERROR_QUIET)
if(NOT _native_result EQUAL 0)
    message(WARNING "CANNBOT-DSL Native build unavailable for moonep_prefetch_weight in ${HI_PYTHON}")
    return()
endif()

# Native publisher fallback: run the entry module's __main__ (which calls
# cannbotdsl.aot.build) to produce the provider package.
set(_entry "${CMAKE_CURRENT_LIST_DIR}/moonep_prefetch_weight.py")
set(_build_scripts "${OPS_ADV_DIR}/cmake/scripts")
file(GLOB _sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/*.py")
# Shared DSL infra (op_dsl: context / comm / layout / npu_blob) is imported by
# this operator's entry/urma modules; include it as native-build dependencies so
# an edit to a shared layout/communication source triggers a rebuild instead of
# silently reusing a stale provider packed into the new package.
file(GLOB _shared_op_dsl_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/../moonep/op_dsl/*.py")
set(_native_dir "${CMAKE_BINARY_DIR}/cannbot_dsl/moonep_prefetch_weight/native")
set(_manifest "${_native_dir}/manifest.json")
add_custom_command(OUTPUT "${_manifest}"
    COMMAND "${CMAKE_COMMAND}" -E env "ASCEND_HOME_PATH=${ASCEND_CANN_PACKAGE_PATH}"
        TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONDONTWRITEBYTECODE=1
        "PYTHONPATH=${_build_scripts}:$ENV{PYTHONPATH}"
        "${HI_PYTHON}" "${_entry}" "${_native_dir}"
    DEPENDS "${_entry}" ${_sources} ${_shared_op_dsl_sources} "${_build_scripts}/build_cannbotdsl.py"
    VERBATIM)
add_custom_target(moonep_prefetch_weight_cannbotdsl DEPENDS "${_manifest}")
set_property(GLOBAL APPEND PROPERTY CANNBOTDSL_KERNEL_TARGETS moonep_prefetch_weight_cannbotdsl)
set_property(GLOBAL APPEND PROPERTY CANNBOTDSL_KERNEL_STAMPS "${_manifest}")

if(ENABLE_BUILT_IN)
    set(_native_install "opp/built-in/op_impl/cannbotdsl")
else()
    set(_native_install "packages/vendors/${VENDOR_NAME}_transformer/op_impl/cannbotdsl")
endif()
install(DIRECTORY "${_native_dir}/" DESTINATION "${_native_install}/moonep_prefetch_weight")
