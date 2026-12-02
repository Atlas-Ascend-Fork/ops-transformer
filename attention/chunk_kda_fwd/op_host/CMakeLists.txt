# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
add_op_to_compiled_list()
if(UT_TEST_ALL OR OP_API_UT)
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/op_api/chunk_kda_fwd.cpp
        PROPERTIES COMPILE_OPTIONS
        "-include${PROJECT_SOURCE_DIR}/attention/chunk_kda_fwd/tests/ut/op_api/stub/chunk_kda_make_op_executor.h")
endif()
if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE
        chunk_kda_fwd_def.cpp
        chunk_kda_fwd_def_stage.cpp
    )
endif()

add_modules_sources(OPTYPE chunk_kda_fwd ACLNNTYPE aclnn_exclude)

foreach(op_name ChunkKdaFwd ChunkKdaFwdStage)
    add_ops_compile_options(
        OP_NAME ${op_name}
        OPTIONS --cce-auto-sync=off
                -Wno-deprecated-declarations
                -DCATLASS_EPILOGUE_BLOCK_EPILOGUE_DEQUANT_HPP
    )
    if("${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend950")
        add_ops_compile_options(
            OP_NAME ${op_name}
            COMPUTE_UNIT Ascend950PR_9599
            OPTIONS -DENABLE_CV_COMM_VIA_SSBUF=true
        )
    endif()
endforeach()
