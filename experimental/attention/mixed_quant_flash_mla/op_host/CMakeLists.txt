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

set(MIXED_QUANT_FLASH_MLA_SKIP_HEADER TRUE CACHE INTERNAL "Skip packaging header for mixed_quant_flash_mla")
set(MIXED_QUANT_FLASH_MLA_INNER_SKIP_HEADER TRUE CACHE INTERNAL "Skip packaging inner header for mixed_quant_flash_mla")

set(mixed_quant_flash_mla_depends attention/common CACHE INTERNAL "Dependencies for mixed MLA")

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnInner PRIVATE
        mixed_quant_flash_mla_def.cpp
    )
endif()

set(CONDITION_UNIT ${ASCEND_COMPUTE_UNIT})
if("${CONDITION_UNIT}" STREQUAL "ascend950")
    add_ops_compile_options(
        OP_NAME MixedQuantFlashMla
        COMPUTE_UNIT Ascend950PR_9599
        OPTIONS -DENABLE_CV_COMM_VIA_SSBUF=true
    )
endif()

if (BUILD_OPS_RTY_KERNEL)
    add_ops_compile_options(
            OP_NAME MixedQuantFlashMla
            OPTIONS --cce-auto-sync=off
                    "-I${CMAKE_SOURCE_DIR}/attention/quant_flash_mla/op_kernel/arch35"
                    -Wno-deprecated-declarations
                    -Werror
    )
else()
    add_ops_compile_options(
            OP_NAME MixedQuantFlashMla
            OPTIONS --cce-auto-sync=off
                    "-I${CMAKE_SOURCE_DIR}/attention/quant_flash_mla/op_kernel/arch35"
                    -Wno-deprecated-declarations
                    -Werror
    )
    add_tiling_modules()
    target_sources(${OPHOST_NAME}_tiling_obj PRIVATE
        checkers/qfmla_checker.cpp
        checkers/qfmla_common_checker.cpp
        checkers/qfmla_quant_checker.cpp
        qfmla_tiling_info_parser.cpp
    )
    add_modules_sources_with_soc(
        OP_API_INDEPENDENT ON
        OP_API_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../op_api
        OPTYPE mixed_quant_flash_mla
        ACLNNTYPE aclnn_inner
    )
endif()

if (DEFINED ACLNN_INC_INSTALL_DIR)
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/../op_api/aclnn_mixed_quant_flash_mla.h"
            DESTINATION "${ACLNN_INC_INSTALL_DIR}")
endif()
