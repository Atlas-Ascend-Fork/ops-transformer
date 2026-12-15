# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

if(BUILD_OPEN_PROJECT AND "ascend960dt" IN_LIST ASCEND_COMPUTE_UNIT
    AND (NOT DEFINED ENV{QSMLA_BUILD_DSL} OR "$ENV{QSMLA_BUILD_DSL}" STREQUAL "1"))
    # Scope the target to this subdirectory. Other DSL operators default to Ascend 950.
    set(CANNBOTDSL_COMPUTE_UNIT ascend960dt)
    set(CANNBOTDSL_TARGET dav-9201)
    enable_cannbotdsl_kernel(quant_sparse_flash_mla "${CMAKE_CURRENT_LIST_DIR}" REQUIRE_TOOLCHAIN)
    if(TARGET quant_sparse_flash_mla_cannbotdsl)
        set_property(GLOBAL APPEND PROPERTY CANNBOTDSL_ARCH_COMPUTE_UNITS ascend960dt)
    endif()
endif()
