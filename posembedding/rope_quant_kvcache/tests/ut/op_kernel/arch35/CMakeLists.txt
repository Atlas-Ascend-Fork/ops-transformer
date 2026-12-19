# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

AddOpTestCase(rope_quant_kvcache "Ascend950PR_9599" "-DDTYPE_X=float" "${rope_quant_kvcache_tiling_files}")
if (TARGET rope_quant_kvcache_Ascend950PR_9599_cases_obj)
    target_sources(rope_quant_kvcache_Ascend950PR_9599_cases_obj PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../test_rope_quant_kvcache.cpp)
endif()
