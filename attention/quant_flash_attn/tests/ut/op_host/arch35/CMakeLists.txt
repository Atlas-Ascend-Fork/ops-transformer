# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================


if(UT_TEST_ALL OR OP_HOST_UT)
    add_modules_ut_sources(UT_NAME ${OP_TILING_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR})
    # op_host 对象以 -fvisibility=hidden 编入 libophost_transformer_ut.so，UT 无法链接内部 checker；
    # 此处把 checker 及其依赖编入用例对象库，用于直接校验 checker 的错误码上报。
    target_sources(${OP_TILING_MODULE_NAME}_cases_obj PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../../op_host/checkers/quant_checker.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../../op_host/checkers/qfa_dropout_checker.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../../op_host/checkers/base_checker.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../../op_host/checkers/common_checker.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../../op_host/checkers/mask_checker.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../../op_host/checkers/paged_attention_checker.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../../op_host/qfa_tiling_info.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../../op_host/qfa_tiling_shape.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../../../common/op_host/fia_tiling_shape.cpp)
endif()
