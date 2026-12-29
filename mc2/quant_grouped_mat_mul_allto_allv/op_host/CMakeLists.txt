# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

if (BUILD_OPEN_PROJECT)  # custom
    target_sources(op_host_aclnnInner PRIVATE
        quant_grouped_mat_mul_allto_allv_def.cpp
    )
    add_modules_sources_with_soc(
        OP_API_INDEPENDENT ON
        OP_API_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../op_api
        OP_MC2_ENABLE ON
        OPTYPE quant_grouped_mat_mul_allto_allv quant_grouped_mat_mul_allto_allv ACLNNTYPE aclnn aclnn_inner)
    set(SUB_MC2_COMPILE TRUE PARENT_SCOPE)
    set(MC2_OPT ON PARENT_SCOPE)
    set(quant_grouped_mat_mul_allto_allv_depends mc2/common mc2/3rd mc2/allto_allv_quant_grouped_mat_mul PARENT_SCOPE)
    file(MAKE_DIRECTORY ${CMAKE_SOURCE_DIR}/third_party/ops-tensor/include/tensor_api/impl/c_api
                         ${CMAKE_SOURCE_DIR}/third_party/ops-tensor/include/tensor_api/include/c_api)

    # --cce-auto-sync=off：指定CCE编译器是否自动执行线程间或模块间的同步操作
    # -mllvm -cce-aicore-dcci-before-kernel-end=false：禁用在kernel函数结束前插入DCCI指令
    # -DAICORE_EXCEPTION_RESTART：启用AI Core在发生异常时的自动重启机制
    # apace hcomm 通路（MX 量化实例默认编译）kernel 头（blaze/tensor_api）经 op_kernel 根与 ops-tensor include 引入
    set(CONDITION_UNIT ${ASCEND_COMPUTE_UNIT})
    if("${CONDITION_UNIT}" STREQUAL "ascend950")
        add_ops_compile_options(
            OP_NAME QuantGroupedMatMulAlltoAllv
            COMPUTE_UNIT Ascend950PR_9599
            OPTIONS --cce-auto-sync=off
                    -mllvm -cce-aicore-dcci-before-kernel-end=false
                    -I${CMAKE_SOURCE_DIR}/mc2/common/op_kernel
                    -I${CMAKE_SOURCE_DIR}/mc2/common/matmul
                    -I${CMAKE_SOURCE_DIR}/mc2/common/matmul/apace/tests/st/.third_party/ops-tensor/include
        )
    elseif(("${CONDITION_UNIT}" STREQUAL "ascend960dt"))
        # A6(ascend960)复用950(arch35)编译选项
        add_ops_compile_options(
            OP_NAME QuantGroupedMatMulAlltoAllv
            OPTIONS --cce-auto-sync=off
                    -mllvm -cce-aicore-dcci-before-kernel-end=false
        )
    elseif(("${CONDITION_UNIT}" STREQUAL "ascend960pr"))
        # A6(ascend960pr)复用950(arch35)编译选项
        add_ops_compile_options(
            OP_NAME QuantGroupedMatMulAlltoAllv
            OPTIONS --cce-auto-sync=off
                    -mllvm -cce-aicore-dcci-before-kernel-end=false
        )
    elseif("${CONDITION_UNIT}" STREQUAL "ascend910_93")
        add_ops_compile_options(
            OP_NAME QuantGroupedMatMulAlltoAllv
            OPTIONS --cce-auto-sync=off
                    -DAICORE_EXCEPTION_RESTART
        )
    endif()
else() # 回黄host
    add_mc2_modules_sources(OPTYPE quant_grouped_mat_mul_allto_allv quant_grouped_mat_mul_allto_allv ACLNNTYPE aclnn aclnn_inner)
    set(SUB_MC2_COMPILE TRUE PARENT_SCOPE)
endif()
