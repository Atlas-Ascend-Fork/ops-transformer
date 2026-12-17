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
        matmul_all_reduce_def.cpp
    )
    add_modules_sources_with_soc(
        OP_API_INDEPENDENT ON
        OP_API_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../op_api
        OP_MC2_ENABLE ON
        OPTYPE matmul_all_reduce matmul_all_reduce ACLNNTYPE aclnn aclnn_inner)
    set(SUB_MC2_COMPILE TRUE PARENT_SCOPE)
    set(MC2_OPT ON PARENT_SCOPE)
    set(matmul_all_reduce_depends mc2/3rd mc2/common PARENT_SCOPE)
    set(matmul_all_reduce_apt_depends mc2/3rd mc2/common PARENT_SCOPE)

    # --cce-auto-sync=off：指定CCE编译器是否自动执行线程间或模块间的同步操作
    # -mllvm -cce-aicore-dcci-before-kernel-end=false：禁用在kernel函数结束前插入DCCI指令
    # -DENABLE_CV_COMM_VIA_SSBUF=true: 启用CV模块通过共享系统缓冲区进行数据通信。
    # 参照 moe_ep_combine：foreach 逐 SoC 判定，COMPUTE_UNIT 按目标注册，
    # 避免 --soc=ascend960pr,ascend950 多 SoC 打包时 ASCEND_COMPUTE_UNIT 为分号列表导致 STREQUAL 不命中、
    # 编译选项静默丢失。
    foreach(CONDITION_UNIT IN LISTS ASCEND_COMPUTE_UNIT)
        if("${CONDITION_UNIT}" STREQUAL "ascend950")
            add_ops_compile_options(
                OP_NAME MatmulAllReduce
                COMPUTE_UNIT Ascend950PR_9599
                OPTIONS --cce-auto-sync=off
                        -mllvm -cce-aicore-dcci-before-kernel-end=false
                        -DENABLE_CV_COMM_VIA_SSBUF=true
            )
        elseif("${CONDITION_UNIT}" STREQUAL "ascend960dt")
            # A6(ascend960)复用950(arch35)编译选项
            add_ops_compile_options(
                OP_NAME MatmulAllReduce
                COMPUTE_UNIT Ascend960DT_968B7
                OPTIONS --cce-auto-sync=off
                        -mllvm -cce-aicore-dcci-before-kernel-end=false
                        -DENABLE_CV_COMM_VIA_SSBUF=true
            )
        elseif("${CONDITION_UNIT}" STREQUAL "ascend960pr")
            # A6(ascend960pr)复用950(arch35)编译选项
            add_ops_compile_options(
                OP_NAME MatmulAllReduce
                COMPUTE_UNIT Ascend960PR_969A1
                OPTIONS --cce-auto-sync=off
                        -mllvm -cce-aicore-dcci-before-kernel-end=false
                        -DENABLE_CV_COMM_VIA_SSBUF=true
            )
        elseif("${CONDITION_UNIT}" STREQUAL "ascend910b")
            add_ops_compile_options(
                OP_NAME MatmulAllReduce
                OPTIONS --cce-auto-sync=off
            )
        elseif("${CONDITION_UNIT}" STREQUAL "ascend310p")
            add_ops_compile_options(
                OP_NAME MatmulAllReduce
                OPTIONS --cce-auto-sync=off
                        -mllvm -cce-aicore-jump-expand=true
            )
        endif()
    endforeach()
else() # 回黄host
    add_mc2_modules_sources(OPTYPE matmul_all_reduce matmul_all_reduce ACLNNTYPE aclnn aclnn_inner)
    set(SUB_MC2_COMPILE TRUE PARENT_SCOPE)
endif()
