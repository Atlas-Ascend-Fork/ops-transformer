# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set(CONDITION_UNIT ${ASCEND_COMPUTE_UNIT})
if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnInner PRIVATE
        moe_finalize_routing_v2_def.cpp
    )
    if("${CONDITION_UNIT}" STREQUAL "ascend950" OR "${CONDITION_UNIT}" STREQUAL "ascend350")
        add_ops_compile_options(
            OP_NAME MoeFinalizeRoutingV2
            OPTIONS --cce-auto-sync=on
                    -mllvm
                    -cce-aicore-dcci-before-kernel-end=false
        )
    elseif(CONDITION_UNIT STREQUAL "ascend960dt")
        add_ops_compile_options(
            OP_NAME MoeFinalizeRoutingV2
            COMPUTE_UNIT Ascend960DT_968B7
            OPTIONS --cce-auto-sync=on
                    -mllvm
                    -cce-aicore-dcci-before-kernel-end=false
        )
    elseif(CONDITION_UNIT STREQUAL "ascend960pr")
        add_ops_compile_options(
            OP_NAME MoeFinalizeRoutingV2
            COMPUTE_UNIT Ascend960PR_969A1
            OPTIONS --cce-auto-sync=on
                    -mllvm
                    -cce-aicore-dcci-before-kernel-end=false
        )
    else()
        add_ops_compile_options(
            OP_NAME MoeFinalizeRoutingV2
            OPTIONS --cce-auto-sync=off
        )
    endif()
endif()

if(NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE moe_finalize_routing_v2 ACLNNTYPE aclnn_exclude)

    # InferDataType is placed under op_graph/ as required. The standard build macro does not scan
    # op_graph/*_graph_infer*.cpp, so the file is added to the infer obj explicitly (the shared
    # ophost_xxx_infer_obj) to make sure its registration is compiled into liboptiling and cust_proto.
    if(TARGET ${OPHOST_NAME}_infer_obj)
        target_sources(${OPHOST_NAME}_infer_obj PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/../op_graph/moe_finalize_routing_v2_graph_infer.cpp)
    endif()
endif()
