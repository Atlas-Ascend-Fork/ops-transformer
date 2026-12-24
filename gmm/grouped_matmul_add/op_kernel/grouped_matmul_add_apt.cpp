/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file grouped_matmul_add_apt.cpp
 * \brief
 */

#include "arch35/grouped_matmul_add_kernel_arch35.h"
#include "arch35/grouped_matmul_add_tiling_key.h"
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

using namespace AscendC;

template <int8_t KERNEL_TYPE>
__global__ __aicore__ void grouped_matmul_add(GM_ADDR x, GM_ADDR weight, GM_ADDR groupList, GM_ADDR y, GM_ADDR yRef,
                                              GM_ADDR workspace, GM_ADDR tiling)
{
    AscendC::InitSocState();
    AscendCUtils::SetOverflow(1);
    REGISTER_TILING_DEFAULT(GroupedMatmulAdd::GmmAddTilingDataParams);
    if constexpr (KERNEL_TYPE == GMM_ADD_UB_ADD) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
#else
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#endif
    } else {
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    }
    constexpr bool useUbAdd = KERNEL_TYPE == GMM_ADD_UB_ADD;
    GroupedMatmulAdd::GroupedMatMulAddKernelImpl<asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn, useUbAdd>(
        x, weight, groupList, y, tiling);
}
