/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file grouped_matmul_add_tiling_key.h
 * \brief
 */

#ifndef __OP_KERNEL_GROUPED_MATMUL_ADD_TILING_KEY_H__
#define __OP_KERNEL_GROUPED_MATMUL_ADD_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

// KERNEL_TYPE 模板参数：split-K 下的两种输出累加路径。
#define GMM_ADD_SPLIT_K_ATOMIC 0 // L0C->GM fixpipe 原子加（原路径，AIC only）
#define GMM_ADD_UB_ADD 1         // L0C->UB Fixpipe + AIV UB 累加

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
#define GMM_ADD_UB_ADD_TPL_MIX_TYPE ASCENDC_TPL_MIX_AIC_1_1
#else
#define GMM_ADD_UB_ADD_TPL_MIX_TYPE ASCENDC_TPL_MIX_AIC_1_2
#endif

ASCENDC_TPL_ARGS_DECL(GroupedMatmulAdd, ASCENDC_TPL_UINT_DECL(KERNEL_TYPE, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST,
                                                              GMM_ADD_SPLIT_K_ATOMIC, GMM_ADD_UB_ADD));

// 组合1：GM 原子加 —— AIC only，保持原路径行为；
// 组合2：UB 累加 —— MIX 类型按架构编译期选择（a5=1v2, a6=1:1），
//        AIC 写 UB delta，AIV 累加写回 GM。
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY),
                                     ASCENDC_TPL_UINT_SEL(KERNEL_TYPE, ASCENDC_TPL_UI_LIST, GMM_ADD_SPLIT_K_ATOMIC)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(GMM_ADD_UB_ADD_TPL_MIX_TYPE),
                                     ASCENDC_TPL_UINT_SEL(KERNEL_TYPE, ASCENDC_TPL_UI_LIST, GMM_ADD_UB_ADD)));

#undef GMM_ADD_UB_ADD_TPL_MIX_TYPE

#endif // __OP_KERNEL_GROUPED_MATMUL_ADD_TILING_KEY_H__
