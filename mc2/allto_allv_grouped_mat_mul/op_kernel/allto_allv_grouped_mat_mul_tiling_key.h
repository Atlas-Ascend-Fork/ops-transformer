/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file allto_allv_grouped_mat_mul_tiling_key.h
 * \brief
 */
#ifndef __ALL_TO_ALLV_GROUPED_MAT_MUL_TILING_KEY_H__
#define __ALL_TO_ALLV_GROUPED_MAT_MUL_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

// 通信模式
#ifndef TILINGKEY_TPL_CCU
#define TILINGKEY_TPL_CCU 0
#endif
#ifndef TILINGKEY_TPL_AICPU
#define TILINGKEY_TPL_AICPU 1
#endif
#ifndef TILINGKEY_TPL_AIV
#define TILINGKEY_TPL_AIV 2
#endif

// A6(ascend960) AIC:AIV为1:1，其余架构为1:2。
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202))
#define A2AVGMM_LEGACY_KERNEL_TYPE ASCENDC_TPL_MIX_AIC_1_1
#else
#define A2AVGMM_LEGACY_KERNEL_TYPE ASCENDC_TPL_MIX_AIC_1_2
#endif

// APACE 非量化通路仅在 A5/A6 上编译，且只在 AIC 上完成通信和计算
// Host 侧不定义 __NPU_ARCH__，需保留 APACE 组合用于 TilingKey 合法性校验
#if !defined(__NPU_ARCH__) || ((__NPU_ARCH__ == 3510) || (__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202))
#define A2AVGMM_HAS_APACE_IMPL 1
#else
#define A2AVGMM_HAS_APACE_IMPL 0
#endif

ASCENDC_TPL_ARGS_DECL(AlltoAllvGroupedMatMul,
                      ASCENDC_TPL_BOOL_DECL( // gmm计算转置场景
                          TILINGKEY_GMM_WEIGHT_TRANSPOSE, 0, 1),
                      ASCENDC_TPL_BOOL_DECL( // mm计算转置场景
                          TILINGKEY_MM_WEIGHT_TRANSPOSE, 0, 1),
                      ASCENDC_TPL_UINT_DECL(TILINGKEY_COMM_MODE, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST,
                                            TILINGKEY_TPL_CCU, TILINGKEY_TPL_AICPU, TILINGKEY_TPL_AIV),
                      ASCENDC_TPL_BOOL_DECL(TILINGKEY_USING_APACE_IMPL, 0, 1),
                      ASCENDC_TPL_BOOL_DECL(TILINGKEY_SHORT_COUNTS, 0, 1), );

#if A2AVGMM_HAS_APACE_IMPL
// Bind the tiling layout to each communication mode in the template key table.
ASCENDC_TPL_SEL(
    // 原通路：CCU/AICPU 使用基础 tiling 结构
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(A2AVGMM_LEGACY_KERNEL_TYPE),
                         ASCENDC_TPL_BOOL_SEL(TILINGKEY_GMM_WEIGHT_TRANSPOSE, 0, 1),
                         ASCENDC_TPL_BOOL_SEL(TILINGKEY_MM_WEIGHT_TRANSPOSE, 0, 1),
                         ASCENDC_TPL_UINT_SEL(TILINGKEY_COMM_MODE, ASCENDC_TPL_UI_LIST, TILINGKEY_TPL_CCU,
                                              TILINGKEY_TPL_AICPU),
                         ASCENDC_TPL_BOOL_SEL(TILINGKEY_USING_APACE_IMPL, 0),
                         ASCENDC_TPL_BOOL_SEL(TILINGKEY_SHORT_COUNTS, 0),
                         ASCENDC_TPL_TILING_STRUCT_SEL(AlltoAllvGmmTilingData)),
#if !defined(__NPU_ARCH__)
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(A2AVGMM_LEGACY_KERNEL_TYPE),
                         ASCENDC_TPL_BOOL_SEL(TILINGKEY_GMM_WEIGHT_TRANSPOSE, 0, 1),
                         ASCENDC_TPL_BOOL_SEL(TILINGKEY_MM_WEIGHT_TRANSPOSE, 0, 1),
                         ASCENDC_TPL_UINT_SEL(TILINGKEY_COMM_MODE, ASCENDC_TPL_UI_LIST, TILINGKEY_TPL_AICPU),
                         ASCENDC_TPL_BOOL_SEL(TILINGKEY_USING_APACE_IMPL, 0),
                         ASCENDC_TPL_BOOL_SEL(TILINGKEY_SHORT_COUNTS, 1),
                         ASCENDC_TPL_TILING_STRUCT_SEL(AlltoAllvGmmShortTilingData)),
#endif
    // 原通路：AIV 使用完整 AIV tiling 结构
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(A2AVGMM_LEGACY_KERNEL_TYPE),
                         ASCENDC_TPL_BOOL_SEL(TILINGKEY_GMM_WEIGHT_TRANSPOSE, 0, 1),
                         ASCENDC_TPL_BOOL_SEL(TILINGKEY_MM_WEIGHT_TRANSPOSE, 0, 1),
                         ASCENDC_TPL_UINT_SEL(TILINGKEY_COMM_MODE, ASCENDC_TPL_UI_LIST, TILINGKEY_TPL_AIV),
                         ASCENDC_TPL_BOOL_SEL(TILINGKEY_USING_APACE_IMPL, 0),
                         ASCENDC_TPL_BOOL_SEL(TILINGKEY_SHORT_COUNTS, 0),
                         ASCENDC_TPL_TILING_STRUCT_SEL(AlltoAllvGmmAivTilingData)),
    // APACE 通路：AIC only，使用基础 tiling 结构
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY),
                         ASCENDC_TPL_BOOL_SEL(TILINGKEY_GMM_WEIGHT_TRANSPOSE, 0, 1),
                         ASCENDC_TPL_BOOL_SEL(TILINGKEY_MM_WEIGHT_TRANSPOSE, 0, 1),
                         ASCENDC_TPL_UINT_SEL(TILINGKEY_COMM_MODE, ASCENDC_TPL_UI_LIST, TILINGKEY_TPL_CCU,
                                              TILINGKEY_TPL_AICPU),
                         ASCENDC_TPL_BOOL_SEL(TILINGKEY_USING_APACE_IMPL, 1),
                         ASCENDC_TPL_BOOL_SEL(TILINGKEY_SHORT_COUNTS, 0),
                         ASCENDC_TPL_TILING_STRUCT_SEL(AlltoAllvGmmTilingData)),
); // AlltoAllvGroupedMatMul
#else
ASCENDC_TPL_SEL(
    // CCU/AICPU 使用基础 tiling 结构
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(A2AVGMM_LEGACY_KERNEL_TYPE),
                         ASCENDC_TPL_BOOL_SEL(TILINGKEY_GMM_WEIGHT_TRANSPOSE, 0, 1),
                         ASCENDC_TPL_BOOL_SEL(TILINGKEY_MM_WEIGHT_TRANSPOSE, 0, 1),
                         ASCENDC_TPL_UINT_SEL(TILINGKEY_COMM_MODE, ASCENDC_TPL_UI_LIST, TILINGKEY_TPL_CCU,
                                              TILINGKEY_TPL_AICPU),
                         ASCENDC_TPL_BOOL_SEL(TILINGKEY_USING_APACE_IMPL, 0),
                         ASCENDC_TPL_BOOL_SEL(TILINGKEY_SHORT_COUNTS, 0),
                         ASCENDC_TPL_TILING_STRUCT_SEL(AlltoAllvGmmTilingData)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(A2AVGMM_LEGACY_KERNEL_TYPE),
                         ASCENDC_TPL_BOOL_SEL(TILINGKEY_GMM_WEIGHT_TRANSPOSE, 0, 1),
                         ASCENDC_TPL_BOOL_SEL(TILINGKEY_MM_WEIGHT_TRANSPOSE, 0, 1),
                         ASCENDC_TPL_UINT_SEL(TILINGKEY_COMM_MODE, ASCENDC_TPL_UI_LIST, TILINGKEY_TPL_AICPU),
                         ASCENDC_TPL_BOOL_SEL(TILINGKEY_USING_APACE_IMPL, 0),
                         ASCENDC_TPL_BOOL_SEL(TILINGKEY_SHORT_COUNTS, 1),
                         ASCENDC_TPL_TILING_STRUCT_SEL(AlltoAllvGmmShortTilingData)),
    // AIV 使用完整 AIV tiling 结构
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(A2AVGMM_LEGACY_KERNEL_TYPE),
                         ASCENDC_TPL_BOOL_SEL(TILINGKEY_GMM_WEIGHT_TRANSPOSE, 0, 1),
                         ASCENDC_TPL_BOOL_SEL(TILINGKEY_MM_WEIGHT_TRANSPOSE, 0, 1),
                         ASCENDC_TPL_UINT_SEL(TILINGKEY_COMM_MODE, ASCENDC_TPL_UI_LIST, TILINGKEY_TPL_AIV),
                         ASCENDC_TPL_BOOL_SEL(TILINGKEY_USING_APACE_IMPL, 0),
                         ASCENDC_TPL_BOOL_SEL(TILINGKEY_SHORT_COUNTS, 0),
                         ASCENDC_TPL_TILING_STRUCT_SEL(AlltoAllvGmmAivTilingData)),
); // AlltoAllvGroupedMatMul
#endif

#undef A2AVGMM_LEGACY_KERNEL_TYPE
#undef A2AVGMM_HAS_APACE_IMPL

#endif // __ALL_TO_ALLV_GROUPED_MAT_MUL_TILING_KEY_H__
