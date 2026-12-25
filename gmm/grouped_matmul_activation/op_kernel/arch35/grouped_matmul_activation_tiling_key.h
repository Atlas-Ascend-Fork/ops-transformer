/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GROUPED_MATMUL_ACTIVATION_TILING_KEY_H_
#define GROUPED_MATMUL_ACTIVATION_TILING_KEY_H_
#include "ascendc/host_api/tiling/template_argument.h"

// Keys 0/1 select MXFP4 and keys 4/5 select non-quantized ND. Bit 0 encodes weight transpose.
#if defined(ORIG_DTYPE_X) && \
    ((defined(DT_BF16) && ORIG_DTYPE_X == DT_BF16) || (defined(DT_FLOAT16) && ORIG_DTYPE_X == DT_FLOAT16))
#define GMM_ACTIVATION_ND_INPUT 1
#else
#define GMM_ACTIVATION_ND_INPUT 0
#endif

// Keep the launch profile and Fixpipe policy consistent for the two ND input types.
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
#define GMMA_ND_SINGLE_AIV 1
#define GMMA_ND_MIX_TYPE ASCENDC_TPL_MIX_AIC_1_1
#else
#define GMMA_ND_SINGLE_AIV 0
#define GMMA_ND_MIX_TYPE ASCENDC_TPL_MIX_AIC_1_2
#endif

// UINT keys encode the list index. Reserve slots 2 and 3 so the ND entries match the host keys 4 and 5.
ASCENDC_TPL_ARGS_DECL(GroupedMatmulActivation,
                      ASCENDC_TPL_UINT_DECL(LAYOUT_KEY, ASCENDC_TPL_4_BW, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3, 4, 5));
ASCENDC_TPL_SEL(
#if !defined(__NPU_ARCH__) || !GMM_ACTIVATION_ND_INPUT
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
        ASCENDC_TPL_UINT_SEL(LAYOUT_KEY, ASCENDC_TPL_UI_LIST, 0, 1),
        ASCENDC_TPL_TILING_STRUCT_SEL(GroupedMatmulSwigluQuantV2TensorApi::GMMSwigluQuantV2TensorApiTilingData))
#endif
#if !defined(__NPU_ARCH__)
        ,
#endif
#if !defined(__NPU_ARCH__) || GMM_ACTIVATION_ND_INPUT
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(GMMA_ND_MIX_TYPE),
                         ASCENDC_TPL_UINT_SEL(LAYOUT_KEY, ASCENDC_TPL_UI_LIST, 4, 5),
                         ASCENDC_TPL_TILING_STRUCT_SEL(GroupedMatmulTilingData::GMMNoQuantSwigluTilingData))
#endif
);
#endif
