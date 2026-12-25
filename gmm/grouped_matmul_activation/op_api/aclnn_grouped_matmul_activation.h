/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_ACLNN_GROUPED_MATMUL_ACTIVATION_H
#define OP_API_ACLNN_GROUPED_MATMUL_ACTIVATION_H

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Prepares non-quantized ND grouped matmul with split SwiGLU.
 * @domain aclnn_ops_infer
 *
 * x is (M,K). weight is a one-element TensorList containing an (E,K,N) view.
 * x, weight and y must all be FP16 or all be BF16.
 * The usual weight strides are (K*N,N,1) for ND and (K*N,1,K) for a transposed view.
 * groupList is device INT64 (E), and groupListType selects cumulative ends (0) or counts (1).
 * y is ND (M,N/2). M, K and N must fit in int32_t; K and N are positive multiples of 128.
 * xScale must be nullptr. weightScale and bias must be nullptr or empty lists.
 * tuningConfig must be nullptr or empty. The signature retains dequantMode=2 and dequantDtype=0.
 * actType must be "swiglu" and swigluMode must be 2.
 */
ACLNN_API aclnnStatus aclnnGroupedMatmulActivationGetWorkspaceSize(
    const aclTensor* x, const aclTensor* xScale, const aclTensor* groupList, const aclTensorList* weight,
    const aclTensorList* weightScale, const aclTensorList* bias, int64_t dequantMode, int64_t dequantDtype,
    const char* actType, int64_t groupListType, const aclIntArray* tuningConfig, int64_t swigluMode, double clampLimit,
    double gluAlpha, double gluBias, aclTensor* y, uint64_t* workspaceSize, aclOpExecutor** executor);

ACLNN_API aclnnStatus aclnnGroupedMatmulActivation(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                                   aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_ACLNN_GROUPED_MATMUL_ACTIVATION_H
