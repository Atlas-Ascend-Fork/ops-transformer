/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_inplace_partial_rotary_mul_grad.h"
#include "aclnnInner_inplace_partial_rotary_mul_grad.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

// dyRef 是原地写回的输入输出：非连续时若走 Contiguous 拿到的是副本，kernel 写进副本后
// 调用方的 strided view 不会被更新且无任何报错。本算子只支持连续 ND 布局，这里直接拒掉非连续 dyRef。
static inline bool CheckDyRefContiguous(const aclTensor* dyRef)
{
    OP_CHECK_NULL(dyRef, return false);
    if (!IsContiguous(dyRef)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "dyRef must be contiguous, non-contiguous tensor is not supported because the kernel writes in "
                "place to dyRef.");
        return false;
    }
    return true;
}

aclnnStatus aclnnInplacePartialRotaryMulGradGetWorkspaceSize(aclTensor* dyRef, const aclTensor* cos,
                                                             const aclTensor* sin, int64_t rotaryMode,
                                                             const aclIntArray* partialSliceOptional,
                                                             uint64_t* workspaceSize, aclOpExecutor** executor)
{
    CHECK_RET(CheckDyRefContiguous(dyRef), ACLNN_ERR_PARAM_INVALID);

    aclnnStatus ret = aclnnInnerInplacePartialRotaryMulGradGetWorkspaceSize(
        dyRef, cos, sin, rotaryMode, partialSliceOptional, workspaceSize, executor);
    return ret;
}

aclnnStatus aclnnInplacePartialRotaryMulGrad(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                             aclrtStream stream)
{
    aclnnStatus ret = aclnnInnerInplacePartialRotaryMulGrad(workspace, workspaceSize, executor, stream);
    return ret;
}

#ifdef __cplusplus
}
#endif
