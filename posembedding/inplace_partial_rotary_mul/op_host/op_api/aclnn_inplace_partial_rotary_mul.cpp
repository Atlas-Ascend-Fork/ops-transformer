/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_inplace_partial_rotary_mul.h"
#include "aclnnInner_inplace_partial_rotary_mul.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

// xRef 是原地写回的输入输出：非连续时若走 Contiguous 拿到的是副本，kernel 写进副本后
// 调用方的 strided view 不会被更新且无任何报错。本算子只支持连续 ND 布局，这里直接拒掉非连续 xRef。
static inline bool CheckXRefContiguous(const aclTensor* xRef)
{
    OP_CHECK_NULL(xRef, return false);
    if (!IsContiguous(xRef)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "xRef must be contiguous, non-contiguous tensor is not supported because the kernel writes in "
                "place to xRef.");
        return false;
    }
    return true;
}

aclnnStatus aclnnInplacePartialRotaryMulGetWorkspaceSize(const aclTensor* xRef, const aclTensor* cos,
                                                         const aclTensor* sin, int64_t rotary_mode,
                                                         const aclIntArray* partialSlice, uint64_t* workspaceSize,
                                                         aclOpExecutor** executor)
{
    CHECK_RET(CheckXRefContiguous(xRef), ACLNN_ERR_PARAM_INVALID);

    aclnnStatus ret = aclnnInnerInplacePartialRotaryMulGetWorkspaceSize(
        const_cast<aclTensor*>(xRef), cos, sin, rotary_mode, partialSlice, workspaceSize, executor);
    return ret;
}

aclnnStatus aclnnInplacePartialRotaryMul(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                         aclrtStream stream)
{
    aclnnStatus ret = aclnnInnerInplacePartialRotaryMul(workspace, workspaceSize, executor, stream);
    return ret;
}

#ifdef __cplusplus
}
#endif
