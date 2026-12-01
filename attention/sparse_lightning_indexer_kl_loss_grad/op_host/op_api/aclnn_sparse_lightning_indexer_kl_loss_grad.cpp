/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_sparse_lightning_indexer_kl_loss_grad.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"

namespace {

extern "C" aclnnStatus aclnnInnerSparseLightningIndexerKLLossGradGetWorkspaceSize(
    const aclTensor* q, const aclTensor* k, const aclTensor* w, const aclTensor* sparseIndices,
    const aclTensor* attnSoftmaxL1Norm, const aclTensor* cuSeqLensQOptional, const aclTensor* cuSeqLensKOptional,
    const aclTensor* seqUsedQOptional, const aclTensor* seqUsedKOptional, const aclTensor* cmpResidualKOptional,
    const aclTensor* metadataOptional, char* layoutQ, char* layoutK, int64_t maskMode, int64_t cmpRatio,
    const aclTensor* dq, const aclTensor* dk, const aclTensor* dw, const aclTensor* softmaxOut, uint64_t* workspaceSize,
    aclOpExecutor** executor);

extern "C" aclnnStatus aclnnInnerSparseLightningIndexerKLLossGrad(void* workspace, uint64_t workspaceSize,
                                                                  aclOpExecutor* executor, const aclrtStream stream);

aclnnStatus CheckOutputContiguous(const aclTensor* tensor, const char* name)
{
    // The kernel writes outputs to GM with contiguous layout and ignores the view strides, so a non-contiguous
    // output would silently keep stale data (see issue #7490). Reject it early.
    if (tensor != nullptr && !op::IsContiguous(tensor)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s must be contiguous: non-contiguous outputs are not supported.", name);
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

} // namespace

aclnnStatus aclnnSparseLightningIndexerKLLossGradGetWorkspaceSize(
    const aclTensor* q, const aclTensor* k, const aclTensor* w, const aclTensor* sparseIndices,
    const aclTensor* attnSoftmaxL1Norm, const aclTensor* cuSeqLensQOptional, const aclTensor* cuSeqLensKOptional,
    const aclTensor* seqUsedQOptional, const aclTensor* seqUsedKOptional, const aclTensor* cmpResidualKOptional,
    const aclTensor* metadataOptional, char* layoutQ, char* layoutK, int64_t maskMode, int64_t cmpRatio,
    const aclTensor* dq, const aclTensor* dk, const aclTensor* dw, const aclTensor* softmaxOut, uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    aclnnStatus ret = CheckOutputContiguous(dq, "dq");
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }
    ret = CheckOutputContiguous(dk, "dk");
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }
    ret = CheckOutputContiguous(dw, "dw");
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }
    ret = CheckOutputContiguous(softmaxOut, "softmaxOut");
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }

    return aclnnInnerSparseLightningIndexerKLLossGradGetWorkspaceSize(
        q, k, w, sparseIndices, attnSoftmaxL1Norm, cuSeqLensQOptional, cuSeqLensKOptional, seqUsedQOptional,
        seqUsedKOptional, cmpResidualKOptional, metadataOptional, layoutQ, layoutK, maskMode, cmpRatio, dq, dk, dw,
        softmaxOut, workspaceSize, executor);
}

aclnnStatus aclnnSparseLightningIndexerKLLossGrad(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                                  const aclrtStream stream)
{
    return aclnnInnerSparseLightningIndexerKLLossGrad(workspace, workspaceSize, executor, stream);
}
