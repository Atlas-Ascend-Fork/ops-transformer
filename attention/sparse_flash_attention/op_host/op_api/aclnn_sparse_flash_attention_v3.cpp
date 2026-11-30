/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
  */

#include "log/log.h"
#include <string>
#include <cstring>
#include "graph/types.h"
#include "aclnn_sparse_flash_attention_v3.h"
#include "aclnnInner_sparse_flash_attention.h"

#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/op_def.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/platform.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

namespace {

aclnnStatus ValidatePlatform(const aclTensor* sinksOptional)
{
    if (op::GetCurrentPlatformInfo().GetCurNpuArch() != NpuArch::DAV_2201) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("SparseFlashAttentionV3", "platform",
                                                 "aclnnSparseFlashAttentionV3 is only supported on Atlas A2/A3.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (sinksOptional != nullptr && op::GetCurrentPlatformInfo().GetCurNpuArch() != NpuArch::DAV_3510 &&
        op::GetCurrentPlatformInfo().GetCurNpuArch() != NpuArch::DAV_9201 &&
        op::GetCurrentPlatformInfo().GetCurNpuArch() != NpuArch::DAV_9202) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("SparseFlashAttentionV3", "sinksOptional",
                                                 "The sinks input is not supported on Atlas A2/A3.");
        return ACLNN_ERR_RUNTIME_ERROR;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus ValidateLengths(const char* layoutQueryOptional, const char* layoutKvOptional,
                            const aclTensor* cuSeqLengthsQueryOptional, const aclTensor* cuSeqLengthsKvOptional,
                            const aclTensor* actualSeqLengthsKvOptional, const aclTensor* blockTableOptional)
{
    const bool queryTnd = layoutQueryOptional != nullptr && std::strcmp(layoutQueryOptional, "TND") == 0;
    const bool kvTnd = layoutKvOptional != nullptr && std::strcmp(layoutKvOptional, "TND") == 0;
    const bool kvPaged = layoutKvOptional != nullptr && std::strcmp(layoutKvOptional, "PA_BSND") == 0;
    if ((queryTnd && cuSeqLengthsQueryOptional == nullptr) || (!queryTnd && cuSeqLengthsQueryOptional != nullptr) ||
        (kvTnd && cuSeqLengthsKvOptional == nullptr) || (!kvTnd && cuSeqLengthsKvOptional != nullptr) ||
        (kvPaged && (actualSeqLengthsKvOptional == nullptr || blockTableOptional == nullptr))) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("SparseFlashAttentionV3", "layout and sequence lengths",
                                                 "Invalid layout or sequence length parameter combination.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus ValidateSoftmaxOutputs(bool returnSoftmaxLse, const aclTensor* softmaxMax, const aclTensor* softmaxSum)
{
    if (returnSoftmaxLse) {
        if (softmaxMax == nullptr || softmaxSum == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                "SparseFlashAttention", "softmaxMax, softmaxSum",
                "when returnSoftmaxLse is true, softmaxMax and softmaxSum cannot be nullptr.");
            return ACLNN_ERR_PARAM_NULLPTR;
        }
    } else if (softmaxMax == nullptr || softmaxSum == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "SparseFlashAttentionV3", "softmaxMax, softmaxSum",
            "Both softmax output tensor objects must be provided, even when softmax statistics are disabled.");
        return ge::GRAPH_FAILED;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnSparseFlashAttentionV3GetWorkspaceSize(
    const aclTensor* query, const aclTensor* key, const aclTensor* value, const aclTensor* sparseIndices,
    const aclTensor* blockTableOptional, const aclTensor* actualSeqLengthsQueryOptional,
    const aclTensor* actualSeqLengthsKvOptional, const aclTensor* cuSeqLengthsQueryOptional,
    const aclTensor* cuSeqLengthsKvOptional, const aclTensor* queryRopeOptional, const aclTensor* keyRopeOptional,
    const aclTensor* sinksOptional, double scaleValue, int64_t sparseBlockSizeOptional, char* layoutQueryOptional,
    char* layoutKvOptional, int64_t sparseMode, int64_t preTokens, int64_t nextTokens, int64_t attentionMode,
    bool returnSoftmaxLse, const aclTensor* attentionOut, const aclTensor* softmaxMax, const aclTensor* softmaxSum,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    auto status = ValidatePlatform(sinksOptional);
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    status = ValidateLengths(layoutQueryOptional, layoutKvOptional, cuSeqLengthsQueryOptional, cuSeqLengthsKvOptional,
                             actualSeqLengthsKvOptional, blockTableOptional);
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    status = ValidateSoftmaxOutputs(returnSoftmaxLse, softmaxMax, softmaxSum);
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    const aclTensor* valueTensor = (value == nullptr) ? key : value;
    return aclnnInnerSparseFlashAttentionGetWorkspaceSize(
        query, key, valueTensor, sparseIndices, blockTableOptional, actualSeqLengthsQueryOptional,
        actualSeqLengthsKvOptional, queryRopeOptional, keyRopeOptional, sinksOptional, cuSeqLengthsQueryOptional,
        cuSeqLengthsKvOptional, scaleValue, sparseBlockSizeOptional, layoutQueryOptional, layoutKvOptional, sparseMode,
        preTokens, nextTokens, attentionMode, returnSoftmaxLse,
        static_cast<int64_t>(attentionOut != nullptr && attentionOut->GetDataType() == op::DataType::DT_FLOAT ?
                                 ge::DT_FLOAT :
                                 ge::DT_UNDEFINED),
        attentionOut, softmaxMax, softmaxSum, workspaceSize, executor);
}

aclnnStatus aclnnSparseFlashAttentionV3(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                        const aclrtStream stream)
{
    return aclnnInnerSparseFlashAttention(workspace, workspaceSize, executor, stream);
}

} // namespace

#ifdef __cplusplus
}
#endif
