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
 * \file aclnn_sparse_flash_mla_softmax_l1_norm_metadata.cpp
 * \brief
 */

#include "aclnn_sparse_flash_mla_softmax_l1_norm_metadata.h"
#include "l0_sparse_flash_mla_softmax_l1_norm_metadata.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "../sparse_flash_mla_softmax_l1_norm_metadata_check.h"

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnSparseFlashMlaSoftmaxL1NormMetadataGetWorkspaceSize(
    const aclTensor* cuSeqLensQOptional, const aclTensor* cuSeqLensKOptional, const aclTensor* seqUsedQOptional,
    const aclTensor* seqUsedKOptional, const aclTensor* cmpResidualKOptional, const aclTensor* topkLengthOptional,
    int64_t batchSize, int64_t maxSeqLenQ, int64_t maxSeqLenK, int64_t numHeadsQ, int64_t numHeadsK, int64_t headDim,
    int64_t topk, int64_t cmpRatio, int64_t maskMode, char* layoutQ, char* layoutK, const aclTensor* metadata,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    const op::PlatformInfo& npuInfo = op::GetCurrentPlatformInfo();
    const auto arch = npuInfo.GetCurNpuArch();
    const bool useExplicitBatchSize =
        arch == NpuArch::DAV_3510 || arch == NpuArch::DAV_9201 || arch == NpuArch::DAV_9202;
    if (workspaceSize == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(SMLA_ACLNN_OP_NAME, "workspaceSize");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (executor == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(SMLA_ACLNN_OP_NAME, "executor");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    L2_DFX_PHASE_1(aclnnSparseFlashMlaSoftmaxL1NormMetadata,
                   DFX_IN(cuSeqLensQOptional, cuSeqLensKOptional, seqUsedQOptional, seqUsedKOptional,
                          cmpResidualKOptional, topkLengthOptional, batchSize, maxSeqLenQ, maxSeqLenK, numHeadsQ,
                          numHeadsK, headDim, topk, cmpRatio, maskMode, layoutQ, layoutK),
                   DFX_OUT(metadata));

    auto uniqueExecutor = CREATE_EXECUTOR();

    int64_t aicCoreNum = static_cast<int64_t>(npuInfo.GetCubeCoreNum());
    std::string socVersionStr = npuInfo.GetSocLongVersion();
    const char* socVersion = socVersionStr.c_str();

    auto ret = ParamsCheckSmlaL1Norm(cuSeqLensQOptional, cuSeqLensKOptional, seqUsedQOptional, seqUsedKOptional,
                                     cmpResidualKOptional, topkLengthOptional, batchSize, maxSeqLenQ, maxSeqLenK,
                                     numHeadsQ, numHeadsK, headDim, topk, maskMode, cmpRatio, layoutQ, layoutK,
                                     metadata, aicCoreNum, useExplicitBatchSize);
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }

    auto makeContiguous = [&](const aclTensor* input, const char* name, const aclTensor*& output) {
        if (input == nullptr) {
            return true;
        }
        output = l0op::Contiguous(input, uniqueExecutor.get());
        if (output == nullptr) {
            OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "Failed to make %s contiguous for %s.", name,
                                   SMLA_ACLNN_OP_NAME);
            return false;
        }
        return true;
    };
    const aclTensor* cuSeqLensQContiguous = nullptr;
    const aclTensor* cuSeqLensKContiguous = nullptr;
    const aclTensor* seqUsedQContiguous = nullptr;
    const aclTensor* seqUsedKContiguous = nullptr;
    const aclTensor* cmpResidualKContiguous = nullptr;
    const aclTensor* topkLengthContiguous = nullptr;
    if (!makeContiguous(cuSeqLensQOptional, "cu_seqlens_q", cuSeqLensQContiguous) ||
        !makeContiguous(cuSeqLensKOptional, "cu_seqlens_k", cuSeqLensKContiguous) ||
        !makeContiguous(seqUsedQOptional, "seq_used_q", seqUsedQContiguous) ||
        !makeContiguous(seqUsedKOptional, "seq_used_k", seqUsedKContiguous) ||
        !makeContiguous(cmpResidualKOptional, "cmp_residual_k", cmpResidualKContiguous) ||
        !makeContiguous(topkLengthOptional, "topk_length", topkLengthContiguous)) {
        return ACLNN_ERR_INNER_NULLPTR;
    }

    auto output = l0op::SparseFlashMlaSoftmaxL1NormMetadata(
        cuSeqLensQContiguous, cuSeqLensKContiguous, seqUsedQContiguous, seqUsedKContiguous, cmpResidualKContiguous,
        topkLengthContiguous, batchSize, maxSeqLenQ, maxSeqLenK, numHeadsQ, numHeadsK, headDim, topk, cmpRatio,
        maskMode, layoutQ, layoutK, socVersion, aicCoreNum, metadata, uniqueExecutor.get());
    if (output == nullptr) {
        return ACLNN_ERR_INNER_NULLPTR;
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

__attribute__((visibility("default"))) aclnnStatus aclnnSparseFlashMlaSoftmaxL1NormMetadata(void* workspace,
                                                                                            uint64_t workspaceSize,
                                                                                            aclOpExecutor* executor,
                                                                                            aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnSparseFlashMlaSoftmaxL1NormMetadata);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
