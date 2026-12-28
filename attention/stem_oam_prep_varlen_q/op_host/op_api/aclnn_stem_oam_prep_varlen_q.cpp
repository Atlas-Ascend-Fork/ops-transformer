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
#include "aclnn_stem_oam_prep_varlen_q.h"
#include "stem_oam_prep_varlen_q.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

namespace {

static constexpr int64_t DIM_QK = 128;
static constexpr int64_t MAX_BATCH_SIZE = 1024;

static aclnnStatus CheckNullptr(const aclTensor* q, const aclIntArray* qSeqLens, const aclIntArray* cuSeqLensQ,
                                const aclTensor* qFlat, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    CHECK_RET(q != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(qSeqLens != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(cuSeqLensQ != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(qFlat != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(workspaceSize != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(executor != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckShape(const aclTensor* q, const aclIntArray* qSeqLens, const aclIntArray* cuSeqLensQ,
                              const aclTensor* qScale, const aclTensor* qFlat)
{
    auto qShape = q->GetViewShape();
    if (qShape.GetDimNum() != 3) {
        OP_LOGE_FOR_INVALID_SHAPEDIM("aclnnStemOamPrepVarlenQ", "q", std::to_string(qShape.GetDimNum()), "3D");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (qShape.GetDim(2) != DIM_QK) {
        OP_LOGE_FOR_INVALID_VALUE("aclnnStemOamPrepVarlenQ", "q last dim", std::to_string(qShape.GetDim(2)), "128");
        return ACLNN_ERR_PARAM_INVALID;
    }

    uint64_t batchSize = qSeqLens->Size();
    if (batchSize > MAX_BATCH_SIZE) {
        OP_LOGE_FOR_INVALID_LISTSIZE("aclnnStemOamPrepVarlenQ", "qSeqLens", std::to_string(batchSize),
                                     "no more than " + std::to_string(MAX_BATCH_SIZE));
        return ACLNN_ERR_PARAM_INVALID;
    }

    uint64_t cuSeqLensQSize = cuSeqLensQ->Size();
    if (cuSeqLensQSize != batchSize + 1) {
        OP_LOGE_FOR_INVALID_LISTSIZE("aclnnStemOamPrepVarlenQ", "cuSeqLensQ", std::to_string(cuSeqLensQSize),
                                     std::to_string(batchSize + 1));
        return ACLNN_ERR_PARAM_INVALID;
    }

    const int64_t* cuData = cuSeqLensQ->GetData();
    if (cuData[0] != 0) {
        OP_LOGE_FOR_INVALID_VALUE("aclnnStemOamPrepVarlenQ", "cuSeqLensQ[0]", std::to_string(cuData[0]), "0");
        return ACLNN_ERR_PARAM_INVALID;
    }
    for (uint64_t i = 1; i < cuSeqLensQSize; i++) {
        if (cuData[i] < cuData[i - 1]) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON("aclnnStemOamPrepVarlenQ", "cuSeqLensQ",
                                                   std::to_string(cuData[i]) + " and " + std::to_string(cuData[i - 1]),
                                                   "cuSeqLensQ must be monotonically increasing");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    // cuSeqLensQ is non-decreasing at this point, so the differences below cannot overflow.
    const int64_t* qSeqLensData = qSeqLens->GetData();
    for (uint64_t i = 0; i < batchSize; i++) {
        int64_t seqLen = qSeqLensData[i];
        int64_t seqDiff = cuData[i + 1] - cuData[i];
        if (seqLen < 0 || seqLen != seqDiff) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON("aclnnStemOamPrepVarlenQ", "qSeqLens",
                                                   std::to_string(seqLen) + " and " + std::to_string(seqDiff),
                                                   "qSeqLens[b] must be non-negative and equal to "
                                                   "cuSeqLensQ[b+1] - cuSeqLensQ[b]");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    if (cuData[batchSize] != qShape.GetDim(0)) {
        OP_LOGE_FOR_INVALID_VALUE("aclnnStemOamPrepVarlenQ", "cuSeqLensQ[batch]", std::to_string(cuData[batchSize]),
                                  std::to_string(qShape.GetDim(0)));
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (qScale != nullptr) {
        auto qScaleShape = qScale->GetViewShape();
        if (qScaleShape.GetDimNum() != 2) {
            OP_LOGE_FOR_INVALID_SHAPEDIM("aclnnStemOamPrepVarlenQ", "qScale", std::to_string(qScaleShape.GetDimNum()),
                                         "2D");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    auto qFlatShape = qFlat->GetViewShape();
    if (qFlatShape.GetDimNum() != 4) {
        OP_LOGE_FOR_INVALID_SHAPEDIM("aclnnStemOamPrepVarlenQ", "qFlat", std::to_string(qFlatShape.GetDimNum()), "4D");
        return ACLNN_ERR_PARAM_INVALID;
    }

    return ACLNN_SUCCESS;
}

static aclnnStatus CheckDtype(const aclTensor* q, const aclTensor* qScale, const aclTensor* qFlat)
{
    auto qDtype = q->GetDataType();
    if (qDtype != DataType::DT_FLOAT8_E4M3FN) {
        OP_LOGE_FOR_INVALID_DTYPE("aclnnStemOamPrepVarlenQ", "q", op::ToString(qDtype).GetString(), "FLOAT8_E4M3FN");
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (qScale == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "qScale must be provided when q is FLOAT8_E4M3FN.");
        return ACLNN_ERR_PARAM_INVALID;
    }

    auto qScaleDtype = qScale->GetDataType();
    if (qScaleDtype != DataType::DT_FLOAT) {
        OP_LOGE_FOR_INVALID_DTYPE("aclnnStemOamPrepVarlenQ", "qScale", op::ToString(qScaleDtype).GetString(), "FLOAT");
        return ACLNN_ERR_PARAM_INVALID;
    }

    auto qFlatDtype = qFlat->GetDataType();
    if (qFlatDtype != DataType::DT_BF16) {
        OP_LOGE_FOR_INVALID_DTYPE("aclnnStemOamPrepVarlenQ", "qFlat", op::ToString(qFlatDtype).GetString(), "BF16");
        return ACLNN_ERR_PARAM_INVALID;
    }

    return ACLNN_SUCCESS;
}

static constexpr int64_t SUPPORTED_STEM_BLOCK_SIZE = 128;
static constexpr int64_t SUPPORTED_STEM_STRIDE = 16;

static aclnnStatus CheckAttr(int64_t stemBlockSize, int64_t stemStride)
{
    if (stemBlockSize != SUPPORTED_STEM_BLOCK_SIZE) {
        OP_LOGE_FOR_INVALID_VALUE("aclnnStemOamPrepVarlenQ", "stemBlockSize", std::to_string(stemBlockSize),
                                  std::to_string(SUPPORTED_STEM_BLOCK_SIZE));
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (stemStride != SUPPORTED_STEM_STRIDE) {
        OP_LOGE_FOR_INVALID_VALUE("aclnnStemOamPrepVarlenQ", "stemStride", std::to_string(stemStride),
                                  std::to_string(SUPPORTED_STEM_STRIDE));
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

} // namespace

aclnnStatus aclnnStemOamPrepVarlenQGetWorkspaceSize(const aclTensor* q, const aclIntArray* qSeqLens,
                                                    const aclIntArray* cuSeqLensQ, const aclTensor* qScale,
                                                    int64_t stemBlockSize, int64_t stemStride, aclTensor* qFlat,
                                                    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnStemOamPrepVarlenQ, DFX_IN(q, qSeqLens, cuSeqLensQ, qScale, stemBlockSize, stemStride),
                   DFX_OUT(qFlat));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto* executorImpl = uniqueExecutor.get();

    aclnnStatus ret = CheckNullptr(q, qSeqLens, cuSeqLensQ, qFlat, workspaceSize, executor);
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }

    ret = CheckAttr(stemBlockSize, stemStride);
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }

    if (q->IsEmpty() || qSeqLens->Size() == 0) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    ret = CheckShape(q, qSeqLens, cuSeqLensQ, qScale, qFlat);
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }

    ret = CheckDtype(q, qScale, qFlat);
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }

    q = l0op::Contiguous(q, executorImpl);
    CHECK_RET(q != nullptr, ACLNN_ERR_INNER_NULLPTR);

    if (qScale != nullptr) {
        qScale = l0op::Contiguous(qScale, executorImpl);
        CHECK_RET(qScale != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    auto output = l0op::StemOamPrepVarlenQ(q, qSeqLens, cuSeqLensQ, qScale, stemBlockSize, stemStride, executorImpl);
    CHECK_RET(output != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyResult = l0op::ViewCopy(output, qFlat, executorImpl);
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = executorImpl->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnStemOamPrepVarlenQ(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnStemOamPrepVarlenQ);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
