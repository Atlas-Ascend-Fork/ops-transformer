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
 * \file aclnn_norm_rope_concat.cpp
 * \brief
 */
#include <string>
#include "graph/types.h"
#include "aclnn_norm_rope_concat.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

namespace {
constexpr int64_t NORM_TYPE_LAYER_NORM = 1;
constexpr int64_t NORM_TYPE_LAYER_NORM_AFFINE = 2;
constexpr int64_t NORM_TYPE_RMS_NORM_AFFINE = 4;

static bool IsLayerNormType(int64_t normType)
{
    return normType == NORM_TYPE_LAYER_NORM || normType == NORM_TYPE_LAYER_NORM_AFFINE;
}

static aclnnStatus CheckRmsNormAffineWeights(int64_t normType, int64_t normAddedType, const aclTensor* encoderQuery,
                                             const aclTensor* encoderKey, const aclTensor* normQueryWeight,
                                             const aclTensor* normKeyWeight, const aclTensor* normAddedQueryWeight,
                                             const aclTensor* normAddedKeyWeight)
{
    if (normType == NORM_TYPE_RMS_NORM_AFFINE) {
        if (normQueryWeight == nullptr || normKeyWeight == nullptr) {
            OP_LOGE(ACLNN_ERR_PARAM_NULLPTR,
                    "aclnnNormRopeConcat: normType=%ld (RMS_NORM_AFFINE) requires normQueryWeight and normKeyWeight, "
                    "but at least one of them is nullptr.",
                    normType);
            return ACLNN_ERR_PARAM_NULLPTR;
        }
    }
    if (normAddedType == NORM_TYPE_RMS_NORM_AFFINE) {
        if ((encoderQuery != nullptr || encoderKey != nullptr) &&
            (normAddedQueryWeight == nullptr || normAddedKeyWeight == nullptr)) {
            OP_LOGE(ACLNN_ERR_PARAM_NULLPTR,
                    "aclnnNormRopeConcat: normAddedType=%ld (RMS_NORM_AFFINE) with encoder input requires "
                    "normAddedQueryWeight and normAddedKeyWeight, but at least one of them is nullptr.",
                    normAddedType);
            return ACLNN_ERR_PARAM_NULLPTR;
        }
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckTrainingStatsOutputs(bool isTraining, int64_t normType, int64_t normAddedType,
                                             const aclTensor* normQueryMean, const aclTensor* normQueryRstd,
                                             const aclTensor* normKeyMean, const aclTensor* normKeyRstd,
                                             const aclTensor* normAddedQueryMean, const aclTensor* normAddedQueryRstd,
                                             const aclTensor* normAddedKeyMean, const aclTensor* normAddedKeyRstd)
{
    if (!isTraining) {
        return ACLNN_SUCCESS;
    }
    if (IsLayerNormType(normType) &&
        (normQueryMean == nullptr || normQueryRstd == nullptr || normKeyMean == nullptr || normKeyRstd == nullptr)) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR,
                "aclnnNormRopeConcat: normType=%ld with isTraining=true requires normQueryMean, normQueryRstd, "
                "normKeyMean and normKeyRstd, but at least one of them is nullptr.",
                normType);
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (IsLayerNormType(normAddedType) && (normAddedQueryMean == nullptr || normAddedQueryRstd == nullptr ||
                                           normAddedKeyMean == nullptr || normAddedKeyRstd == nullptr)) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR,
                "aclnnNormRopeConcat: normAddedType=%ld with isTraining=true requires normAddedQueryMean, "
                "normAddedQueryRstd, normAddedKeyMean and normAddedKeyRstd, but at least one of them is nullptr.",
                normAddedType);
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    return ACLNN_SUCCESS;
}
} // namespace

// 文档口径：非连续输入由接口内部转为连续，非连续输出不支持；按issue要求仅告警不拦截，保持原有调用方式可用
static void WarnIfOutputNonContiguous(const aclTensor* queryOutput, const aclTensor* keyOutput,
                                      const aclTensor* valueOutput, const aclTensor* normQueryMean,
                                      const aclTensor* normQueryRstd, const aclTensor* normKeyMean,
                                      const aclTensor* normKeyRstd, const aclTensor* normAddedQueryMean,
                                      const aclTensor* normAddedQueryRstd, const aclTensor* normAddedKeyMean,
                                      const aclTensor* normAddedKeyRstd)
{
    const aclTensor* outputs[] = {queryOutput,        keyOutput,        valueOutput,     normQueryMean,
                                  normQueryRstd,      normKeyMean,      normKeyRstd,     normAddedQueryMean,
                                  normAddedQueryRstd, normAddedKeyMean, normAddedKeyRstd};
    for (const aclTensor* output : outputs) {
        if (output != nullptr && !IsContiguous(output)) {
            OP_LOGW("aclnnNormRopeConcat: non-contiguous output is not supported and outputs must be contiguous, "
                    "because the kernel writes in the contiguous layout. Pass a contiguous output and copy the "
                    "result to the target view if needed.");
            return;
        }
    }
}

#ifdef __cplusplus
extern "C" {
#endif

extern aclnnStatus aclnnInnerNormRopeConcatGetWorkspaceSize(
    const aclTensor* query, const aclTensor* key, const aclTensor* value, const aclTensor* encoderQuery,
    const aclTensor* encoderKey, const aclTensor* encoderValue, const aclTensor* normQueryWeight,
    const aclTensor* normQueryBias, const aclTensor* normKeyWeight, const aclTensor* normKeyBias,
    const aclTensor* normAddedQueryWeight, const aclTensor* normAddedQueryBias, const aclTensor* normAddedKeyWeight,
    const aclTensor* normAddedKeyBias, const aclTensor* ropeSin, const aclTensor* ropeCos, int64_t normType,
    int64_t normAddedType, int64_t ropeType, int64_t concatOrder, double eps, bool isTraining,
    const aclTensor* queryOutput, const aclTensor* keyOutput, const aclTensor* valueOutput,
    const aclTensor* normQueryMean, const aclTensor* normQueryRstd, const aclTensor* normKeyMean,
    const aclTensor* normKeyRstd, const aclTensor* normAddedQueryMean, const aclTensor* normAddedQueryRstd,
    const aclTensor* normAddedKeyMean, const aclTensor* normAddedKeyRstd, uint64_t* workspaceSize,
    aclOpExecutor** executor);

extern aclnnStatus aclnnInnerNormRopeConcat(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                            aclrtStream stream);

aclnnStatus aclnnNormRopeConcatGetWorkspaceSize(
    const aclTensor* query, const aclTensor* key, const aclTensor* value, const aclTensor* encoderQuery,
    const aclTensor* encoderKey, const aclTensor* encoderValue, const aclTensor* normQueryWeight,
    const aclTensor* normQueryBias, const aclTensor* normKeyWeight, const aclTensor* normKeyBias,
    const aclTensor* normAddedQueryWeight, const aclTensor* normAddedQueryBias, const aclTensor* normAddedKeyWeight,
    const aclTensor* normAddedKeyBias, const aclTensor* ropeSin, const aclTensor* ropeCos, int64_t normType,
    int64_t normAddedType, int64_t ropeType, int64_t concatOrder, double eps, bool isTraining,
    const aclTensor* queryOutput, const aclTensor* keyOutput, const aclTensor* valueOutput,
    const aclTensor* normQueryMean, const aclTensor* normQueryRstd, const aclTensor* normKeyMean,
    const aclTensor* normKeyRstd, const aclTensor* normAddedQueryMean, const aclTensor* normAddedQueryRstd,
    const aclTensor* normAddedKeyMean, const aclTensor* normAddedKeyRstd, uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    aclnnStatus checkRet = CheckTrainingStatsOutputs(isTraining, normType, normAddedType, normQueryMean, normQueryRstd,
                                                     normKeyMean, normKeyRstd, normAddedQueryMean, normAddedQueryRstd,
                                                     normAddedKeyMean, normAddedKeyRstd);
    if (checkRet != ACLNN_SUCCESS) {
        return checkRet;
    }
    checkRet = CheckRmsNormAffineWeights(normType, normAddedType, encoderQuery, encoderKey, normQueryWeight,
                                         normKeyWeight, normAddedQueryWeight, normAddedKeyWeight);
    if (checkRet != ACLNN_SUCCESS) {
        return checkRet;
    }
    WarnIfOutputNonContiguous(queryOutput, keyOutput, valueOutput, normQueryMean, normQueryRstd, normKeyMean,
                              normKeyRstd, normAddedQueryMean, normAddedQueryRstd, normAddedKeyMean, normAddedKeyRstd);
    return aclnnInnerNormRopeConcatGetWorkspaceSize(
        query, key, value, encoderQuery, encoderKey, encoderValue, normQueryWeight, normQueryBias, normKeyWeight,
        normKeyBias, normAddedQueryWeight, normAddedQueryBias, normAddedKeyWeight, normAddedKeyBias, ropeSin, ropeCos,
        normType, normAddedType, ropeType, concatOrder, eps, isTraining, queryOutput, keyOutput, valueOutput,
        normQueryMean, normQueryRstd, normKeyMean, normKeyRstd, normAddedQueryMean, normAddedQueryRstd,
        normAddedKeyMean, normAddedKeyRstd, workspaceSize, executor);
}

aclnnStatus aclnnNormRopeConcat(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    return aclnnInnerNormRopeConcat(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
