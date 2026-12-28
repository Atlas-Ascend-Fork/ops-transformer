/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_moe_gating_top_k_v3.h"
#include "external/aclnn_kernels/aclnn_platform.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "op_api/op_api_def.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/op_log.h"
#include "moe_gating_top_k.h"

using namespace op;

namespace {
constexpr size_t X_DIM_NUM = 2;

bool IsMoeGatingTopKV3Supported()
{
    return Ops::Transformer::AclnnUtil::IsRegbase();
}

aclnnStatus CheckParams(const aclTensor* x, const aclTensor* bias, const aclTensor* inputIds, const aclTensor* tid2eid,
                        const aclTensor* additionalBias, const aclTensor* tokenMask, const aclTensor* yOut,
                        const aclTensor* expertIdxOut, const aclTensor* outOut, int64_t k)
{
    OP_CHECK_NULL(x, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(yOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(expertIdxOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(outOut, return ACLNN_ERR_PARAM_NULLPTR);

    const auto& shape = x->GetViewShape();
    OP_CHECK_WRONG_DIMENSION(x, X_DIM_NUM, return ACLNN_ERR_PARAM_INVALID);
    if (k <= 0 || k > shape.GetDim(1)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "k must be in [1, %ld], but got %ld.", shape.GetDim(1), k);
        return ACLNN_ERR_PARAM_INVALID;
    }
    const std::initializer_list<DataType> floatTypes = {DataType::DT_FLOAT16, DataType::DT_BF16, DataType::DT_FLOAT};
    const std::initializer_list<DataType> indexTypes = {DataType::DT_INT32, DataType::DT_INT64};
    if (shape.GetShapeSize() != 0) {
        OP_CHECK_DTYPE_NOT_SUPPORT(x, floatTypes, return ACLNN_ERR_PARAM_INVALID);
    }
    for (const auto* tensor : {bias, yOut}) {
        if (tensor != nullptr && tensor->GetViewShape().GetShapeSize() != 0) {
            OP_CHECK_DTYPE_NOT_SUPPORT(tensor, floatTypes, return ACLNN_ERR_PARAM_INVALID);
            OP_CHECK_DTYPE_NOT_SAME(x, tensor, return ACLNN_ERR_PARAM_INVALID);
        }
    }
    for (const auto* tensor : {inputIds, tid2eid}) {
        if (tensor != nullptr && tensor->GetViewShape().GetShapeSize() != 0) {
            OP_CHECK_DTYPE_NOT_SUPPORT(tensor, indexTypes, return ACLNN_ERR_PARAM_INVALID);
        }
    }
    OP_CHECK_DTYPE_NOT_MATCH(expertIdxOut, DataType::DT_INT32, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(outOut, DataType::DT_FLOAT, return ACLNN_ERR_PARAM_INVALID);

    if (additionalBias != nullptr) {
        OP_CHECK_DTYPE_NOT_MATCH(additionalBias, x->GetDataType(), return ACLNN_ERR_PARAM_INVALID);
        OP_CHECK_WRONG_DIMENSION(additionalBias, 1, return ACLNN_ERR_PARAM_INVALID);
        OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(additionalBias, (op::Shape{shape.GetDim(1)}),
                                                    return ACLNN_ERR_PARAM_INVALID);
    }
    if (tokenMask != nullptr) {
        OP_CHECK_DTYPE_NOT_MATCH(tokenMask, DataType::DT_BOOL, return ACLNN_ERR_PARAM_INVALID);
        OP_CHECK_WRONG_DIMENSION(tokenMask, 1, return ACLNN_ERR_PARAM_INVALID);
        OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(tokenMask, (op::Shape{shape.GetDim(0)}),
                                                    return ACLNN_ERR_PARAM_INVALID);
    }

    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(yOut, (op::Shape{shape.GetDim(0), k}), return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(expertIdxOut, (op::Shape{shape.GetDim(0), k}),
                                                return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(outOut, (op::Shape{shape.GetDim(0), shape.GetDim(1)}),
                                                return ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

aclnnStatus PrepareOptional(const aclTensor* input, const aclTensor*& output, aclOpExecutor* executor)
{
    output = input == nullptr ? nullptr : l0op::Contiguous(input, executor);
    CHECK_RET(input == nullptr || output != nullptr, ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}
} // namespace

#ifdef __cplusplus
extern "C" {
#endif

ACLNN_API aclnnStatus aclnnMoeGatingTopKV3GetWorkspaceSize(
    const aclTensor* x, const aclTensor* biasOptional, const aclTensor* inputIdsOptional,
    const aclTensor* tid2eidOptional, const aclTensor* additionalBias, const aclTensor* tokenMask, int64_t k,
    int64_t kGroup, int64_t groupCount, int64_t groupSelectMode, int64_t renorm, int64_t normType, bool outFlag,
    double routedScalingFactor, double eps, const aclTensor* yOut, const aclTensor* expertIdxOut,
    const aclTensor* outOut, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnMoeGatingTopKV3,
                   DFX_IN(x, biasOptional, inputIdsOptional, tid2eidOptional, additionalBias, tokenMask, k, kGroup,
                          groupCount, groupSelectMode, renorm, normType, outFlag, routedScalingFactor, eps),
                   DFX_OUT(yOut, expertIdxOut, outOut));

    if (!IsMoeGatingTopKV3Supported()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "aclnnMoeGatingTopKV3 is only supported on RegBase platforms, actual arch is %d.",
                static_cast<int>(GetCurrentPlatformInfo().GetCurNpuArch()));
        return ACLNN_ERR_PARAM_INVALID;
    }
    auto ret = CheckParams(x, biasOptional, inputIdsOptional, tid2eidOptional, additionalBias, tokenMask, yOut,
                           expertIdxOut, outOut, k);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const aclTensor* biasContiguous = nullptr;
    const aclTensor* inputIdsContiguous = nullptr;
    const aclTensor* tid2eidContiguous = nullptr;
    const aclTensor* additionalBiasContiguous = nullptr;
    const aclTensor* maskContiguous = nullptr;
    ret = PrepareOptional(biasOptional, biasContiguous, uniqueExecutor.get());
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    ret = PrepareOptional(inputIdsOptional, inputIdsContiguous, uniqueExecutor.get());
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    ret = PrepareOptional(tid2eidOptional, tid2eidContiguous, uniqueExecutor.get());
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    ret = PrepareOptional(additionalBias, additionalBiasContiguous, uniqueExecutor.get());
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    ret = PrepareOptional(tokenMask, maskContiguous, uniqueExecutor.get());
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    auto result =
        l0op::MoeGatingTopK(xContiguous, biasContiguous, inputIdsContiguous, tid2eidContiguous, k, kGroup, groupCount,
                            groupSelectMode, renorm, normType, outFlag, routedScalingFactor, eps, yOut, expertIdxOut,
                            outOut, uniqueExecutor.get(), additionalBiasContiguous, maskContiguous);
    CHECK_RET(result.y != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(result.expertIdx != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(result.outOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyYOutResult = l0op::ViewCopy(result.y, yOut, uniqueExecutor.get());
    CHECK_RET(viewCopyYOutResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyExpertIdxResult = l0op::ViewCopy(result.expertIdx, expertIdxOut, uniqueExecutor.get());
    CHECK_RET(viewCopyExpertIdxResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyOutOutResult = l0op::ViewCopy(result.outOut, outOut, uniqueExecutor.get());
    CHECK_RET(viewCopyOutOutResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

ACLNN_API aclnnStatus aclnnMoeGatingTopKV3(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                           aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnMoeGatingTopKV3);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
