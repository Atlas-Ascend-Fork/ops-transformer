/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_prompt_flash_attention_v3.h"
#include "prompt_flash_attention_inner.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/pad.h"
#include "aclnn_kernels/reshape.h"
#include "aclnn_kernels/slice.h"
#include "aclnn_kernels/transpose.h"
#include "opdev/common_types.h"
#include "opdev/fast_vector.h"
#include "opdev/op_errno.h"
#include "opdev/op_executor.h"
#include "base/err_msg.h"
#include <cstring>

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

namespace {
constexpr int64_t MAX_INNER_PRECISE = 3;
constexpr int64_t APPROXIMATE_INNER_PRECISE = 4;
constexpr int64_t MAX_SPARSE_MODE = 4;

static aclnnStatus CheckSequenceLengths(const char* inputLayout, const aclIntArray* actualSeqLengths,
                                        const aclIntArray* actualSeqLengthsKv)
{
    if (strcmp(inputLayout, "TND") != 0) {
        return ACLNN_SUCCESS;
    }
    if (actualSeqLengths == nullptr || actualSeqLengthsKv == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "TND requires both actualSeqLengths and actualSeqLengthsKv.");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (actualSeqLengths->Size() == 0 || actualSeqLengths->Size() != actualSeqLengthsKv->Size()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "TND sequence length arrays must be nonempty and have the same size.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

static bool CheckQuantizationTypes(const aclTensor* deqScale1, const aclTensor* quantScale1, const aclTensor* deqScale2)
{
    for (const auto* scale : {deqScale1, deqScale2}) {
        if (scale != nullptr && scale->GetDataType() != DataType::DT_UINT64 &&
            scale->GetDataType() != DataType::DT_FLOAT) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "deqScale1 and deqScale2 only support UINT64 or FLOAT32.");
            return false;
        }
    }
    if (quantScale1 != nullptr && quantScale1->GetDataType() != DataType::DT_FLOAT) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "quantScale1 only supports FLOAT32.");
        return false;
    }
    return true;
}

static aclnnStatus CheckV3Params(const aclTensor* query, const aclTensor* key, const aclTensor* value,
                                 const aclIntArray* actualSeqLengths, const aclIntArray* actualSeqLengthsKv,
                                 const aclTensor* deqScale1, const aclTensor* quantScale1, const aclTensor* deqScale2,
                                 const aclTensor* quantScale2, const char* inputLayout, int64_t sparseMode,
                                 int64_t innerPrecise, const aclTensor* attentionOut)
{
    if (query == nullptr || key == nullptr || value == nullptr || inputLayout == nullptr || attentionOut == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "Required PFA V3 inputs and output must not be nullptr.");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    // Keep the shared implementation's empty-output fast path before optional parameter validation.
    if (attentionOut->IsEmpty()) {
        return ACLNN_SUCCESS;
    }
    const bool is310P = GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_2002;
    const auto maxInnerPrecise = is310P ? APPROXIMATE_INNER_PRECISE : MAX_INNER_PRECISE;
    if (innerPrecise < 0 || innerPrecise > maxInnerPrecise || sparseMode < 0 ||
        sparseMode > (is310P ? 0 : MAX_SPARSE_MODE)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "innerPrecise or sparseMode is outside the supported range.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    auto ret = CheckSequenceLengths(inputLayout, actualSeqLengths, actualSeqLengthsKv);
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }
    if (!CheckQuantizationTypes(deqScale1, quantScale1, deqScale2)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if ((query->GetDataType() == DataType::DT_INT8 &&
         (deqScale1 == nullptr || quantScale1 == nullptr || deqScale2 == nullptr)) ||
        (attentionOut->GetDataType() == DataType::DT_INT8 && quantScale2 == nullptr)) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "Required quantization scales must not be nullptr.");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnPromptFlashAttentionV3GetWorkspaceSize(
    const aclTensor* query, const aclTensor* key, const aclTensor* value, const aclTensor* pseShift,
    const aclTensor* attenMask, const aclIntArray* actualSeqLengths, const aclIntArray* actualSeqLengthsKv,
    const aclTensor* deqScale1,
    const aclTensor* quantScale1, // quantScale1 of V3
    const aclTensor* deqScale2, const aclTensor* quantScale2, const aclTensor* quantOffset2, int64_t numHeads,
    double scaleValue, int64_t preTokens, int64_t nextTokens,
    char* inputLayout, // inputLayout of V3
    int64_t numKeyValueHeads, int64_t sparseMode, int64_t innerPrecise, const aclTensor* attentionOut,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    if (GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_3510) {
        OP_LOGE(ACLNN_ERR_RUNTIME_ERROR,
                "Interface aclnnPromptFlashAttention versions V1 to V3 are no longer supported on Ascend950.");
        return ACLNN_ERR_RUNTIME_ERROR;
    }
    if (GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_5102) {
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1009", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{
                "aclnnPromptFlashAttentionV3",
                "Interface aclnnPromptFlashAttention versions V1 to V3 are no longer supported on Ascend5102."}));
        return ACLNN_ERR_RUNTIME_ERROR;
    }
    if (workspaceSize == nullptr || executor == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "workspaceSize and executor must not be nullptr.");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    const auto ret = CheckV3Params(query, key, value, actualSeqLengths, actualSeqLengthsKv, deqScale1, quantScale1,
                                   deqScale2, quantScale2, inputLayout, sparseMode, innerPrecise, attentionOut);
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }
    return InnerPromptFlashAttentionGetWorkspaceSize(
        query, key, value, pseShift, attenMask, actualSeqLengths, actualSeqLengthsKv, deqScale1, quantScale1, deqScale2,
        quantScale2, quantOffset2, numHeads, scaleValue, preTokens, nextTokens, inputLayout, numKeyValueHeads,
        sparseMode, innerPrecise, attentionOut, workspaceSize, executor);
}

aclnnStatus aclnnPromptFlashAttentionV3(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                        const aclrtStream stream)
{ // V3 call aclnn inner
    if (GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_3510) {
        OP_LOGE(ACLNN_ERR_RUNTIME_ERROR,
                "Interface aclnnPromptFlashAttention versions V1 to V3 are no longer supported on Ascend950.");
        return ACLNN_ERR_RUNTIME_ERROR;
    }
    if (GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_5102) {
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1009", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{
                "aclnnPromptFlashAttentionV3",
                "Interface aclnnPromptFlashAttention versions V1 to V3 are no longer supported on Ascend5102."}));
        return ACLNN_ERR_RUNTIME_ERROR;
    }
    return InnerPromptFlashAttention(workspace, workspaceSize, executor, stream);
}

} // namespace

#ifdef __cplusplus
}
#endif
