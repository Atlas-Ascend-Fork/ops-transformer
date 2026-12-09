/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_sparse_flash_attention_grad.h"
#include "base/err_msg.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "op_host/util/op_const_def.h"

namespace sfag {
void ReportMissingOutput(const char* api, const char* name)
{
    REPORT_PREDEFINED_ERR_MSG("EZ1011", (std::vector<const char*>{"functionName", "paraName"}),
                              (std::vector<const char*>{api, name}));
}

static aclnnStatus ReportInvalidOutput(const char* name, const char* actual, const std::string& reason)
{
    REPORT_PREDEFINED_ERR_MSG("EZ1010", (std::vector<const char*>{"value", "paraName", "reason"}),
                              (std::vector<const char*>{actual, name, reason.c_str()}));
    return ACLNN_ERR_PARAM_INVALID;
}

aclnnStatus CheckOutputShape(const aclTensor* output, const char* name, const aclTensor* input, const char* inputName)
{
    if (output->GetViewShape() != input->GetViewShape()) {
        const auto reason =
            std::string("Expected the shape of ") + inputName + " " + op::ToString(input->GetViewShape()).GetString();
        return ReportInvalidOutput(name, op::ToString(output->GetViewShape()).GetString(), reason);
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckRopeOutput(const aclTensor* input, const char* inputName, const aclTensor* output,
                                   const char* name)
{
    if (output->GetDataType() != input->GetDataType()) {
        const auto reason =
            std::string("Expected the dtype of ") + inputName + " " + op::ToString(input->GetDataType()).GetString();
        return ReportInvalidOutput(name, op::ToString(output->GetDataType()).GetString(), reason);
    }
    return CheckOutputShape(output, name, input, inputName);
}

aclnnStatus CheckOptionalOutputs(const char* api, const aclTensor* value, const aclTensor* dValue,
                                 const aclTensor* queryRope, const aclTensor* keyRope, const aclTensor* dQueryRope,
                                 const aclTensor* dKeyRope, bool checkTensorTypes)
{
    if (value != nullptr && dValue == nullptr) {
        ReportMissingOutput(api, "dValueOut");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (queryRope != nullptr && keyRope != nullptr) {
        if (dQueryRope == nullptr || dKeyRope == nullptr) {
            ReportMissingOutput(api, dQueryRope == nullptr ? "dQueryRopeOutOptional" : "dKeyRopeOutOptional");
            return ACLNN_ERR_PARAM_NULLPTR;
        }
        if (checkTensorTypes) {
            auto status = CheckRopeOutput(queryRope, "queryRopeOptional", dQueryRope, "dQueryRopeOutOptional");
            if (status != ACLNN_SUCCESS) {
                return status;
            }
            status = CheckRopeOutput(keyRope, "keyRopeOptional", dKeyRope, "dKeyRopeOutOptional");
            if (status != ACLNN_SUCCESS) {
                return status;
            }
        }
    }
    if (checkTensorTypes && value != nullptr) {
        const auto dtype = dValue->GetDataType();
        if ((dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16) || dtype != value->GetDataType()) {
            const auto reason = std::string("Expected the same FP16 or BF16 dtype as value, which has dtype ") +
                                op::ToString(value->GetDataType()).GetString();
            return ReportInvalidOutput("dValueOut", op::ToString(dtype).GetString(), reason);
        }
    }
    return ACLNN_SUCCESS;
}
} // namespace sfag

#ifdef __cplusplus
extern "C" {
#endif

namespace {

extern aclnnStatus aclnnInnerSparseFlashAttentionGradGetWorkspaceSize(
    const aclTensor* query, const aclTensor* key, const aclTensor* sparseIndices, const aclTensor* dOut,
    const aclTensor* out, const aclTensor* softmaxMax, const aclTensor* softmaxSum, const aclTensor* sinksOptional,
    const aclTensor* valueOptional, const aclTensor* actualSeqLengthsQueryOptional,
    const aclTensor* actualSeqLengthsKvOptional, const aclTensor* queryRopeOptional, const aclTensor* keyRopeOptional,
    double scaleValue, int64_t sparseBlockSize, char* layoutOptional, int64_t sparseMode, int64_t preTokens,
    int64_t nextTokens, bool deterministic, const aclTensor* dQueryOut, const aclTensor* dKeyOut,
    const aclTensor* dValueOutOptional, const aclTensor* dQueryRopeOutOptional, const aclTensor* dKeyRopeOutOptional,
    const aclTensor* dSinksOptional, uint64_t* workspaceSize, aclOpExecutor** executor);

extern aclnnStatus aclnnInnerSparseFlashAttentionGrad(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                                      aclrtStream stream);

// V1 接口：无 sinks/dSinks（5 输出），位置参数与商发 npu_sparse_flash_attention_grad 严格对齐。
// 转发 inner 时 sinks/dSinks 传 nullptr。
aclnnStatus aclnnSparseFlashAttentionGradGetWorkspaceSize(
    const aclTensor* query, const aclTensor* key, const aclTensor* value, const aclTensor* sparseIndices,
    const aclTensor* dOut, const aclTensor* out, const aclTensor* softmaxMax, const aclTensor* softmaxSum,
    const aclTensor* actualSeqLengthsQueryOptional, const aclTensor* actualSeqLengthsKvOptional,
    const aclTensor* queryRopeOptional, const aclTensor* keyRopeOptional, double scaleValue, int64_t sparseBlockSize,
    char* layoutOptional, int64_t sparseMode, int64_t preTokens, int64_t nextTokens, bool deterministic,
    const aclTensor* dQueryOut, const aclTensor* dKeyOut, const aclTensor* dValueOut,
    const aclTensor* dQueryRopeOutOptional, const aclTensor* dKeyRopeOutOptional, uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    const auto arch = op::GetCurrentPlatformInfo().GetCurNpuArch();
    if (arch == Ops::Base::DAV_3510 || arch == Ops::Base::DAV_9201 || arch == Ops::Base::DAV_9202) {
        auto status = sfag::CheckOptionalOutputs("aclnnSparseFlashAttentionGradGetWorkspaceSize", value, dValueOut,
                                                 queryRopeOptional, keyRopeOptional, dQueryRopeOutOptional,
                                                 dKeyRopeOutOptional, true);
        if (status != ACLNN_SUCCESS) {
            return status;
        }
    }
    return aclnnInnerSparseFlashAttentionGradGetWorkspaceSize(
        query, key, sparseIndices, dOut, out, softmaxMax, softmaxSum, nullptr /*sinks*/, value,
        actualSeqLengthsQueryOptional, actualSeqLengthsKvOptional, queryRopeOptional, keyRopeOptional, scaleValue,
        sparseBlockSize, layoutOptional, sparseMode, preTokens, nextTokens, deterministic, dQueryOut, dKeyOut,
        dValueOut, dQueryRopeOutOptional, dKeyRopeOutOptional, nullptr /*dSinks*/, workspaceSize, executor);
}

aclnnStatus aclnnSparseFlashAttentionGrad(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                          aclrtStream stream)
{
    return aclnnInnerSparseFlashAttentionGrad(workspace, workspaceSize, executor, stream);
}

} // namespace

#ifdef __cplusplus
}
#endif
