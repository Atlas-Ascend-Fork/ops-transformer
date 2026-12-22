/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstddef>
#include <string>
#include "aclnn_msa_index_score_v2.h"
#include "opdev/common_types.h"
#include "opdev/op_errno.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "op_common/log/log.h"

namespace {
constexpr const char* OP_NAME = "MsaIndexScore";

bool CheckQueryKeyDtypes(const aclTensor* query, const aclTensor* key)
{
    using op::DataType;
    const auto qType = query->GetDataType();
    const auto kType = key->GetDataType();
    OP_CHECK(qType == kType,
             OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                 OP_NAME, "query, key",
                 std::string(op::ToString(qType).GetString()) + ", " + op::ToString(kType).GetString(),
                 "query and key must have the same dtype"),
             return false);
    if (qType == DataType::DT_FLOAT16 || qType == DataType::DT_BF16) {
        return true;
    }
    const auto arch = op::GetCurrentPlatformInfo().GetCurNpuArch();
    const bool isA8C8 = arch == NpuArch::DAV_2201 && qType == DataType::DT_INT8;
    const bool isFp8OrMxFp4 =
        qType == DataType::DT_FLOAT8_E5M2 || qType == DataType::DT_FLOAT8_E4M3FN || qType == DataType::DT_FLOAT4_E2M1;
    OP_CHECK(isA8C8 || (arch == NpuArch::DAV_3510 && isFp8OrMxFp4),
             OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                 OP_NAME, "query", op::ToString(qType).GetString(),
                 "expected FLOAT16 or BFLOAT16, INT8 on Atlas A2/A3, or FLOAT8_E5M2, FLOAT8_E4M3FN or "
                 "FLOAT4_E2M1 on Ascend 950"),
             return false);
    return true;
}
} // namespace

#ifdef __cplusplus
extern "C" {
#endif

// aclnn_inner 生成的内部 ABI：参数 = def 全集。V2 与 base 两个公有包装共用同一个原型。
extern aclnnStatus aclnnInnerMsaIndexScoreGetWorkspaceSize(
    const aclTensor* query, const aclTensor* key, const aclTensor* startLoc, const aclTensor* blockTableOptional,
    const aclTensor* queryScaleOptional, const aclTensor* keyScaleOptional, const aclTensor* attenMaskOptional,
    const aclTensor* actualSeqQlenOptional, const aclTensor* actualSeqKlenOptional, char* layoutKeyOptional,
    int64_t sparseMode, int64_t initBlocks, int64_t localBlocks, char* layoutQueryOptional, int64_t poolBlockSize,
    int64_t returnChoice, int64_t topk, int64_t compressFactor, const aclTensor* scoreOptional,
    const aclTensor* sparseIndicesOptional, const aclTensor* sparseValuesOptional, const aclTensor* sparseCountOptional,
    uint64_t* workspaceSize, aclOpExecutor** executor);

extern aclnnStatus aclnnInnerMsaIndexScore(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                           const aclrtStream stream);

#ifdef __cplusplus
}
#endif

ACLNN_API aclnnStatus aclnnMsaIndexScoreV2GetWorkspaceSize(
    const aclTensor* query, const aclTensor* key, const aclTensor* startLoc, const aclTensor* blockTableOptional,
    const aclTensor* queryScaleOptional, const aclTensor* keyScaleOptional, const aclTensor* attenMaskOptional,
    const aclTensor* actualSeqQlenOptional, const aclTensor* actualSeqKlenOptional, char* layoutKeyOptional,
    int64_t sparseMode, int64_t initBlocks, int64_t localBlocks, char* layoutQueryOptional, int64_t poolBlockSize,
    int64_t returnChoice, int64_t topk, int64_t compressFactor, const aclTensor* score, const aclTensor* sparseIndices,
    const aclTensor* sparseValues, const aclTensor* sparseCount, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK(query != nullptr, OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "query"), return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK(key != nullptr, OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "key"), return ACLNN_ERR_PARAM_NULLPTR);
    // Score is optional only when V2 returns fused TopK outputs.
    if (returnChoice == 0 && score == nullptr) {
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (!CheckQueryKeyDtypes(query, key)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    // 缺省归一：空 / 空串回落 TND；poolBlockSize 非正数回落 128（host tiling 再做 16/128 白名单校验）。
    char layoutQueryDefault[] = "TND";
    char* layoutQuery =
        (layoutQueryOptional == nullptr || layoutQueryOptional[0] == '\0') ? layoutQueryDefault : layoutQueryOptional;
    const int64_t poolBlockSizeNorm = (poolBlockSize <= 0) ? 128 : poolBlockSize;
    const aclnnStatus ret = aclnnInnerMsaIndexScoreGetWorkspaceSize(
        query, key, startLoc, blockTableOptional, queryScaleOptional, keyScaleOptional, attenMaskOptional,
        actualSeqQlenOptional, actualSeqKlenOptional, layoutKeyOptional, sparseMode, initBlocks, localBlocks,
        layoutQuery, poolBlockSizeNorm, returnChoice, topk, compressFactor, score, sparseIndices, sparseValues,
        sparseCount, workspaceSize, executor);
    return ret;
}

ACLNN_API aclnnStatus aclnnMsaIndexScoreV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                           aclrtStream stream)
{
    const aclnnStatus ret = aclnnInnerMsaIndexScore(workspace, workspaceSize, executor, stream);
    return ret;
}
