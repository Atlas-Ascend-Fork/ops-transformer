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
#include <cstring>
#include <limits>
#include <string>
#include "acl/acl.h"
#include "aclnn_msa_index_score.h"
#include "opdev/common_types.h"
#include "opdev/op_errno.h"
#include "opdev/op_log.h"
#include "op_common/log/log.h"
#include "../op_kernel/msa_index_score_common.h"

namespace {
using namespace MsaIndexScoreNs;

constexpr const char* OP_NAME = "MsaIndexScore";
constexpr size_t SCORE_RANK = 3;
constexpr size_t SCORE_BLOCK_DIM = SCORE_RANK - 1;
constexpr size_t BLOCK_TABLE_RANK = 2;
constexpr size_t TABLE_WIDTH_DIM = BLOCK_TABLE_RANK - 1;
constexpr int64_t UNKNOWN_BLOCK_LIMIT = -1;

bool CheckBlockCount(const char* paramName, int64_t blocks, int64_t limit)
{
    OP_CHECK(blocks >= 0 && blocks <= limit,
             OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(OP_NAME, paramName, std::to_string(blocks),
                                                   "must be in [0, " + std::to_string(limit) + "]"),
             return false);
    return true;
}

bool CheckSparseModeAndMask(int64_t sparseMode, const aclTensor* attenMask)
{
    // Match the host's optional-input convention: rank-zero placeholders are absent.
    const bool hasMask = attenMask != nullptr && attenMask->GetViewShape().GetDimNum() > 0;
    OP_CHECK(sparseMode == MSA_SPARSE_MODE_DEFAULT || sparseMode == MSA_SPARSE_MODE_RIGHT_DOWN,
             OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(OP_NAME, "sparseMode", std::to_string(sparseMode), "must be 0 or 3"),
             return false);
    OP_CHECK((sparseMode == MSA_SPARSE_MODE_RIGHT_DOWN) == hasMask,
             OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                 OP_NAME, "sparseMode, attenMaskOptional",
                 std::to_string(sparseMode) + ", " + (hasMask ? "present" : "absent"),
                 "attenMaskOptional must be absent for sparseMode 0 and present for sparseMode 3; "
                 "a rank-zero placeholder is absent"),
             return false);
    OP_CHECK(!hasMask || attenMask->GetDataType() == op::DataType::DT_INT8,
             OP_LOGE_FOR_INVALID_DTYPE(OP_NAME, "attenMaskOptional", op::ToString(attenMask->GetDataType()).GetString(),
                                       "INT8"),
             return false);
    return true;
}

bool CheckKeyLayout(const char* layoutKey, bool& paged)
{
    const char* layout = (layoutKey == nullptr || layoutKey[0] == '\0') ? "BBND" : layoutKey;
    paged = std::strcmp(layout, "BBND") == 0 || std::strcmp(layout, "BNBD") == 0;
    OP_CHECK(
        paged || std::strcmp(layout, "TND") == 0 || std::strcmp(layout, "BSND") == 0 ||
            std::strcmp(layout, "BNSD") == 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(OP_NAME, "layoutKeyOptional", layout,
                                              "must be BBND, BNBD, TND, BSND or BNSD; null or empty defaults to BBND"),
        return false);
    return true;
}

int64_t ResolveLogicalBlockLimit(const aclTensor* blockTable, const aclTensor* score, bool paged, int64_t returnChoice)
{
    // The base API fixes pool_block_size=128. Mirror LogicalBlockLimit for score
    // output, including its page-table clamp; do not use the aligned score width
    // alone for paged keys. Leave unavailable/malformed shapes to the inner API.
    int64_t logicalBlocks = UNKNOWN_BLOCK_LIMIT;
    if (returnChoice == MSA_RETURN_SCORE && score != nullptr && score->GetViewShape().GetDimNum() == SCORE_RANK) {
        logicalBlocks = score->GetViewShape().GetDim(SCORE_BLOCK_DIM);
    }
    if (paged && blockTable != nullptr && blockTable->GetViewShape().GetDimNum() == BLOCK_TABLE_RANK) {
        const int64_t tableWidth = blockTable->GetViewShape().GetDim(TABLE_WIDTH_DIM);
        if (tableWidth > 0 && (logicalBlocks < 0 || tableWidth < logicalBlocks)) {
            logicalBlocks = tableWidth;
        }
    }
    return logicalBlocks;
}

bool CheckSparseParams(const aclTensor* blockTable, const aclTensor* attenMask, const char* layoutKey,
                       int64_t sparseMode, int64_t initBlocks, int64_t localBlocks, int64_t returnChoice,
                       const aclTensor* score)
{
    // Tiling stores both attributes as uint32_t; reject before any narrowing.
    constexpr int64_t MAX_BLOCKS = std::numeric_limits<uint32_t>::max();
    if (!CheckSparseModeAndMask(sparseMode, attenMask) || !CheckBlockCount("initBlocks", initBlocks, MAX_BLOCKS) ||
        !CheckBlockCount("localBlocks", localBlocks, MAX_BLOCKS)) {
        return false;
    }
    bool paged = false;
    if (!CheckKeyLayout(layoutKey, paged)) {
        return false;
    }
    const int64_t logicalBlocks = ResolveLogicalBlockLimit(blockTable, score, paged, returnChoice);
    return logicalBlocks < 0 || (CheckBlockCount("initBlocks", initBlocks, logicalBlocks) &&
                                 CheckBlockCount("localBlocks", localBlocks, logicalBlocks));
}
} // namespace

#ifdef __cplusplus
extern "C" {
#endif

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

aclnnStatus aclnnMsaIndexScoreGetWorkspaceSize(
    const aclTensor* query, const aclTensor* key, const aclTensor* startLoc, const aclTensor* blockTableOptional,
    const aclTensor* queryScaleOptional, const aclTensor* keyScaleOptional, const aclTensor* attenMaskOptional,
    const aclTensor* actualSeqQlenOptional, const aclTensor* actualSeqKlenOptional, char* layoutKeyOptional,
    int64_t sparseMode, int64_t initBlocks, int64_t localBlocks, int64_t returnChoice, int64_t topk,
    int64_t compressFactor, const aclTensor* scoreOptional, const aclTensor* sparseIndicesOptional,
    const aclTensor* sparseValuesOptional, const aclTensor* sparseCountOptional, uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    OP_CHECK(workspaceSize != nullptr, OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "workspaceSize"),
             return ACLNN_ERR_PARAM_NULLPTR);
    aclDataType queryType = ACL_DT_UNDEFINED;
    OP_CHECK(
        query == nullptr || aclGetDataType(query, &queryType) != ACL_SUCCESS || queryType != ACL_INT8,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            OP_NAME, "query", "INT8", "the V1 API does not support INT8 query; use a supported floating-point dtype"),
        return ACLNN_ERR_PARAM_INVALID);
    if (!CheckSparseParams(blockTableOptional, attenMaskOptional, layoutKeyOptional, sparseMode, initBlocks,
                           localBlocks, returnChoice, scoreOptional)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    // 原始参数表固定 layout_query="TND"、pool_block_size=128。
    return aclnnInnerMsaIndexScoreGetWorkspaceSize(
        query, key, startLoc, blockTableOptional, queryScaleOptional, keyScaleOptional, attenMaskOptional,
        actualSeqQlenOptional, actualSeqKlenOptional, layoutKeyOptional, sparseMode, initBlocks, localBlocks,
        const_cast<char*>("TND"), 128, returnChoice, topk, compressFactor, scoreOptional, sparseIndicesOptional,
        sparseValuesOptional, sparseCountOptional, workspaceSize, executor);
}

aclnnStatus aclnnMsaIndexScore(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    return aclnnInnerMsaIndexScore(workspace, workspaceSize, executor, stream);
}
