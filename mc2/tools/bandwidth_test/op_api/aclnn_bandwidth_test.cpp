/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclnn_bandwidth_test.h"
#include <cstdint>
#include <cstring>
#include "aclnn_kernels/common/op_error_check.h"
#include "common/utils/op_mc2_def.h"
#include "opdev/op_log.h"
#include "opdev/common_types.h"
#include "aclnnInner_bandwidth_test.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

enum NnopbaseHcclServerType {
    NNOPBASE_HCCL_SERVER_TYPE_AICPU = 0,
    NNOPBASE_HCCL_SERVER_TYPE_MTE,
    NNOPBASE_HCCL_SERVER_TYPE_CCU,
    NNOPBASE_HCCL_SERVER_TYPE_END
};

extern "C" void __attribute__((weak)) NnopbaseSetHcclServerType(void* executor, NnopbaseHcclServerType sType);

static bool CheckNotNull(const aclTensor* context, const aclTensor* x, const aclTensor* dstRankId, aclTensor* y,
                         aclTensor* receiveCnt, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_LOGD("aclnn_bandwidth_test CheckNotNull start");
    OP_CHECK_NULL(context, return false);
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(dstRankId, return false);
    OP_CHECK_NULL(y, return false);
    OP_CHECK_NULL(receiveCnt, return false);
    if (workspaceSize == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "workspaceSize must not be nullptr.");
        return false;
    }
    if (executor == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "executor must not be nullptr.");
        return false;
    }
    OP_LOGD("aclnn_bandwidth_test CheckNotNull success");
    return true;
}

static aclnnStatus CheckParams(char* group, int64_t worldSize, int64_t maxBs, int64_t mode, int64_t cclBufferSize)
{
    OP_LOGD("aclnn_bandwidth_test CheckParams start");
    if (group == nullptr || strnlen(group, HCCL_GROUP_NAME_MAX) == 0) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "group name is Empty");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (worldSize <= 0 || worldSize > 1024 || maxBs <= 0 || maxBs > INT32_MAX / worldSize) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Invalid worldSize=%ld or maxBs=%ld", worldSize, maxBs);
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (mode < 0 || mode > 5) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "mode must be in [0, 5], got %ld", mode);
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (cclBufferSize <= 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "cclBufferSize must describe the context-owned Win, got %ld", cclBufferSize);
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (strnlen(group, HCCL_GROUP_NAME_MAX) >= HCCL_GROUP_NAME_MAX) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "group name exceeds max length %zu", HCCL_GROUP_NAME_MAX);
        return ACLNN_ERR_PARAM_NULLPTR;
    }

    OP_LOGD("aclnn_bandwidth_test CheckParams success");
    return ACLNN_SUCCESS;
}

// MC2-1.5: mode 5 RTT results reuse the first 12 bytes of y as 3 uint32; the y first row must be at least
// 16 bytes (documented minimum, also enforced by tiling) so the write stays within y's actual storage.
static aclnnStatus CheckRttModeOutput(const aclTensor* y, int64_t mode)
{
    if (mode != 5) {
        return ACLNN_SUCCESS;
    }
    if (y->GetViewShape().GetDimNum() != 2) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "y must be 2D in mode 5, got %zuD.", y->GetViewShape().GetDimNum());
        return ACLNN_ERR_PARAM_INVALID;
    }
    const auto yDtype = static_cast<op::DataType>(y->GetDataType());
    if (yDtype != op::DataType::DT_FLOAT16 && yDtype != op::DataType::DT_BF16) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "y dtype must be float16 or bfloat16, got %ld.",
                static_cast<long>(y->GetDataType()));
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t firstRowBytes = y->GetViewShape().GetDim(1) * 2; // fp16/bfloat16 are both 2 bytes
    if (firstRowBytes < 16) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "mode 5 requires y first row bytes (dim1 * dtypeSize) >= 16, got %ld.",
                firstRowBytes);
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnBandwidthTestGetWorkspaceSize(const aclTensor* context, const aclTensor* x, const aclTensor* dstRankId,
                                               char* group, int64_t worldSize, int64_t maxBs, int64_t mode,
                                               int64_t cclBufferSize, char* commAlg, int64_t aivNum,
                                               int64_t batchTokens, bool sharedJetty, int64_t sharedJettyNum,
                                               int64_t drainThreshold, int64_t peersPerJetty, aclTensor* y,
                                               aclTensor* receiveCnt, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_LOGD("aclnnBandwidthTestGetWorkspaceSize start");
    CHECK_RET(CheckNotNull(context, x, dstRankId, y, receiveCnt, workspaceSize, executor), ACLNN_ERR_PARAM_NULLPTR);
    auto retParam = CheckParams(group, worldSize, maxBs, mode, cclBufferSize);
    CHECK_RET(retParam == ACLNN_SUCCESS, retParam);
    // Fail fast in the first phase before any executor/launch: mode 5 writes a 12-byte uint32 view into y.
    auto retRtt = CheckRttModeOutput(y, mode);
    CHECK_RET(retRtt == ACLNN_SUCCESS, retRtt);
    // The caller owns the context and registered Win through asynchronous execution and graph replay.
    aclnnStatus aclnnRet = aclnnInnerBandwidthTestGetWorkspaceSize(
        context, x, dstRankId, group, worldSize, maxBs, mode, cclBufferSize, commAlg, aivNum, batchTokens, sharedJetty,
        sharedJettyNum, drainThreshold, peersPerJetty, y, receiveCnt, workspaceSize, executor);
    OP_LOGD("aclnnBandwidthTestGetWorkspaceSize end");
    return aclnnRet;
}

aclnnStatus aclnnBandwidthTest(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    OP_LOGD("aclnnBandwidthTest start");

    // Match MoeEpCombine: select AIV communication on the actual executor before launch.
    if (NnopbaseSetHcclServerType) {
        NnopbaseSetHcclServerType(executor, NNOPBASE_HCCL_SERVER_TYPE_MTE);
    }
    aclnnStatus ret = aclnnInnerBandwidthTest(workspace, workspaceSize, executor, stream);
    OP_LOGD("aclnnBandwidthTest end");
    return ret;
}

#ifdef __cplusplus
}
#endif
