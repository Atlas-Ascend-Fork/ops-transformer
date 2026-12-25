/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_quant_lightning_indexer_v3_metadata.h"
#include <string>
#include <limits>
#include "acl/acl_rt.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "quant_lightning_indexer_v3_metadata.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/tensor_view_utils.h"

namespace {
constexpr int64_t QUERY_HEAD_NUM_MIN = 1;
constexpr int64_t QUERY_HEAD_NUM_MAX = 64;
constexpr int64_t KEY_HEAD_NUM = 1;
constexpr int64_t HEAD_DIM = 128;
constexpr int64_t TOPK_MAX = 2048;
constexpr int64_t QUANT_MODE_INT8 = 2;
constexpr int64_t QUANT_MODE_INT4 = 7;
constexpr int64_t MASK_MODE_NONE = 0;
constexpr int64_t MASK_MODE_CAUSAL = 3;
constexpr int64_t CMP_RATIO_MAX = 128;
constexpr int64_t METADATA_SIZE = 1024;
constexpr int64_t CANDIDATE_TOPK_BLOCKS = 2048;
constexpr int64_t CANDIDATE_BLOCK_SIZE = 8;
constexpr int64_t MAX_SEQLEN_INT32 = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
// dcp_params 固定为 [cpWorld, cpRank, cpKvCacheInterleaveSize]
constexpr uint64_t DCP_PARAMS_SIZE = 3U;

bool IsInt32Tensor(const aclTensor* tensor)
{
    aclDataType dtype = ACL_DT_UNDEFINED;
    return tensor != nullptr && aclGetDataType(tensor, &dtype) == ACL_SUCCESS && dtype == ACL_INT32 &&
           op::IsContiguous(tensor);
}

bool IsSequenceTensor(const aclTensor* tensor, int64_t size)
{
    return tensor == nullptr || (IsInt32Tensor(tensor) && tensor->GetViewShape().GetDimNum() == 1 &&
                                 tensor->GetViewShape().GetDim(0) == size);
}

bool IsArch22ForDcp(const std::string& socVersion)
{
    return socVersion.find("Ascend950") == std::string::npos && socVersion.find("Ascend960") == std::string::npos &&
           socVersion.find("Ascend350") == std::string::npos;
}

// 与 AICPU（AI CPU）内核 CheckDcpParams 保持同一口径，首段拒绝非法 DCP 参数。
aclnnStatus CheckDcpParams(const aclIntArray* dcpParams, const aclTensor* causalSeqlensKvGlobalOptional,
                           int64_t maskMode, int64_t cmpRatio, int64_t candidateTopkBlocks, int64_t candidateBlockSize)
{
    int64_t cpWorld = 1;
    int64_t cpRank = 0;
    int64_t cpInterleaveSize = 1;
    if (dcpParams != nullptr) {
        uint64_t size = 0U;
        const int64_t* data = dcpParams->GetData();
        if (aclGetIntArraySize(dcpParams, &size) != ACL_SUCCESS || size != DCP_PARAMS_SIZE || data == nullptr) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "dcpParams must contain exactly 3 elements: [cpWorld, cpRank, cpInterleaveSize].");
            return ACLNN_ERR_PARAM_INVALID;
        }
        cpWorld = data[0];
        cpRank = data[1];
        cpInterleaveSize = data[2];
    }
    if (cpWorld < 1 || cpRank < 0 || cpRank >= cpWorld || cpInterleaveSize < 1 ||
        cpWorld > std::numeric_limits<int32_t>::max() / cpInterleaveSize) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Invalid dcpParams: cpWorld=%ld, cpRank=%ld, cpInterleaveSize=%ld.", cpWorld,
                cpRank, cpInterleaveSize);
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (cpWorld <= 1) {
        if (causalSeqlensKvGlobalOptional != nullptr || cpRank != 0 || cpInterleaveSize != 1) {
            OP_LOGE(
                ACLNN_ERR_PARAM_INVALID,
                "When cpWorld <= 1, causalSeqlensKvGlobalOptional must be nullptr and dcpParams must be {1, 0, 1}.");
            return ACLNN_ERR_PARAM_INVALID;
        }
        return ACLNN_SUCCESS;
    }
    const std::string socVersion = op::GetCurrentPlatformInfo().GetSocLongVersion();
    if (!IsArch22ForDcp(socVersion)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "DCP only supports Ascend910B/Ascend910_93, but got %s.", socVersion.c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (causalSeqlensKvGlobalOptional == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "causalSeqlensKvGlobalOptional is required when cpWorld > 1.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (maskMode != MASK_MODE_CAUSAL || cmpRatio != 1 || candidateTopkBlocks != -1 || candidateBlockSize != -1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "DCP requires maskMode=3, cmpRatio=1 and candidate attributes (-1, -1), but got maskMode=%ld, "
                "cmpRatio=%ld, candidate=(%ld, %ld).",
                maskMode, cmpRatio, candidateTopkBlocks, candidateBlockSize);
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}
} // namespace

extern "C" {
aclnnStatus aclnnQuantLightningIndexerV3MetadataGetWorkspaceSize(
    const aclTensor* cuSeqlensQOptional, const aclTensor* cuSeqlensKOptional, const aclTensor* sequsedQOptional,
    const aclTensor* sequsedKOptional, const aclTensor* cmpResidualKOptional,
    const aclTensor* causalSeqlensKvGlobalOptional, int64_t numHeadsQ, int64_t numHeadsK, int64_t headDim, int64_t topk,
    int64_t quantMode, int64_t batchSize, int64_t maxSeqlenQ, int64_t maxSeqlenK, char* layoutQOptional,
    char* layoutKOptional, int64_t maskMode, int64_t cmpRatio, int64_t candidateTopkBlocks, int64_t candidateBlockSize,
    const aclIntArray* dcpParams, const aclTensor* metadata, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    if (layoutQOptional == nullptr || layoutKOptional == nullptr || metadata == nullptr || workspaceSize == nullptr ||
        executor == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "Required input, output or executor argument is nullptr.");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if ((numHeadsQ < QUERY_HEAD_NUM_MIN || numHeadsQ > QUERY_HEAD_NUM_MAX) || numHeadsK != KEY_HEAD_NUM ||
        headDim != HEAD_DIM || topk < 1 || topk > TOPK_MAX ||
        (quantMode != QUANT_MODE_INT8 && quantMode != QUANT_MODE_INT4) || batchSize < 0 ||
        batchSize == std::numeric_limits<int64_t>::max() || maxSeqlenQ < -1 || maxSeqlenK < -1 ||
        (maskMode != MASK_MODE_NONE && maskMode != MASK_MODE_CAUSAL) || cmpRatio < 1 || cmpRatio > CMP_RATIO_MAX ||
        (cmpRatio & (cmpRatio - 1)) != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Invalid metadata scalar parameters.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const std::string layoutQ = layoutQOptional;
    const std::string layoutK = layoutKOptional;
    const bool isTnd = layoutQ == "TND";
    if ((!isTnd && layoutQ != "BSND") || layoutK != "PA_BBND" || cuSeqlensKOptional != nullptr ||
        (!isTnd && cuSeqlensQOptional != nullptr)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Invalid layouts or cumulative sequence inputs.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    // BSND 的 S1 只能由 maxSeqlenQ 提供（sequsedQ 仅为每 batch 实际有效长度，不能替代 S1）；
    // AICPU（AI CPU）内核以 int32_t 保存 maxSeqlenQ，取值范围必须落在 (0, INT32_MAX]。
    if (!isTnd && (maxSeqlenQ <= 0 || maxSeqlenQ > MAX_SEQLEN_INT32)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "When layoutQ is BSND, maxSeqlenQ must be in (0, %ld], but got %ld.",
                MAX_SEQLEN_INT32, maxSeqlenQ);
        return ACLNN_ERR_PARAM_INVALID;
    }
    if ((isTnd && cuSeqlensQOptional == nullptr) || sequsedKOptional == nullptr ||
        (maskMode == MASK_MODE_CAUSAL && cmpRatio != 1 && cmpResidualKOptional == nullptr)) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "Required sequence input is nullptr.");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (!IsSequenceTensor(cuSeqlensQOptional, batchSize + 1) || !IsSequenceTensor(sequsedQOptional, batchSize) ||
        !IsSequenceTensor(sequsedKOptional, batchSize) || !IsSequenceTensor(cmpResidualKOptional, batchSize) ||
        !IsSequenceTensor(causalSeqlensKvGlobalOptional, batchSize) || !IsInt32Tensor(metadata) ||
        metadata->GetViewShape().GetDimNum() != 1 || metadata->GetViewShape().GetDim(0) != METADATA_SIZE) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Invalid sequence tensor or metadata output descriptor.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!((candidateTopkBlocks == -1 && candidateBlockSize == -1) ||
          (candidateTopkBlocks == CANDIDATE_TOPK_BLOCKS && candidateBlockSize == CANDIDATE_BLOCK_SIZE))) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Candidate attributes must be (-1, -1) or (2048, 8).");
        return ACLNN_ERR_PARAM_INVALID;
    }
    auto dcpRet = CheckDcpParams(dcpParams, causalSeqlensKvGlobalOptional, maskMode, cmpRatio, candidateTopkBlocks,
                                 candidateBlockSize);
    CHECK_RET(dcpRet == ACLNN_SUCCESS, dcpRet);

    L2_DFX_PHASE_1(aclnnQuantLightningIndexerV3Metadata,
                   DFX_IN(cuSeqlensQOptional, cuSeqlensKOptional, sequsedQOptional, sequsedKOptional,
                          cmpResidualKOptional, causalSeqlensKvGlobalOptional, numHeadsQ, numHeadsK, headDim, topk,
                          quantMode, batchSize, maxSeqlenQ, maxSeqlenK, layoutQOptional, layoutKOptional, maskMode,
                          cmpRatio, candidateTopkBlocks, candidateBlockSize, dcpParams),
                   DFX_OUT(metadata));
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    const auto& npuInfo = op::GetCurrentPlatformInfo();
    uint32_t aicCoreNum = 0;
    uint32_t aivCoreNum = 0;
    if (aclrtGetResInCurrentThread(ACL_RT_DEV_RES_CUBE_CORE, &aicCoreNum) != ACL_SUCCESS) {
        aicCoreNum = npuInfo.GetCubeCoreNum();
    }
    if (aclrtGetResInCurrentThread(ACL_RT_DEV_RES_VECTOR_CORE, &aivCoreNum) != ACL_SUCCESS) {
        aivCoreNum = npuInfo.GetVectorCoreNum();
    }
    const std::string socVersion = npuInfo.GetSocLongVersion();
    const aclIntArray* dcpParamsArg = dcpParams;
    aclIntArray* dcpParamsLocal = nullptr;
    if (dcpParamsArg == nullptr) {
        const int64_t dcpParamsDefault[DCP_PARAMS_SIZE] = {1, 0, 1};
        dcpParamsLocal = aclCreateIntArray(dcpParamsDefault, DCP_PARAMS_SIZE);
        if (dcpParamsLocal == nullptr) {
            OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "failed to create dcp_params array");
            return ACLNN_ERR_INNER_NULLPTR;
        }
        dcpParamsArg = dcpParamsLocal;
    }
    auto output = l0op::QuantLightningIndexerV3Metadata(
        cuSeqlensQOptional, cuSeqlensKOptional, sequsedQOptional, sequsedKOptional, cmpResidualKOptional,
        causalSeqlensKvGlobalOptional, numHeadsQ, numHeadsK, headDim, topk, quantMode, batchSize, maxSeqlenQ,
        maxSeqlenK, layoutQOptional, layoutKOptional, maskMode, cmpRatio, candidateTopkBlocks, candidateBlockSize,
        aicCoreNum, aivCoreNum, socVersion.c_str(), dcpParamsArg, metadata, uniqueExecutor.get());
    if (dcpParamsLocal != nullptr) {
        aclDestroyIntArray(dcpParamsLocal);
    }
    CHECK_RET(output != nullptr, ACLNN_ERR_INNER_NULLPTR);
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnQuantLightningIndexerV3Metadata(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                                 aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnQuantLightningIndexerV3Metadata);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
}
