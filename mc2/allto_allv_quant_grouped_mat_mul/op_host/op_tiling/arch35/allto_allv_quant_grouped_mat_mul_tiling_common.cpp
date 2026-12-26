/* *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file allto_allv_quant_grouped_mat_mul_tiling_common.cpp
 * \brief
 */

#include "allto_allv_quant_grouped_mat_mul_tiling_common.h"
#include "../../../../common/matmul/utils/matmul_comm_utils.h"
#include <vector>
#include <algorithm>

using namespace ge;
using namespace AscendC;
using namespace Ops::Transformer::OpTiling;

namespace optiling {

constexpr int64_t CCU_MODE_RANK_THRESHOLD = 8;

ge::graphStatus AlltoAllvQuantGmmTilingCommon::GetPlatformInfo()
{
    OP_LOGD(context_->GetNodeName(), "start quant GetPlatformInfo.");
    if (GetCommonPlatformInfo() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckCommonPlatformInfo() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context_->GetNodeName(), "end quant GetPlatformInfo.");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AlltoAllvQuantGmmTilingCommon::GetShapeAttrsInfo()
{
    OP_LOGD(context_->GetNodeName(), "start GetShapeAttrsInfo.");
    if (GetCommonShapeAttrsInfo() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context_->GetNodeName(), "end GetShapeAttrsInfo.");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AlltoAllvQuantGmmTilingCommon::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "start DoOpTiling.");
    if (CheckInputNotNull() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckInputDtype() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckScaleFormatAndDtype() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckQuantMode() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckCommonShapeAttrsInfo() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckScaleShape() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    auto platformInfo = context_->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    context_->SetBlockDim(ascendcPlatform.CalcTschBlockDim(aivCoreNum_, aicCoreNum_, aivCoreNum_));
    context_->SetTilingKey(GetTilingKey());
    OP_TILING_CHECK(SetHcclTiling() != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "set hccl tiling failed!"),
                    return ge::GRAPH_FAILED);
    OP_LOGD(context_->GetNodeName(), "end DoOpTiling.");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AlltoAllvQuantGmmTilingCommon::DoLibApiTiling()
{
    OP_LOGD(context_->GetNodeName(), "start DoLibApiTiling.");
    uint64_t maxMSize = 0;
    uint64_t mSize = 0;
    for (uint64_t expertIdx = 0; expertIdx < e_; expertIdx++) {
        mSize = 0;
        for (uint64_t rankIdx = 0; rankIdx < epWorldSize_; rankIdx++) {
            mSize += recvCounts[rankIdx * e_ + expertIdx];
        }
        maxMSize = std::max(mSize, maxMSize);
    }
    MC2_CHECK_LOG_RET(context_->GetNodeName(), DoGmmTiling(maxMSize));
    OP_LOGD(context_->GetNodeName(), "end DoLibApiTiling.");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AlltoAllvQuantGmmTilingCommon::GetWorkspaceSize()
{
    OP_LOGD(context_->GetNodeName(), "start GetWorkspaceSize.");
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_TILING_CHECK(
        workspaces == nullptr,
        REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                  (std::vector<const char*>{context_->GetNodeName(), "can not get workspace."})),
        return ge::GRAPH_FAILED);
    const uint64_t tensorListSize = 512;
    uint64_t groupListSize = sizeof(int64_t) * e_ * epWorldSize_;
    uint64_t aGroupOffsetTableSize = sizeof(uint64_t) * e_ * epWorldSize_;
    uint64_t xScaleOffsetTableSize = sizeof(uint64_t) * e_ * epWorldSize_;
    uint64_t ttScaleRepeatSize = sizeof(float) * e_ * 2;
    // kernel侧a2av建表scratch(GM，4数组×ep)，512对齐
    const uint64_t rankArraySize = ((4 * epWorldSize_ * sizeof(uint64_t)) + 511) / 512 * 512;
    // APACE sparse group-list entries contain both expert id and token count.
    workspaces[0] = libApiWorkSpaceSize_ + permuteOutSize_ + permuteScaleOutSize_ + 2 * groupListSize +
                    aGroupOffsetTableSize + xScaleOffsetTableSize + tensorListSize + ttScaleRepeatSize + rankArraySize;
    OP_LOGD(context_->GetNodeName(), "end GetWorkspaceSize.");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AlltoAllvQuantGmmTilingCommon::CheckInputNotNull() const
{
    OP_LOGD(context_->GetNodeName(), "start CheckInputNotNull.");
    // gmmX gmmWeight
    OP_TILING_CHECK((context_->GetInputDesc(GMM_X_INDEX) == nullptr),
                    OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "gmmX"), return ge::GRAPH_FAILED);
    // gmmWeight
    OP_TILING_CHECK(context_->GetInputDesc(GMM_WEIGHT_INDEX) == nullptr,
                    OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "gmmWeight"), return ge::GRAPH_FAILED);
    // gmmY
    OP_TILING_CHECK(context_->GetOutputDesc(OUTPUT_GMM_Y_INDEX) == nullptr,
                    OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "gmmY"), return ge::GRAPH_FAILED);
    // permuteOut
    if (permuteOutFlag_) {
        tilingData->isPermuteOut = true;
        OP_TILING_CHECK(context_->GetOutputDesc(OUTPUT_PERMUTE_OUT_INDEX) == nullptr,
                        OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "permuteOut"), return ge::GRAPH_FAILED);
    }
    if (hasSharedExpertFlag_) {
        // mmX mmWeight
        OP_TILING_CHECK((context_->GetOptionalInputDesc(MM_X_INDEX) == nullptr),
                        OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "mmX"), return ge::GRAPH_FAILED);
        // gmmWeight
        OP_TILING_CHECK(context_->GetInputDesc(MM_WEIGHT_INDEX) == nullptr,
                        OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "mmWeight"), return ge::GRAPH_FAILED);
        // mmY
        OP_TILING_CHECK(context_->GetOutputDesc(OUTPUT_MM_Y_INDEX) == nullptr,
                        OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "mmY"), return ge::GRAPH_FAILED);
    }
    OP_LOGD(context_->GetNodeName(), "end CheckInputNotNull.");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AlltoAllvQuantGmmTilingCommon::PostTiling()
{
    OP_LOGD(context_->GetNodeName(), "start PostTiling.");
    tilingData->taskTilingInfo.BSK = bsk_;
    tilingData->taskTilingInfo.BS = bs_;
    tilingData->taskTilingInfo.H1 = h1_;
    tilingData->taskTilingInfo.H2 = h2_;
    tilingData->taskTilingInfo.A = a_;
    tilingData->taskTilingInfo.N1 = n1_;
    tilingData->taskTilingInfo.N2 = n2_;
    tilingData->taskTilingInfo.epWorldSize = epWorldSize_;
    tilingData->taskTilingInfo.e = e_;
    tilingData->taskTilingInfo.ubSize = ubSize_;
    tilingData->taskTilingInfo.aivCoreNum = aivCoreNum_;
    tilingData->taskTilingInfo.aicCoreNum = aicCoreNum_;

    uint32_t packFactor = (gmmXDataType_ == ge::DT_FLOAT4_E2M1) ? MXFP4_PACK_FACTOR : 1U;
    uint32_t expertNum = CalcExpertNum(e_, epWorldSize_, bsk_, n1_, packFactor, IsA6Arch());
    if (CheckCcuCommSizeLimit(expertNum) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    tilingData->taskTilingInfo.expertNum = expertNum;
    tilingData->taskTilingInfo.mainLoopExpertNum = expertNum;
    tilingData->taskTilingInfo.tailLoopExpertNum = (e_ % expertNum == 0) ? 0 : static_cast<uint32_t>(e_ % expertNum);
    tilingData->taskTilingInfo.totalLoopCount = static_cast<uint32_t>((e_ + expertNum - 1) / expertNum);
    tilingData->workspaceInfo.wsDataRecvSize = permuteOutSize_;
    tilingData->workspaceInfo.wsScaleRecvSize = permuteScaleOutSize_;
    tilingData->isNeedMM = hasSharedExpertFlag_;
    for (uint32_t i = 0; i < e_ * epWorldSize_; i++) {
        tilingData->taskTilingInfo.sendCnt[i] = sendCounts[i];
        tilingData->taskTilingInfo.recvCnt[i] = recvCounts[i];
    }
    PrintTaskTilingInfo(tilingData->taskTilingInfo);
    OP_LOGD(context_->GetNodeName(), "end PostTiling.");
    return ge::GRAPH_SUCCESS;
}

void AlltoAllvQuantGmmTilingCommon::PrintGMMQuantTilingData(
    const Mc2GroupedMatmulTilingData::GMMQuantTilingData& data) const
{
    const auto& mm = data.mmTilingData;
    const auto& quantParams = data.gmmQuantParams;
    const auto& gmmArray = data.gmmArray;

    std::stringstream finalSs;
    // MM Tiling 信息
    finalSs << "MM Tiling: M=" << mm.M << ", N=" << mm.N << ", K=" << mm.Ka << ", usedCoreNum=" << mm.usedCoreNum
            << ", baseM=" << mm.baseM << ", baseN=" << mm.baseN << ", baseK=" << mm.baseK
            << ", singleCoreM=" << mm.singleCoreM << ", singleCoreN=" << mm.singleCoreN
            << ", singleCoreK=" << mm.singleCoreK << ", dbL0C=" << mm.dbL0C << ", depthA1=" << mm.depthA1
            << ", depthB1=" << mm.depthB1 << ", stepKa=" << mm.stepKa << ", stepKb=" << mm.stepKb
            << ", stepM=" << mm.stepM << ", stepN=" << mm.stepN << ", iterateOrder=" << mm.iterateOrder;
    // Quant Params 信息
    finalSs << " | Quant Params: groupNum=" << quantParams.groupNum << ", activeType=" << quantParams.activeType
            << ", aQuantMode=" << quantParams.aQuantMode << ", bQuantMode=" << quantParams.bQuantMode
            << ", singleX=" << static_cast<int32_t>(quantParams.singleX)
            << ", singleW=" << static_cast<int32_t>(quantParams.singleW)
            << ", singleY=" << static_cast<int32_t>(quantParams.singleY)
            << ", groupType=" << static_cast<int32_t>(quantParams.groupType)
            << ", groupListType=" << static_cast<int32_t>(quantParams.groupListType)
            << ", hasBias=" << static_cast<int32_t>(quantParams.hasBias) << ", reserved=" << quantParams.reserved;
    // Array 信息
    finalSs << " | Array: mList[0]=" << gmmArray.mList[0] << ", kList[0]=" << gmmArray.kList[0]
            << ", nList[0]=" << gmmArray.nList[0];
    OP_LOGI(context_->GetNodeName(), "AlltoAllvQuantGmmTilingCommon MmTilingParams:\n%s", finalSs.str().c_str());
}

void AlltoAllvQuantGmmTilingCommon::PrintTaskTilingInfo(const MC2KernelTemplate::TaskTilingInfo& taskTilingInfo) const
{
    std::stringstream ss;
    ss << "TaskTilingInfo: ";
    // TaskTilingInfo 信息
    ss << "BSK=" << taskTilingInfo.BSK << ", BS=" << taskTilingInfo.BS << ", H1=" << taskTilingInfo.H1
       << ", H2=" << taskTilingInfo.H2 << ", A=" << taskTilingInfo.A << ", N1=" << taskTilingInfo.N1
       << ", N2=" << taskTilingInfo.N2;
    ss << ", epWorldSize=" << taskTilingInfo.epWorldSize << ", e=" << taskTilingInfo.e;
    ss << ", mainLoopExpertNum=" << taskTilingInfo.mainLoopExpertNum
       << ", tailLoopExpertNum=" << taskTilingInfo.tailLoopExpertNum
       << ", totalLoopCount=" << taskTilingInfo.totalLoopCount;
    // SendCounts 信息
    ss << "\nSendCounts: ";
    for (int i = 0; i < e_ * epWorldSize_; i++) {
        if (i != 0) {
            ss << " ,";
        }
        ss << taskTilingInfo.sendCnt[i];
    }
    // RecvCounts 信息
    ss << "\nRecvCounts: ";
    for (int i = 0; i < e_ * epWorldSize_; i++) {
        if (i != 0) {
            ss << " ,";
        }
        ss << taskTilingInfo.recvCnt[i];
    }
    OP_LOGI(context_->GetNodeName(), "%s", ss.str().c_str());
}

ge::graphStatus AlltoAllvQuantGmmTilingCommon::QuantGetAndConvertCommMode(gert::TilingContext* context,
                                                                          uint8_t& commMode) const
{
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_TILING_CHECK(attrs == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "attrs"),
                    return ge::GRAPH_FAILED);
    const char* commModeStr = attrs->GetAttrPointer<char>(ATTR_COMM_MODE);
    OP_TILING_CHECK(commModeStr == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "comm_mode"),
                    return ge::GRAPH_FAILED);
    const size_t maxLength = 7UL;
    if (strncmp(commModeStr, "ai_cpu", maxLength) == 0) {
        commMode = Mc2Comm::COMM_MODE_AICPU;
    } else if (strncmp(commModeStr, "ccu", maxLength) == 0) {
        commMode = Mc2Comm::COMM_MODE_CCU;
    } else {
        OP_LOGD(context->GetNodeName(), "Currently, commMode only support 'ccu', 'ai_cpu', but got %s.", commModeStr);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

bool AlltoAllvQuantGmmTilingCommon::IsCcuCommEngine() const
{
    uint8_t commMode = 0;
    if (QuantGetAndConvertCommMode(context_, commMode) != ge::GRAPH_SUCCESS) {
        return false;
    }
    return commMode == Mc2Comm::COMM_MODE_CCU;
}

ge::graphStatus AlltoAllvQuantGmmTilingCommon::CheckCcuCommSizeLimit(uint32_t expertNum)
{
    if (!IsCcuCommEngine()) {
        return ge::GRAPH_SUCCESS;
    }
    if (CheckCcuCommTotalLoopCount(expertNum) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t xRowBytes = CalcCcuRowBytes();
    if (CheckCcuSingleCommBytes(expertNum, xRowBytes) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckCcuTotalCommBytes(xRowBytes) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// ① CCU 总轮数上限：totalLoopCount = CeilDiv(e, expertNum) ≤ 8（最便宜，先拦）
ge::graphStatus AlltoAllvQuantGmmTilingCommon::CheckCcuCommTotalLoopCount(uint32_t expertNum)
{
    const uint64_t totalLoopCount = (e_ + expertNum - 1) / expertNum;
    if (totalLoopCount > A2AV_GMM_CCU_TARGET_COMM_ROUNDS) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context_->GetNodeName(), "e",
            "totalLoopCount=" + std::to_string(totalLoopCount) + " (limit " +
                std::to_string(A2AV_GMM_CCU_TARGET_COMM_ROUNDS) + ")",
            "under the CCU engine the total communication rounds must not exceed 8. Reduce the number of experts (e) "
            "or use the ai_cpu comm mode.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// 通信的是输入 gmmX，行宽 = H1；fp4 打包为 uint8（2 元素/字节），其余按 dtype 字节数
uint64_t AlltoAllvQuantGmmTilingCommon::CalcCcuRowBytes() const
{
    if (gmmXDataType_ == ge::DT_FLOAT4_E2M1) {
        return (h1_ + 1UL) / 2UL;
    }
    return h1_ * mc2tiling::GetDataTypeSize(context_->GetNodeName(), gmmXDataType_);
}

// ② 单次(卡对卡)通信量校验：逐轮、逐 peer 取最大值，任一个 peer 超过 256MB 即拦截（覆盖不均分场景）
ge::graphStatus AlltoAllvQuantGmmTilingCommon::CheckCcuSingleCommBytes(uint32_t expertNum, uint64_t xRowBytes)
{
    // 逐 peer（目标卡）维护按专家序号累加的行数前缀和，供按批切片计算每个 peer 的单次通信量
    std::vector<std::vector<uint64_t>> sendRowPrefix(epWorldSize_, std::vector<uint64_t>(e_ + 1, 0));
    std::vector<std::vector<uint64_t>> recvRowPrefix(epWorldSize_, std::vector<uint64_t>(e_ + 1, 0));
    for (uint64_t peerIdx = 0; peerIdx < epWorldSize_; peerIdx++) {
        for (uint64_t expertIdx = 0; expertIdx < e_; expertIdx++) {
            sendRowPrefix[peerIdx][expertIdx + 1] =
                sendRowPrefix[peerIdx][expertIdx] + static_cast<uint64_t>(sendCounts[peerIdx * e_ + expertIdx]);
            recvRowPrefix[peerIdx][expertIdx + 1] =
                recvRowPrefix[peerIdx][expertIdx] + static_cast<uint64_t>(recvCounts[peerIdx * e_ + expertIdx]);
        }
    }
    uint64_t maxPeerSendBytes = 0;
    uint64_t maxPeerRecvBytes = 0;
    for (uint64_t start = 0; start < e_; start += expertNum) {
        const uint64_t end = std::min(start + expertNum, e_);
        for (uint64_t peerIdx = 0; peerIdx < epWorldSize_; peerIdx++) {
            maxPeerSendBytes =
                std::max(maxPeerSendBytes, (sendRowPrefix[peerIdx][end] - sendRowPrefix[peerIdx][start]) * xRowBytes);
            maxPeerRecvBytes =
                std::max(maxPeerRecvBytes, (recvRowPrefix[peerIdx][end] - recvRowPrefix[peerIdx][start]) * xRowBytes);
        }
    }
    if (maxPeerSendBytes > A2AV_GMM_CCU_SINGLE_COMM_BYTES_LIMIT ||
        maxPeerRecvBytes > A2AV_GMM_CCU_SINGLE_COMM_BYTES_LIMIT) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context_->GetNodeName(), "send_counts, recv_counts",
            "maxPeerSendBytes=" + std::to_string(maxPeerSendBytes) + ", maxPeerRecvBytes=" +
                std::to_string(maxPeerRecvBytes) + " (limit 268435456 bytes = 256MB), H1=" + std::to_string(h1_),
            "under the CCU engine the per-peer send or recv volume of a single round exceeds 256MB. "
            "Reduce the token counts or H1, or use the ai_cpu comm mode.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// ③ 总数据量校验：本卡全程(所有 peer、所有轮)收发总量 ≤ 8 × 256MB
ge::graphStatus AlltoAllvQuantGmmTilingCommon::CheckCcuTotalCommBytes(uint64_t xRowBytes)
{
    const uint64_t totalBytesLimit =
        static_cast<uint64_t>(A2AV_GMM_CCU_TARGET_COMM_ROUNDS) * A2AV_GMM_CCU_SINGLE_COMM_BYTES_LIMIT;
    const uint64_t totalSendBytes = bsk_ * xRowBytes;
    const uint64_t totalRecvBytes = a_ * xRowBytes;
    if (totalSendBytes > totalBytesLimit || totalRecvBytes > totalBytesLimit) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context_->GetNodeName(), "send_counts, recv_counts",
            "totalSendBytes=" + std::to_string(totalSendBytes) + ", totalRecvBytes=" + std::to_string(totalRecvBytes) +
                " (limit " + std::to_string(totalBytesLimit) + " bytes = 8*256MB)",
            "under the CCU engine the total per-card send or recv volume exceeds 8*256MB. "
            "Reduce the token counts or H1, or use the ai_cpu comm mode.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AlltoAllvQuantGmmTilingCommon::SetHcclTiling() const
{
    uint32_t alltoAllvCmd = 8U;
    std::string alltoAllvConfig = "AlltoAll=level0:fullmesh;level1:pairwise";

    const uint32_t alltoAllvReduceType = 0u;
    mc2tiling::HcclDataType alltoallvHcclDataType = mc2tiling::HcclDataType::HCCL_DATA_TYPE_RESERVED;
    // MXFP4 is packed as an unsigned byte stream.
    if (gmmXDataType_ == ge::DataType::DT_FLOAT4_E2M1) {
        alltoallvHcclDataType = mc2tiling::HcclDataType::HCCL_DATA_TYPE_UINT8;
    } else {
        alltoallvHcclDataType = mc2tiling::ConvertGeTypeToHcclType(context_->GetNodeName(), gmmXDataType_);
    }
    OP_TILING_CHECK(alltoallvHcclDataType == mc2tiling::HcclDataType::HCCL_DATA_TYPE_RESERVED,
                    OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "gmmXDataType",
                                              Ops::Base::ToString(gmmXDataType_).c_str(), "supported HCCL data types"),
                    return ge::GRAPH_FAILED);
    uint8_t alltoAllvDataType = static_cast<uint8_t>(alltoallvHcclDataType);

    Mc2CcTilingConfig hcclCcTilingConfig(group_, alltoAllvCmd, alltoAllvConfig, alltoAllvReduceType, alltoAllvDataType,
                                         alltoAllvDataType);
    uint8_t commMode = 0;
    if (QuantGetAndConvertCommMode(context_, commMode) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (commMode == Mc2Comm::COMM_MODE_AICPU) {
        hcclCcTilingConfig.SetCommEngine(Mc2Comm::ENGINE_AICPU);
    } else if (commMode == Mc2Comm::COMM_MODE_CCU) {
        hcclCcTilingConfig.SetCommEngine(Mc2Comm::ENGINE_CCU_SCHED);
        OP_TILING_CHECK(
            !CheckCcuFullmesh1DTopoAndForceAlgo(context_, group_, Mc2Comm::ENGINE_CCU_SCHED, alltoAllvConfig,
                                                hcclCcTilingConfig),
            REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                      (std::vector<const char*>{context_->GetNodeName(),
                                                                "Tiling check comm topo and force algo name failed."})),
            return ge::GRAPH_FAILED);
    }
    OP_TILING_CHECK(hcclCcTilingConfig.GetTiling(tilingData->hcclA2avTilingInfo.hcclInitTiling) != 0,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        context_->GetNodeName(), "hcclTiling", "invalid",
                        "mc2CcTilingConfig mc2tiling GetTiling hcclA2avTilingInfo.hcclInitTiling failed"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(hcclCcTilingConfig.GetTiling(tilingData->hcclA2avTilingInfo.a2avCcTiling) != 0,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        context_->GetNodeName(), "hcclTiling", "invalid",
                        "mc2CcTilingConfig mc2tiling GetTiling hcclA2avTilingInfo.a2avCcTiling failed"),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling
