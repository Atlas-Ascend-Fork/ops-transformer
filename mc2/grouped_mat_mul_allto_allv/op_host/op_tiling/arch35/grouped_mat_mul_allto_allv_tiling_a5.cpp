/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file grouped_mat_mul_allto_allv_tiling_a5.cpp
 */

#include "grouped_mat_mul_allto_allv_tiling_a5.h"
#include "op_mc2.h"
#include "op_host/tiling_templates_registry.h"
#include "mc2_log.h"
#include "mc2_common_log.h"
#include "../../../../common/op_kernel/apace/tiling/grouped_matmul_tiling/gmm_no_quant_tiling.h"
#include <algorithm>
#include <limits>
#include <exception>

using namespace Mc2Log;
using namespace AscendC;
using namespace ge;
using namespace Ops::Transformer::OpTiling;

namespace optiling {
bool GroupedMatmulAllToAllvApaceTiling::IsCapable()
{
    return (npuArch_ == Ops::Base::DAV_3510) || (npuArch_ == Ops::Base::DAV_9201) || (npuArch_ == Ops::Base::DAV_9202);
}

bool GroupedMatmulAllToAllvApaceTiling::CheckApaceImplCapable() const
{
    return ((npuArch_ == Ops::Base::DAV_3510) || (npuArch_ == Ops::Base::DAV_9201) ||
            (npuArch_ == Ops::Base::DAV_9202)) &&
           ((localParams_.gmmXDtype == ge::DT_FLOAT16) || (localParams_.gmmXDtype == ge::DT_BF16)) &&
           (localParams_.epWorldSize > 0) && (localParams_.ep > 0) &&
           ((localParams_.ep * localParams_.epWorldSize) <= MC2KernelTemplate::MAX_EXPERT_SIZE);
}

uint64_t GroupedMatmulAllToAllvApaceTiling::GetTilingKey() const
{
    uint8_t commMode = 0;
    if (GetAndConvertCommMode(context_, commMode) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t tilingKey = GET_TPL_TILING_KEY(localParams_.hasSharedMm, localParams_.isGmmWeightTrans,
                                                  localParams_.isMmWeightTrans, commMode, usingApaceImpl_);
    OP_LOGI(opName_, "ApaceNonQuantPath selected: usingApace=%d tilingKey=%lu", usingApaceImpl_, tilingKey);
    return tilingKey;
}

ge::graphStatus GroupedMatmulAllToAllvApaceTiling::DoApaceGmmTiling(uint32_t groups, uint64_t m, uint64_t n, uint64_t k,
                                                                    ge::DataType dtype, GroupedTilingData& out)
{
    OP_TILING_CHECK((dtype != ge::DT_FLOAT16) && (dtype != ge::DT_BF16),
                    OP_LOGE(opName_, "APACE nonquant GMM requires FP16/BF16"), return ge::GRAPH_FAILED);
    // Empty local batches still communicate; only their computation is skipped.
    // The generator requires a positive maxM, so use a one-row placeholder tile.
    try {
        if (dtype == ge::DT_BF16) {
            GroupedNoQuantMatmulTiling<GmmNoQuantDType::DT_BFLOAT16, GmmNoQuantDType::DT_BFLOAT16> gmm;
            gmm.SetPlatformInfoPtr(context_->GetPlatformInfo());
            gmm.GetTilingData(opName_, groups, std::max<uint64_t>(m, 1), n, k, false, out);
        } else {
            GroupedNoQuantMatmulTiling<GmmNoQuantDType::DT_FLOAT16, GmmNoQuantDType::DT_FLOAT16> gmm;
            gmm.SetPlatformInfoPtr(context_->GetPlatformInfo());
            gmm.GetTilingData(opName_, groups, std::max<uint64_t>(m, 1), n, k, false, out);
        }
    } catch (const std::exception& error) {
        OP_LOGE(opName_, "APACE GMM tiling failed: %s", error.what());
        return ge::GRAPH_FAILED;
    }
    OP_TILING_CHECK((out.baseM == 0) || (out.baseN == 0) || (out.baseK == 0) || (out.kAL1 == 0) || (out.kBL1 == 0) ||
                        (out.dbL0C == 0) || (out.usedCoreNum == 0) || (out.usedCoreNum > localParams_.aicCoreNum),
                    OP_LOGE(opName_,
                            "Invalid APACE grouped-matmul tile: baseM=%u baseN=%u baseK=%u kAL1=%u "
                            "kBL1=%u dbL0C=%u usedCoreNum=%u; expected all fields > 0 and usedCoreNum <= "
                            "aicCoreNum=%lu",
                            out.baseM, out.baseN, out.baseK, out.kAL1, out.kBL1, static_cast<unsigned>(out.dbL0C),
                            out.usedCoreNum, localParams_.aicCoreNum),
                    return ge::GRAPH_FAILED);
    // Basic MMAD has one K window. Both Host resource checks and Device use
    // the smaller A/B window rounded to a whole baseK tile (including K tails).
    const uint64_t effectiveK =
        mc2tiling::AlignUp(std::min<uint64_t>(out.kAL1, out.kBL1), static_cast<uint64_t>(out.baseK));
    platform_ascendc::PlatformAscendC platform(context_->GetPlatformInfo());
    uint64_t l1 = 0;
    uint64_t l0a = 0;
    uint64_t l0b = 0;
    uint64_t l0c = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, l0a);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, l0b);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0c);
    const uint64_t aL0 = (static_cast<uint64_t>(out.baseM) * out.baseK) * sizeof(uint16_t);
    const uint64_t bL0 = (static_cast<uint64_t>(out.baseN) * out.baseK) * sizeof(uint16_t);
    const uint64_t abL1 = ((static_cast<uint64_t>(out.baseM) + out.baseN) * effectiveK) * sizeof(uint16_t);
    const uint64_t cL0 = (static_cast<uint64_t>(out.baseM) * out.baseN) * sizeof(float);
    const uint64_t requiredL1 = abL1 * 2;
    const uint64_t requiredL0A = aL0 * 2;
    const uint64_t requiredL0B = bL0 * 2;
    const uint64_t requiredL0C = cL0 * out.dbL0C;
    OP_TILING_CHECK(
        (requiredL1 > l1) || (requiredL0A > l0a) || (requiredL0B > l0b) || (requiredL0C > l0c),
        OP_LOGE(opName_,
                "APACE GMM tile exceeds platform capacity: "
                "L1 requiredBytes=%lu availableBytes=%lu%s; "
                "L0A requiredBytes=%lu availableBytes=%lu%s; "
                "L0B requiredBytes=%lu availableBytes=%lu%s; "
                "L0C requiredBytes=%lu availableBytes=%lu%s",
                requiredL1, l1, requiredL1 > l1 ? " (exceeded)" : "", requiredL0A, l0a,
                requiredL0A > l0a ? " (exceeded)" : "", requiredL0B, l0b, requiredL0B > l0b ? " (exceeded)" : "",
                requiredL0C, l0c, requiredL0C > l0c ? " (exceeded)" : ""),
        return ge::GRAPH_FAILED);
    OP_LOGD(opName_, "APACE GMM: groups=%u maxM=%u N=%u K=%u base=(%u,%u,%u) K_L1=(%u,%u) cores=%u", out.groupNum,
            out.m, out.n, out.k, out.baseM, out.baseN, out.baseK, out.kAL1, out.kBL1, out.usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupedMatmulAllToAllvApaceTiling::DoOpTiling()
{
    apaceTilingData_ = {};
    localTilingData_ = {};
    usingApaceImpl_ = false;
    const auto inputStatus = CheckAndSetInputOutputInfo();
    if (inputStatus != ge::GRAPH_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(opName_, "CheckAndSetInputOutputInfo failed, status=%d", static_cast<int>(inputStatus));
        return ge::FAILED;
    }
    const auto commModeStatus = ResolveCommMode(resolvedCommMode_);
    if (commModeStatus != ge::GRAPH_SUCCESS) {
        return commModeStatus;
    }
    commModeResolved_ = true;
    const auto commonInfoStatus = SetTilingCommonInfo();
    if (commonInfoStatus != ge::GRAPH_SUCCESS) {
        return commonInfoStatus;
    }
    usingApaceImpl_ = CheckApaceImplCapable();
    if (!usingApaceImpl_) {
        return GroupedMatmulAllToAllvTiling::DoOpTiling();
    }
    auto& task = localTilingData_.taskTilingInfo;
    task.aicCoreNum = localParams_.aicCoreNum;
    const uint32_t maxBatchCount =
        IsCcuCommEngine() ? Mc2Tiling::GMM_A2AV_CCU_TARGET_COMM_ROUNDS : Mc2Tiling::GMM_A2AV_DEFAULT_TARGET_COMM_ROUNDS;
    OP_TILING_CHECK(
        (task.totalLoopCount == 0U) || (task.totalLoopCount > maxBatchCount),
        OP_LOGE(opName_, "Invalid APACE batch count %u, expected 1 to %u", task.totalLoopCount, maxBatchCount),
        return ge::GRAPH_FAILED);
    uint64_t maxExpertTokens = 0;
    for (uint64_t expert = 0; expert < task.e; ++expert) {
        uint64_t tokens = 0;
        for (uint64_t rank = 0; rank < task.epWorldSize; ++rank) {
            const uint64_t index = (rank * task.e) + expert;
            OP_TILING_CHECK((task.sendCnt[index] < 0) || (task.recvCnt[index] < 0),
                            OP_LOGE(opName_, "Counts exceed the serialized int32 range"), return ge::GRAPH_FAILED);
            tokens += static_cast<uint64_t>(task.sendCnt[index]);
        }
        maxExpertTokens = std::max(maxExpertTokens, tokens);
    }
    const uint32_t routeGroups = static_cast<uint32_t>(task.expertNum * task.epWorldSize);
    const auto routedGmmStatus = DoApaceGmmTiling(routeGroups, maxExpertTokens, task.N1, task.H1,
                                                  localParams_.gmmXDtype, apaceTilingData_.apaceGmmTiling);
    if (routedGmmStatus != ge::GRAPH_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(opName_, "DoApaceGmmTiling failed for routed GMM, status=%d",
                               static_cast<int>(routedGmmStatus));
        return ge::FAILED;
    }
    if (localParams_.hasSharedMm) {
        const auto sharedMmStatus = DoApaceGmmTiling(1U, task.BS, task.N2, task.H2, localParams_.mmXDtype,
                                                     apaceTilingData_.apaceSharedGmmTiling);
        if (sharedMmStatus != ge::GRAPH_SUCCESS) {
            OP_LOGE_WITHOUT_REPORT(opName_, "DoApaceGmmTiling failed for shared MM, status=%d",
                                   static_cast<int>(sharedMmStatus));
            return ge::FAILED;
        }
    }
    MC2_CHECK_LOG_RET(opName_, SetHcclTiling());
    MC2_CHECK_LOG_RET(opName_, SetGmmA2avWorkspaceInfo());
    OP_LOGI(opName_,
            "Nonquant APACE AIC-only: arch=%d batches=%u aic=%lu sendBytes=%lu tableBytes=%lu "
            "routed GMM host weightNoL2Cache=%u",
            static_cast<int32_t>(npuArch_), task.totalLoopCount, task.aicCoreNum,
            localTilingData_.workspaceInfo.wsGmmOutputSize, localTilingData_.workspaceInfo.wsGmmComputeWorkspaceSize,
            static_cast<unsigned>(apaceTilingData_.apaceGmmTiling.weightNoL2Cache));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupedMatmulAllToAllvApaceTiling::SetGmmA2avWorkspaceInfo()
{
    if (!usingApaceImpl_) {
        return GroupedMatmulAllToAllvTiling::SetGmmA2avWorkspaceInfo();
    }
    constexpr uint64_t alignmentBytes = 512;
    const auto& task = localTilingData_.taskTilingInfo;
    const uint64_t maxSize = std::numeric_limits<uint64_t>::max();
    OP_TILING_CHECK((task.N1 == 0) || (task.N1 > ((maxSize - alignmentBytes) / sizeof(uint16_t))) ||
                        (task.A > ((maxSize - alignmentBytes) / (task.N1 * sizeof(uint16_t)))),
                    OP_LOGE(opName_, "APACE send workspace size overflows"), return ge::GRAPH_FAILED);
    auto& workspace = localTilingData_.workspaceInfo;
    workspace.wsGmmOutputSize = mc2tiling::AlignUp((task.A * task.N1) * sizeof(uint16_t), alignmentBytes);
    const uint64_t groups = task.e * task.epWorldSize;
    const uint64_t tableEntries =
        (groups * Apace::GMM_A2AV_ROUTED_GROUP_TABLE_COUNT) + Apace::GMM_A2AV_SHARED_GROUP_LIST_ENTRIES;
    workspace.wsGmmComputeWorkspaceSize = mc2tiling::AlignUp(tableEntries * sizeof(uint64_t), alignmentBytes);
    workspace.wsSharedGmmComputeWorkspaceSize = 0;
    OP_TILING_CHECK(
        (workspace.wsGmmComputeWorkspaceSize > (maxSize - libApiWorkSpaceSize_)) ||
            (workspace.wsGmmOutputSize > ((maxSize - workspace.wsGmmComputeWorkspaceSize) - libApiWorkSpaceSize_)),
        OP_LOGE(opName_, "APACE total workspace size overflows"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupedMatmulAllToAllvApaceTiling::PostTiling()
{
    if (!usingApaceImpl_) {
        return GroupedMatmulAllToAllvTiling::PostTiling();
    }
    apaceTilingData_.legacyTiling = localTilingData_;
    auto* raw = context_->GetRawTilingData();
    OP_TILING_CHECK(
        raw == nullptr,
        OP_LOGE(opName_, "Missing APACE raw tiling buffer: raw=null requiredBytes=%zu", sizeof(apaceTilingData_)),
        return ge::GRAPH_FAILED);
    const size_t capacity = raw->GetCapacity();
    OP_TILING_CHECK(capacity < sizeof(apaceTilingData_),
                    OP_LOGE(opName_, "Insufficient APACE tiling capacity: requiredBytes=%zu availableBytes=%zu",
                            sizeof(apaceTilingData_), capacity),
                    return ge::GRAPH_FAILED);
    auto* out = context_->GetTilingData<Apace::GroupedMatmulAlltoAllvTilingData>();
    OP_TILING_CHECK((out == nullptr), OP_LOGE(opName_, "Missing APACE tiling storage"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK((memcpy_s(out, capacity, &apaceTilingData_, sizeof(apaceTilingData_)) != EOK),
                    OP_LOGE(opName_, "Failed to copy APACE tiling"), return ge::GRAPH_FAILED);
    context_->SetBlockDim(localParams_.aicCoreNum);
    raw->SetDataSize(sizeof(apaceTilingData_));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupedMatmulAllToAllvApaceTiling::GetWorkspaceSize()
{
    if (!usingApaceImpl_) {
        return GroupedMatmulAllToAllvTiling::GetWorkspaceSize();
    }
    auto* sizes = context_->GetWorkspaceSizes(1);
    OP_TILING_CHECK((sizes == nullptr), OP_LOGE(opName_, "Missing workspace storage"), return ge::GRAPH_FAILED);
    const auto& workspace = localTilingData_.workspaceInfo;
    sizes[0] = ((workspace.wsGmmOutputSize + workspace.wsGmmComputeWorkspaceSize) +
                workspace.wsSharedGmmComputeWorkspaceSize) +
               libApiWorkSpaceSize_;
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(GroupedMatMulAlltoAllv, GroupedMatmulAllToAllvApaceTiling, 0);
} // namespace optiling
