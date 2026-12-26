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
 * \file engram_fetch_grad_tiling.cpp
 * \brief EngramFetchGrad tiling 入口
 */

#include <string>
#include <climits>
#include <cstdint>
#include <algorithm>
#include "mc2_log.h"
#include "graph/utils/type_utils.h"
#include "register/op_def_registry.h"
#include "../../../../common/moe/op_kernel/moe_engram_window.h"
#include "engram_fetch_grad_tiling.h"

using namespace AscendC;
using namespace ge;

namespace Mc2Tiling {

ge::graphStatus EngramFetchGradTiling::DoTiling()
{
    OP_TILING_CHECK(context_ == nullptr,
                    REPORT_PREDEFINED_ERR_MSG(
                        "EZ1008", (std::vector<const char*>{"opName", "reason"}),
                        (std::vector<const char*>{"engram_fetch_grad_tiling", "failed to get tiling context."})),
                    return ge::GRAPH_FAILED);
    const char* nodeName = context_->GetNodeName();
    OP_TILING_CHECK(nodeName == nullptr, OP_LOGE_WITH_INVALID_INPUT("engram_fetch_grad_tiling", "nodeName"),
                    return ge::GRAPH_FAILED);

    // world > ranksPerSupernode 且 commContext 为 rail 布局时走分轨模板，否则走普通模板
    // commContext 为 rail 布局：一维 int32 数组，长度等于 CTX_RAIL_ELEMS
    RailDispatchInfo railInfo;
    OP_TILING_CHECK(DeriveRailDispatchInfo(context_, nodeName, IN_COMM_CONTEXT, IN_SEND_COUNTS, false, "sendCounts",
                                           ATTR_RANKS_PER_SUPERNODE, railInfo) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "derive rail dispatch info failed."), return ge::GRAPH_FAILED);
    if (IsRailAlignedDispatch(railInfo)) {
        // world > ranksPerSupernode（存在跨超节点轨道对端）且 commContext 为 rail 布局（长度 CTX_RAIL_ELEMS）
        OP_LOGI(nodeName, "Enter rail-aligned tiling func, world=%lld, ranksPerSupernode=%lld.", railInfo.railWorld,
                railInfo.ranksPerSupernode);
        return EngramFetchGradRailAlignedTilingFunc(context_);
    }
    OP_TILING_CHECK(CheckRailCtxMismatch(railInfo, nodeName) != ge::GRAPH_SUCCESS,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{nodeName, "rail ctx mismatch."})),
                    return ge::GRAPH_FAILED);

    OP_LOGI(nodeName, "Enter EngramFetchGrad tiling func.");

    EngramFetchGradTilingData* tilingData = context_->GetTilingData<EngramFetchGradTilingData>();
    OP_TILING_CHECK(tilingData == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "tilingData"), return ge::GRAPH_FAILED);

    int64_t numTokens = 0;
    uint32_t rankSize = 0;
    int64_t totalRecv = 0;
    int64_t hiddenDim = 0;
    OP_TILING_CHECK(
        TilingCheckEngramFetchGrad(context_, numTokens, rankSize, totalRecv, hiddenDim) != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(nodeName, "check input/output failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckAttrs(context_) != ge::GRAPH_SUCCESS, OP_LOGE_WITHOUT_REPORT(nodeName, "check attrs failed."),
                    return ge::GRAPH_FAILED);
    // 平台信息异常时在 tiling 阶段拦截：a2a 要求至少 2 个 vector 核
    // (1 个发送 + 1 个接收并发)
    OP_TILING_CHECK(SetPlatformInfo(context_, *tilingData, 2U) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "set platform info failed."), return ge::GRAPH_FAILED);
    auto schedRet = context_->SetScheduleMode(SCHEDULE_MODE_BATCH);
    OP_TILING_CHECK(schedRet != ge::GRAPH_SUCCESS,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{nodeName, "SetScheduleMode(1) failed"})),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        SetTilingData(context_, *tilingData, numTokens, rankSize, totalRecv, hiddenDim) != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(nodeName, "set tiling data failed."), return ge::GRAPH_FAILED);
    SetTilingKey(context_);
    OP_TILING_CHECK(SetWorkSpace(context_, *tilingData) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "set workspace failed."), return ge::GRAPH_FAILED);
    PrintEngramFetchGradTilingData(tilingData, nodeName);
    OP_LOGI(nodeName, "EngramFetchGrad tiling end.");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus EngramFetchGradTilingFunc(gert::TilingContext* context)
{
    EngramFetchGradTiling tiling(context);
    return tiling.DoTiling();
}

IMPL_OP_OPTILING(EngramFetchGrad).Tiling(EngramFetchGradTilingFunc);
} // namespace Mc2Tiling
