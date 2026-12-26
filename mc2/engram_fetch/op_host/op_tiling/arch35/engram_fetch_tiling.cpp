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
 * \file engram_fetch_tiling.cpp
 * \brief EngramFetch tiling 入口
 */

#include <string>
#include <climits>
#include <cstdint>
#include <algorithm>
#include "mc2_log.h"
#include "../../../../common/moe/op_kernel/moe_engram_window.h"
#include "graph/utils/type_utils.h"
#include "register/op_def_registry.h"
#include "engram_fetch_tiling.h"

using namespace AscendC;
using namespace ge;

namespace Mc2Tiling {

void EngramFetchTiling::ParseEngramFetchAttrs(const gert::TilingContext* context, bool& isTraining, int64_t& hybridMode)
{
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        auto withGradPtr = attrs->GetAttrPointer<int64_t>(ATTR_WITH_GRAD);
        if (withGradPtr != nullptr && *withGradPtr != 0) {
            isTraining = true;
        }
        auto hybridModePtr = attrs->GetAttrPointer<int64_t>(ATTR_HYBRID_MODE);
        if (hybridModePtr != nullptr) {
            hybridMode = *hybridModePtr;
        }
    }
}

ge::graphStatus EngramFetchTiling::ResolveEngramFetchRailAligned(const gert::TilingContext* context, bool isTraining,
                                                                 bool& railAligned)
{
    if (!isTraining) {
        return ge::GRAPH_SUCCESS;
    }
    const char* nodeName = context->GetNodeName();
    RailDispatchInfo railInfo;
    OP_TILING_CHECK(DeriveRailDispatchInfo(context, nodeName, IN_COMM_CONTEXT, OUT_SEND_COUNTS, true, "sendCountsOut",
                                           ATTR_RANKS_PER_SUPERNODE, railInfo) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "derive rail dispatch info failed."), return ge::GRAPH_FAILED);
    if (IsRailAlignedDispatch(railInfo)) {
        // world > ranksPerSupernode（有跨超节点对端）且 commContext 为 rail 布局时走分轨模板
        OP_LOGI(nodeName, "Enter rail-aligned tiling func, world=%lld, ranksPerSupernode=%lld.", railInfo.railWorld,
                railInfo.ranksPerSupernode);
        railAligned = true;
        return ge::GRAPH_SUCCESS;
    }
    OP_TILING_CHECK(CheckRailCtxMismatch(railInfo, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail ctx mismatch."), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::DoTiling()
{
    const char* nodeName = (context_ != nullptr) ? context_->GetNodeName() : "engram_fetch";
    OP_TILING_CHECK(context_ == nullptr,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{nodeName, "failed to get tiling context."})),
                    return ge::GRAPH_FAILED);
    // nodeName 为空时不能传给日志宏（宏内用空指针构造 std::string 是未定义行为），
    // 改用入口函数名
    OP_TILING_CHECK(nodeName == nullptr, OP_LOGE_WITH_INVALID_INPUT("engram_fetch_tiling", "nodeName"),
                    return ge::GRAPH_FAILED);

    OP_LOGI(nodeName, "Enter tiling check func.");

    EngramFetchTilingData* tilingData = context_->GetTilingData<EngramFetchTilingData>();
    OP_TILING_CHECK(tilingData == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "tilingData"), return ge::GRAPH_FAILED);

    bool isTraining = false;
    int64_t hybridMode = 0;
    ParseEngramFetchAttrs(context_, isTraining, hybridMode);
    OP_TILING_CHECK(hybridMode != 0 && hybridMode != RAIL_MODE_ALIGNED,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(nodeName, "hybrid_mode", std::to_string(hybridMode).c_str(),
                                                          "supported values: 0 (disabled) or 1 (rail-aligned)"),
                    return ge::GRAPH_FAILED);

    bool railAligned = false;
    OP_TILING_CHECK(ResolveEngramFetchRailAligned(context_, isTraining, railAligned) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "ResolveEngramFetchRailAligned failed."), return ge::GRAPH_FAILED);
    if (railAligned) {
        return EngramFetchRailAlignedTilingFunc(context_);
    }

    int64_t numTokens = 0;
    OP_TILING_CHECK(CheckEngramFetchTensorsAndAttrs(context_, isTraining, numTokens) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckEngramFetchTensorsAndAttrs failed."),
                    return ge::GRAPH_FAILED);

    // 3. platform info
    OP_TILING_CHECK(SetPlatformInfo(context_, *tilingData, isTraining) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "set platform info failed."), return ge::GRAPH_FAILED);

    if (isTraining) {
        auto schedRet = context_->SetScheduleMode(1);
        OP_TILING_CHECK(schedRet != ge::GRAPH_SUCCESS,
                        REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                                  (std::vector<const char*>{nodeName, "SetScheduleMode(1) failed"})),
                        return ge::GRAPH_FAILED);
    }

    // 4. set tiling data
    OP_TILING_CHECK(SetTilingData(context_, *tilingData, numTokens, isTraining) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "set tiling data failed."), return ge::GRAPH_FAILED);

    // 5. set tiling key
    SetTilingKey(context_, isTraining, hybridMode);

    // 6. set workspace
    OP_TILING_CHECK(SetWorkSpace(context_, *tilingData, isTraining) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "set workspace failed."), return ge::GRAPH_FAILED);

    // 7. print info
    PrintEngramFetchTilingData(tilingData, nodeName);
    OP_LOGI(nodeName, "EngramFetch tiling end. (isTraining=%d)", isTraining);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus EngramFetchTilingFunc(gert::TilingContext* context)
{
    EngramFetchTiling tiling(context);
    return tiling.DoTiling();
}

IMPL_OP_OPTILING(EngramFetch).Tiling(EngramFetchTilingFunc);
} // namespace Mc2Tiling
