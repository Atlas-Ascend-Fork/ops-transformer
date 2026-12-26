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
 * \file tt_quant_grouped_mat_mul_allto_allv_tiling.cpp
 * \brief
 */

#include "common/utils/mc2_op.h"
#include "mc2_log.h"
#include "tt_quant_grouped_mat_mul_allto_allv_tiling.h"
#include "../quant_grouped_mat_mul_allto_allv_tiling_adapter.h"
#include "op_host/op_tiling/mc2_tiling_utils.h"
#include <tiling/tiling_api.h>
#include "../../../../common/matmul/utils/matmul_comm_utils.h"
#include <numeric>

using namespace Mc2Log;
using namespace AscendC;
using namespace Mc2Tiling;
using namespace Mc2Tiling::Mc2GroupedMatmul;

namespace Mc2Tiling {

bool TTQuantGroupedMatmulAllToAllvTiling::IsCapable()
{
    QuantModePair mode = GetQuantMode(context_, opName_);
    OP_TILING_CHECK(mode == QUANT_PAIR_ERROR,
                    OP_LOGE_FOR_INVALID_VALUE(opName_, "quantMode", "QUANT_PAIR_ERROR", "valid quant mode"),
                    return false);
    if (mode == QUANT_PAIR_TT) {
        OP_LOGI(opName_, "TTQuantGroupedMatmulAllToAllvTiling TT mode capable.");
        return true;
    }
    OP_LOGI(opName_, "Skip TTQuantGroupedMatmulAllToAllvTiling TT.");
    return false;
}

ge::graphStatus TTQuantGroupedMatmulAllToAllvTiling::GetWorkspaceSize()
{
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_TILING_CHECK(workspaces == nullptr,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{opName_, "get workspace failed"})),
                    return ge::GRAPH_FAILED);
    workspaces[0] = workSpaceSize_;
    OP_LOGD(opName_, "Workspaces[0] size=%zu", workspaces[0]);

    return ge::GRAPH_SUCCESS;
}

uint64_t TTQuantGroupedMatmulAllToAllvTiling::GetTilingKey() const
{
    // 框架在各校验阶段全部成功后调用本接口，返回值直接 SetTilingKey 且不做错误检查，
    // 原 return GRAPH_FAILED(-1) 会被当作合法 tiling key 使用；comm_mode 统一经
    // GetCommModeOrDefault 取值（入口缓存优先，失败按引擎默认 ai_cpu 兜底）
    const uint8_t commMode = GetCommModeOrDefault();
    // TT 量化实例恒走原通路（MIX_AIC_1_2，AIC 计算 + AIV 通信）
    const uint64_t tilingKey = GET_TPL_TILING_KEY(localParams_.hasSharedMm, localParams_.isGmmWeightTrans,
                                                  localParams_.isMmWeightTrans, commMode, false);
    OP_LOGD(opName_, "GET_TPL_TILING_KEY: [%d,%d,%d,%d], TilingKey is [%lu].", localParams_.hasSharedMm,
            localParams_.isGmmWeightTrans, localParams_.isMmWeightTrans, commMode, tilingKey);
    return tilingKey;
}

// 注册tiling类
REGISTER_OPS_TILING_TEMPLATE(QuantGroupedMatMulAlltoAllv, TTQuantGroupedMatmulAllToAllvTiling, 0);

} // namespace Mc2Tiling
