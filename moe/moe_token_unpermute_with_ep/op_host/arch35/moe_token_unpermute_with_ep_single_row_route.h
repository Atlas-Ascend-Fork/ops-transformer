/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MOE_TOKEN_UNPERMUTE_WITH_EP_SINGLE_ROW_ROUTE_H
#define MOE_TOKEN_UNPERMUTE_WITH_EP_SINGLE_ROW_ROUTE_H

#include <cstdint>
#include <set>
#include "op_common/op_host/util/op_const_def.h"
#include "../moe_token_unpermute_with_ep_tiling.h"

namespace optiling {

// 精确计数归约适用范围之外的输入保持原始 tiling key。
inline void RouteSingleRowUnpermuteWithEp(const gert::TilingContext* context, const bool isUnpermute,
                                          MoeTokenUnpermuteWithEpParam& param)
{
    constexpr int64_t singleRowTilingKey = 4;
    constexpr int64_t minTopK = 64;
    constexpr int64_t maxIndex = 2147483647;
    constexpr int64_t halfMaxTopK = 8192;
    constexpr int64_t bf16MaxTopK = 65536;
    if (!isUnpermute || param.input.haveProbs || param.core.tilingKey != 0 || param.input.hiddenSize < 1 ||
        param.input.start < 0 || param.input.start > maxIndex || param.input.end != param.input.start + int64_t{1} ||
        param.input.topK < minTopK) {
        return;
    }
    // 单行归约需要整个 hidden 行能放入一个 UB 切片
    if (param.hiddenTiling.num != 1 || param.hiddenTiling.remain != 0) {
        return;
    }
    const auto* inputDesc = context->GetInputDesc(0);
    if (inputDesc == nullptr) {
        return;
    }
    const auto dtype = inputDesc->GetDataType();
    bool selected = false;
    if (param.input.hiddenSize > 1) {
        // hidden>1：按计数×单行做容差内归约，允许任意 topK
        selected = (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16 || dtype == ge::DT_FLOAT);
    } else {
        // hidden==1：保留原有精确计数范围限制
        selected = (dtype == ge::DT_FLOAT16 && param.input.topK <= halfMaxTopK) ||
                   (dtype == ge::DT_BF16 && param.input.topK <= bf16MaxTopK);
    }
    if (!selected) {
        return;
    }
    auto* const platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return;
    }
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    static const std::set<NpuArch> singleRowArchs = {Ops::Base::DAV_3510, Ops::Base::DAV_9201, Ops::Base::DAV_9202};
    if (singleRowArchs.find(platform.GetCurNpuArch()) != singleRowArchs.end()) {
        param.core.tilingKey = singleRowTilingKey;
    }
}

} // namespace optiling
#endif
