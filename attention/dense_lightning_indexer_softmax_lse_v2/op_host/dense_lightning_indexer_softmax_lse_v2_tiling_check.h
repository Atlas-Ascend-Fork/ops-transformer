/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef DENSE_LIGHTNING_INDEXER_SOFTMAX_LSE_V2_TILING_CHECK_H_
#define DENSE_LIGHTNING_INDEXER_SOFTMAX_LSE_V2_TILING_CHECK_H_

#include <cstdint>
#include <string>
#include <vector>
#include "exe_graph/runtime/tiling_context.h"
#include "log/log.h"

namespace optiling {
namespace DenseLILseV2 {
inline ge::graphStatus ReportTilingContextError(const char* opName, const std::string& detail)
{
    const std::string reason =
        "DenseLightningIndexerSoftmaxLseV2TilingFunc (rc=" + std::to_string(ge::GRAPH_PARAM_INVALID) + "): " + detail;
    OP_LOGE_WITHOUT_REPORT(opName, "%s", reason.c_str());
    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                              (std::vector<const char*>{opName, reason.c_str()}));
    return ge::GRAPH_PARAM_INVALID;
}

inline ge::graphStatus CheckCoreCounts(const char* opName, uint32_t aicNum, uint32_t aivNum)
{
    if (aicNum == 0 || aivNum == 0) {
        return ReportTilingContextError(opName, "Invalid platform core counts: aicNum=" + std::to_string(aicNum) +
                                                    ", aivNum=" + std::to_string(aivNum) +
                                                    ". Check that both platform core counts are positive");
    }
    return ge::GRAPH_SUCCESS;
}

inline ge::graphStatus CheckOptionalInputDesc(const char* opName, const char* inputName,
                                              const gert::StorageShape& shape, const gert::CompileTimeTensorDesc* desc)
{
    if (desc == nullptr) {
        return ReportTilingContextError(opName,
                                        std::string(inputName) + " has a shape of rank " +
                                            std::to_string(shape.GetStorageShape().GetDimNum()) +
                                            " but no input descriptor. Check the descriptor in the tiling context");
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace DenseLILseV2
} // namespace optiling

#endif // DENSE_LIGHTNING_INDEXER_SOFTMAX_LSE_V2_TILING_CHECK_H_
