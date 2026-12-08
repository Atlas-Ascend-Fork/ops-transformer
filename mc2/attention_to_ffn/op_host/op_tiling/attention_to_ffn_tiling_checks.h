/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ATTENTION_TO_FFN_TILING_CHECKS_H
#define ATTENTION_TO_FFN_TILING_CHECKS_H

#include <cstdint>

namespace MC2Tiling {
constexpr uint32_t UNQUANT_MODE = 0;
constexpr uint32_t DYNAMIC_QUANT_MODE = 2;
constexpr uint32_t NO_SCALES = 0;
constexpr uint32_t DYNAMIC_SCALES = 2;
constexpr int64_t MOE_EXPERT_MAX_NUM = 1024;
constexpr int64_t MIN_WORLD_SIZE = 2;
constexpr uint32_t USER_QUANT_MODE_MX_E5M2 = 3U;
constexpr uint32_t USER_QUANT_MODE_MX_E4M3 = 4U;
constexpr uint32_t USER_QUANT_MODE_MX_E2M1 = 5U;
constexpr uint32_t USER_QUANT_MODE_MX_CLIP_E5M2 = 6U;
constexpr uint32_t USER_QUANT_MODE_MX_CLIP_E4M3 = 7U;

inline bool IsMxQuantMode(int64_t quantMode)
{
    return quantMode == USER_QUANT_MODE_MX_E5M2 || quantMode == USER_QUANT_MODE_MX_E4M3 ||
           quantMode == USER_QUANT_MODE_MX_E2M1 || quantMode == USER_QUANT_MODE_MX_CLIP_E5M2 ||
           quantMode == USER_QUANT_MODE_MX_CLIP_E4M3;
}

bool CheckAttrValues(const char* nodeName, const int64_t moeExpertNum, const int64_t worldSize, const int64_t quantMode,
                     const int64_t syncFlag, const int64_t ffnStartRankId, const bool allowMxQuantMode,
                     const int64_t maxWorldSize);
} // namespace MC2Tiling

#endif // ATTENTION_TO_FFN_TILING_CHECKS_H
