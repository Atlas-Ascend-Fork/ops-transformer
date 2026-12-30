/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file recurrent_gated_delta_rule_tiling_data.h
 * \brief
 */
#ifndef RECURRENT_GATED_DELTA_RULE_TILING_DATA_H
#define RECURRENT_GATED_DELTA_RULE_TILING_DATA_H

#include "kernel_tiling/kernel_tiling.h"

namespace RecurrentGatedDeltaRule {
#define RGDR_TILING_COMMON_FIELDS \
    uint32_t vectorCoreNum; \
    uint32_t ubCalSize; \
    uint32_t ubRestBytes; \
    uint32_t t; \
    uint32_t nk; \
    uint32_t dk; \
    uint32_t nv; \
    uint32_t dv; \
    uint32_t sBlockNum; \
    uint32_t b; \
    uint32_t vStep; \
    float scale; \
    uint32_t hasGama; \
    uint32_t hasGamaK; \
    uint32_t hasAcceptedTokens; \
    uint64_t stateStride0; \
    uint64_t stateStride1;

#pragma pack(push, 8)
struct alignas(8) RecurrentGatedDeltaRuleTilingData { // alignas(8)确保8字节对齐
    RGDR_TILING_COMMON_FIELDS
    uint32_t cubePath = 0;
    uint32_t cubeGroupNum = 0;
    AscendC::tiling::TCubeTiling matmulTilingCube = {};
};

// The AIV-only kernel (Ascend910_93) copies only the common prefix from GM tiling data.
struct alignas(8) RecurrentGatedDeltaRuleAivTilingData {
    RGDR_TILING_COMMON_FIELDS
};
#pragma pack(pop)
#undef RGDR_TILING_COMMON_FIELDS
} // namespace RecurrentGatedDeltaRule

#endif // RECURRENT_GATED_DELTA_RULE_TILING_DATA_H
