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
 * \file gmm_tiling_data.h
 * \brief 量化和非量化共同的 tiling
 */
#pragma once

#ifndef __CCE_AICORE__
#include <cstdint>
#endif

struct GroupedTilingData {
    uint32_t groupNum = 0;
    uint32_t m = 0; // maxM
    uint32_t n = 0;
    uint32_t k = 0;
    uint32_t baseM = 0; // cube 基本块
    uint32_t baseN = 0;
    uint32_t baseK = 0;
    uint32_t kAL1 = 0;     // A 侧 K 窗口（min(stepKa×baseK, k)）
    uint32_t kBL1 = 0;     // B 侧 K 窗口（min(stepKb×baseK, k)）
    uint32_t scaleKL1 = 0; // MX quant 独有：scale 窗口 K 跨度（非量化不填 = 默认 0）
    uint32_t usedCoreNum = 0;
    uint8_t isBias = 0;
    uint8_t dbL0C = 1;
    uint8_t weightNoL2Cache = 0;
};
