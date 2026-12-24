/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cstdint>
#include <kernel_tiling/kernel_tiling.h>

namespace LightningAttn::Common {

constexpr int64_t LO_CMM128_BLOCK_SIZE = 128;

struct LoCmm128TilingData {
    int64_t batchSize = 0;
    int64_t seqLen = 0;
    int64_t numHeads = 0;
    int64_t dimSize = 0;
    int32_t coreNum = 0;
    int64_t blockSize = 0;
    int64_t isTraining = 0;

} __attribute__((__may_alias__));

} // namespace LightningAttn::Common
