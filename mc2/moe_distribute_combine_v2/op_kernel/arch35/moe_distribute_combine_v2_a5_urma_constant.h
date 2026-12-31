/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MOE_DISTRIBUTE_COMBINE_V2_A5_URMA_CONSTANT_H
#define MOE_DISTRIBUTE_COMBINE_V2_A5_URMA_CONSTANT_H

#include <cstdint>

namespace MoeCombineA5Urma {
constexpr uint32_t kFlagBytes = 64;
constexpr uint32_t kRowFlagBytes = 32;
constexpr uint32_t kQuantWorkspaceOffset = 512;
constexpr uint32_t kQuantRowAlign = 64;
constexpr uint32_t kStageRows = 64;
constexpr uint32_t kQuantChunk = 512;
constexpr uint32_t kPlainChunk = 2048;
constexpr uint32_t kPlanBytesPerRow = 13;
constexpr uint32_t kPollPeers = 32;
} // namespace MoeCombineA5Urma

#endif
