/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GATHER_PA_KV_CACHE_COMMON_ARCH35_H
#define GATHER_PA_KV_CACHE_COMMON_ARCH35_H

#include <cstdint>
#include <type_traits>
#include "kernel_operator.h"

namespace GatherPaKvCacheV35 {
// Tensor tile counts can exceed the AIV repeat-count intrinsic's 16-bit result.
template <typename Size>
__aicore__ inline constexpr uint64_t GetTileCount(Size size, uint64_t tileSize)
{
    static_assert(std::is_integral<Size>::value, "size must be an integer");
    return size > 0 && tileSize > 0 ? 1 + (static_cast<uint64_t>(size) - 1) / tileSize : 0;
}
} // namespace GatherPaKvCacheV35

#endif // GATHER_PA_KV_CACHE_COMMON_ARCH35_H
