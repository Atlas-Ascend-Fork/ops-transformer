/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SPARSE_FLASH_MLA_GRAD_SWA_UTILS_ARCH92_H_
#define SPARSE_FLASH_MLA_GRAD_SWA_UTILS_ARCH92_H_

#include <cstdint>
#include "kernel_operator.h"

namespace optiling {
namespace smlag {
namespace swa {
// With a right-aligned causal window, no query touches KV rows before this row.
__aicore__ inline constexpr int64_t SwaKvBegin(int64_t s1, int64_t s2, int64_t left)
{
    return s2 - s1 > left ? s2 - s1 - left : 0;
}

struct RowRange {
    int64_t begin;
    int64_t end;
};
__aicore__ inline constexpr RowRange SplitRows(int64_t begin, int64_t end, int64_t core, int64_t cores)
{
    return {begin + (end - begin) * core / cores, begin + (end - begin) * (core + 1) / cores};
}
} // namespace swa
} // namespace smlag
} // namespace optiling

#endif // SPARSE_FLASH_MLA_GRAD_SWA_UTILS_ARCH92_H_
