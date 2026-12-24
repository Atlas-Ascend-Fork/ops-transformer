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

#include <algorithm>
#include <cstdint>

#include <c10/util/Exception.h>

namespace LightningAttn::Tiling {

template <typename T>
inline T CeilDiv(const T a, const T b)
{
    if (b == static_cast<T>(0)) {
        return 0;
    }
    return (a + b - 1) / b;
}

template <typename T>
inline T Align(const T a, const T b)
{
    return CeilDiv(a, b) * b;
}

// The CMM128 kernels allocate two L0A and two L0B buffers and two FP32 L0C buffers, each
// holding QueueL0Items = Align(max(blockSize, dimSize)^2 * inputTypeSize, 512) / inputTypeSize
// elements. Reject head dimensions that exceed the real per-core L0 capacity so the failure
// happens on the host with a clear message instead of inside kernel buffer initialization.
//
// The check is written in terms of the element budget instead of the required byte count to
// avoid the `chunkMax * chunkMax` overflow for very large head dimensions (e.g. 2^32).
inline void verify_cmm128_l0_capacity(int64_t blockSize, int64_t dimSize, uint64_t inputTypeSize, uint64_t l0aSize,
                                      uint64_t l0bSize, uint64_t l0cSize)
{
    constexpr uint64_t l0AlignBytes = 512ul;
    const uint64_t budgetBytes =
        std::min(std::min(l0aSize / 2, l0bSize / 2), l0cSize / static_cast<uint64_t>(sizeof(float)));
    const uint64_t items = (budgetBytes / l0AlignBytes) * (l0AlignBytes / inputTypeSize);
    const uint64_t m = std::max<uint64_t>(static_cast<uint64_t>(blockSize), static_cast<uint64_t>(dimSize));

    TORCH_CHECK(m != 0 && m <= items / m, "Lightning Attention does not support head dimension ", dimSize,
                " with block size ", blockSize, ". The kernel needs a square matrix of ", m,
                " elements per buffer but a single L0 buffer holds only ", items, " elements (L0A/L0B capacity ",
                l0aSize, "/", l0bSize, ", L0C capacity ", l0cSize,
                "). Reduce the head dimension (d <= 128 fits a 64KB L0A/L0B) or tile "
                "the computation for larger head dimensions.");
}

} // namespace LightningAttn::Tiling
