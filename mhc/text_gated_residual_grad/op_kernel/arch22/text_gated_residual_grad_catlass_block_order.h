/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef TEXT_GATED_RESIDUAL_GRAD_CATLASS_BLOCK_ORDER_H
#define TEXT_GATED_RESIDUAL_GRAD_CATLASS_BLOCK_ORDER_H

#include "catlass/catlass.hpp"
#include "catlass/gemm_coord.hpp"

namespace TextGatedResidualGrad {

// The prefix covers the tiles also present in a short last chunk. Assign
// that prefix once, then fill each core's remaining quota with adjacent tiles.
// Both the prefix and the entire grid differ by at most one tile per core.
struct DxTileRangeA2 {
    uint32_t count;
    uint32_t prefixBegin;
    uint32_t prefixCount;
    uint32_t suffixBegin;

    CATLASS_HOST_DEVICE static uint32_t Boundary(uint32_t tiles, uint32_t core, uint32_t cores)
    {
        return tiles / cores * core + ::Min(core, tiles % cores);
    }

    CATLASS_HOST_DEVICE static DxTileRangeA2 Make(uint32_t total, uint32_t prefix, uint32_t core, uint32_t cores)
    {
        if (prefix == 0U) {
            const uint64_t tiles = total;
            const uint32_t begin = static_cast<uint32_t>(tiles * core / cores);
            const uint32_t end = static_cast<uint32_t>(tiles * (core + 1U) / cores);
            return {end - begin, begin, 0U, begin};
        }
        const uint32_t begin = Boundary(total, core, cores);
        const uint32_t prefixBegin = Boundary(prefix, core, cores);
        return {Boundary(total, core + 1U, cores) - begin, prefixBegin,
                Boundary(prefix, core + 1U, cores) - prefixBegin, prefix + begin - prefixBegin};
    }

    CATLASS_HOST_DEVICE uint32_t Tile(uint32_t local) const
    {
        return local < prefixCount ? prefixBegin + local : suffixBegin + local - prefixCount;
    }
};

// Traverse a rectangular L2 working set diagonally. Consecutive Cube cores
// start on different operand rows and columns. A wrap advances the column so
// every tile is visited once even when the grid dimensions share a divisor.
class GradientBlockOrderA2 {
public:
    CATLASS_HOST_DEVICE GradientBlockOrderA2(uint32_t rows, uint32_t columns, uint32_t rowGroups, uint32_t columnGroups)
        : groupRows_(rows / rowGroups),
          groupCols_(columns / columnGroups),
          groupsAcross_(columnGroups)
    {
        uint32_t a = groupRows_, b = groupCols_;
        while (b != 0U) {
            const uint32_t remainder = a % b;
            a = b;
            b = remainder;
        }
        area_ = groupRows_ * groupCols_;
        period_ = area_ / a;
    }

    CATLASS_HOST_DEVICE Catlass::GemmCoord GetBlockCoord(uint32_t index) const
    {
        const uint32_t group = index / area_;
        const uint32_t rowGroup = group / groupsAcross_;
        const uint32_t column = group % groupsAcross_;
        const uint32_t columnGroup = (rowGroup & 1U) ? groupsAcross_ - 1U - column : column;
        const uint32_t tile = index % area_;
        return {rowGroup * groupRows_ + tile % groupRows_,
                columnGroup * groupCols_ + (tile + tile / period_) % groupCols_, 0U};
    }

private:
    uint32_t groupRows_, groupCols_, groupsAcross_, area_, period_;
};

} // namespace TextGatedResidualGrad
#endif
