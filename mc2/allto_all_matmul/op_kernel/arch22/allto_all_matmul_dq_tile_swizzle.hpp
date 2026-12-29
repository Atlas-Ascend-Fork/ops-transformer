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
 * \file allto_all_matmul.h
 * \brief
 */
#ifndef ALL_TO_ALL_MATMUL_DQ_TILE_SWIZZLE_HPP
#define ALL_TO_ALL_MATMUL_DQ_TILE_SWIZZLE_HPP

#include "../../../3rd/template_linear_algebra/op_kernel/template_linear_algebra/epilogue/tile/tla_epilogue_tile_swizzle.hpp"

namespace Mc2Kernel {

// Distribute complete DQ tiles over all AIVs, without splitting rows before tiling.
// The epilogue already visits local loop IDs subIdx, subIdx + subNum, ...
// Mapping localId * groupCount + groupIdx therefore gives every AIV a disjoint
// cyclic sequence. A short tail first activates one AIV in each group.
struct AlltoAllMatmulDqTileSwizzle {
    Catlass::MatrixCoord blockShape;
    Catlass::MatrixCoord tileShape;
    Catlass::MatrixCoord loopsMN;
    uint32_t groupIdx;
    uint32_t groupCount;
    uint32_t localLoops;

    CATLASS_DEVICE
    AlltoAllMatmulDqTileSwizzle() = default;

    CATLASS_DEVICE
    AlltoAllMatmulDqTileSwizzle(Catlass::MatrixCoord const& blockShape_, Catlass::MatrixCoord const& tileShape_)
        : blockShape(blockShape_),
          tileShape(tileShape_)
    {
        loopsMN = ::CeilDiv(blockShape, tileShape);
        groupIdx = AscendC::GetBlockIdx() / AscendC::GetTaskRation();
        groupCount = AscendC::GetBlockNum();
        const uint32_t totalLoops = loopsMN.row() * loopsMN.column();
        localLoops = totalLoops > groupIdx ? (totalLoops - groupIdx + groupCount - 1) / groupCount : 0;
    }

    CATLASS_DEVICE
    uint32_t GetLoops() const
    {
        return localLoops;
    }

    CATLASS_DEVICE
    Catlass::MatrixCoord GetTileCoord(uint32_t localLoopIdx) const
    {
        const uint32_t globalLoopIdx = localLoopIdx * groupCount + groupIdx;
        return Catlass::MatrixCoord{globalLoopIdx / loopsMN.column(), globalLoopIdx % loopsMN.column()};
    }

    CATLASS_DEVICE
    Catlass::MatrixCoord GetActualTileShape(Catlass::MatrixCoord const& tileCoord) const
    {
        return Catlass::MatrixCoord::Min(tileShape, blockShape - tileCoord * tileShape);
    }
};

} // namespace Mc2Kernel

#endif // ALL_TO_ALL_MATMUL_DQ_TILE_SWIZZLE_HPP
