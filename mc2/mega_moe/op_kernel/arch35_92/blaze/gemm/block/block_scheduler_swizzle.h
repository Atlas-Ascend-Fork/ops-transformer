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
 * \file block_scheduler_swizzle.h
 * \brief
 */

#pragma once

#include "tensor_api/tensor.h"
#include "basic_api/kernel_basic_intf.h"

namespace Blaze {
namespace Gemm {
namespace Block {

template <uint32_t SwizzleOffset = 1, uint32_t SwizzleDirection = 0>
class BlockSchedulerSwizzle {
public:
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t>;
    using BlockShape = asc::te::shape<int64_t, int64_t, int64_t>;
    using BlockCoord = asc::te::coord<int64_t, int64_t, int64_t>;
    using TileShape = asc::te::shape<int64_t, int64_t>;

    struct Params {
        TileShape tileShape;
    };

    __aicore__ inline BlockSchedulerSwizzle(const ProblemShape& shape, const Params& params)
        : problemShape_(shape),
          tileShape_(params.tileShape)
    {
        if constexpr (SwizzleDirection == 0) {
            // 优先遍历 M 方向
            loopFirst_ = AscendC::Std::ceil_division(AscendC::Std::get<IDX_M_IDX>(problemShape_),
                                                     AscendC::Std::get<IDX_M_IDX>(tileShape_));
            loopSecond_ = AscendC::Std::ceil_division(AscendC::Std::get<IDX_N_IDX>(problemShape_),
                                                      AscendC::Std::get<IDX_N_IDX>(tileShape_));
        } else if constexpr (SwizzleDirection == 1) {
            // 优先遍历 N 方向
            loopSecond_ = AscendC::Std::ceil_division(AscendC::Std::get<IDX_M_IDX>(problemShape_),
                                                      AscendC::Std::get<IDX_M_IDX>(tileShape_));
            loopFirst_ = AscendC::Std::ceil_division(AscendC::Std::get<IDX_N_IDX>(problemShape_),
                                                     AscendC::Std::get<IDX_N_IDX>(tileShape_));
        }
    }

    __aicore__ inline int64_t GetTileNum()
    {
        return loopFirst_ * loopSecond_;
    }

    __aicore__ inline BlockShape GetBlockShape(const BlockCoord& blockCoord)
    {
        return {min(AscendC::Std::get<IDX_M_IDX>(tileShape_),
                    AscendC::Std::get<IDX_M_IDX>(problemShape_) - AscendC::Std::get<IDX_M_IDX>(blockCoord)),
                min(AscendC::Std::get<IDX_N_IDX>(tileShape_),
                    AscendC::Std::get<IDX_N_IDX>(problemShape_) - AscendC::Std::get<IDX_N_IDX>(blockCoord)),
                AscendC::Std::get<IDX_K_IDX>(problemShape_)};
    }

    // 优先遍历 M 方向时，同一 M 行组内第 n 个列块的序号为 first + n * stride。
    __aicore__ inline void GetMGroupOrdinals(uint32_t mGroup, uint32_t& first, uint32_t& stride) const
    {
        static_assert(SwizzleDirection == 0, "M group ordinals require M-first swizzling");
        const uint32_t stripe = mGroup / SwizzleOffset * SwizzleOffset;
        stride = Min(static_cast<uint32_t>(loopFirst_) - stripe, SwizzleOffset);
        first = stripe * static_cast<uint32_t>(loopSecond_) + mGroup - stripe;
    }

    __aicore__ inline BlockCoord GetBlockCoord(int tileIdx)
    {
        int64_t blockSpan = SwizzleOffset * loopSecond_;
        int64_t blockIdx = tileIdx / blockSpan;
        int64_t inBlockIdx = tileIdx % blockSpan;

        int64_t firstValid = Min(loopFirst_ - blockIdx * SwizzleOffset, static_cast<int64_t>(SwizzleOffset));
        // 按构造 firstValid 至少为 1，此处显式保护以避免静态检查误报除零。
        if (firstValid == 0) {
            firstValid = 1;
        }
        int64_t firstIdx = blockIdx * SwizzleOffset + inBlockIdx % firstValid;
        int64_t secondIdx = inBlockIdx / firstValid;
        if (blockIdx & 1) {
            secondIdx = loopSecond_ - secondIdx - 1;
        }

        if constexpr (SwizzleDirection == 0) {
            return {firstIdx * AscendC::Std::get<IDX_M_IDX>(tileShape_),
                    secondIdx * AscendC::Std::get<IDX_N_IDX>(tileShape_), 0};
        } else {
            return {secondIdx * AscendC::Std::get<IDX_M_IDX>(tileShape_),
                    firstIdx * AscendC::Std::get<IDX_N_IDX>(tileShape_), 0};
        }
    }

private:
    ProblemShape problemShape_;
    TileShape tileShape_;
    int64_t loopFirst_;
    int64_t loopSecond_;
};

} // namespace Block
} // namespace Gemm
} // namespace Blaze
