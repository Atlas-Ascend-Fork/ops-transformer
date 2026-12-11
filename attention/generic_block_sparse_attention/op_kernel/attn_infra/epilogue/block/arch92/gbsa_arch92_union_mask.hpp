/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSA_ARCH92_UNION_MASK_HPP
#define GBSA_ARCH92_UNION_MASK_HPP

#include "kernel_operator.h"
#include "../../../../arch92/gbsa_layout_utils_arch92.hpp"

namespace NpuArch::Epilogue::Block {

template <bool IsUnion>
struct GbsaArch92UnionMask {
    static_assert(IsUnion);
    static constexpr float EMPTY_MAX = -3.402823466e+38F;

    __aicore__ static inline void CopyTile(AscendC::LocalTensor<int32_t>& dst,
                                           const AscendC::GlobalTensor<int32_t>& src, uint32_t cols)
    {
        AscendC::DataCopyExtParams params{1U, static_cast<uint32_t>(cols * sizeof(int32_t)), 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<int32_t> pad{false, 0U, 0U, 0};
        AscendC::DataCopyPad(dst, src, params, pad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    }

    // O = 0 / 1 and LSE = EMPTY_MAX + log(1) for a fully masked query.
    static __simd_vf__ inline void FixEmptyRows(__ubuf__ float* maximum, __ubuf__ float* sum, uint32_t rows)
    {
        using namespace AscendC::Reg;
        RegTensor<float> maximumReg;
        RegTensor<float> sumReg;
        RegTensor<float> emptyMax;
        RegTensor<float> one;
        MaskReg empty;
        uint32_t remaining = rows;
        for (uint16_t offset = 0; offset < rows; offset += GbsaRegularA6::UNION_MASK_VECTOR_LANES) {
            MaskReg active = UpdateMask<float>(remaining);
            LoadAlign(maximumReg, maximum + offset);
            LoadAlign(sumReg, sum + offset);
            Duplicate(emptyMax, EMPTY_MAX);
            Duplicate(one, 1.0F);
            Compare<float, AscendC::CMPMODE::EQ>(empty, maximumReg, emptyMax, active);
            Select(sumReg, one, sumReg, empty);
            StoreAlign(sum + offset, sumReg, active);
        }
    }
};

} // namespace NpuArch::Epilogue::Block
#endif // GBSA_ARCH92_UNION_MASK_HPP
