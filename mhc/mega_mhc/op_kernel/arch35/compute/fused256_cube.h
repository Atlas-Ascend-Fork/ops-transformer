/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_COMPUTE_FUSED256_CUBE_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_COMPUTE_FUSED256_CUBE_H

#include "fused256_compute.h"

namespace MegaMhc::Compute::Fused256 {

constexpr int PreStep = 128;

template <typename SrcT, bool Init>
MEGA_MHC_ARCH35_DEVICE void RunMmadStep(uint64_t cAddr, uint64_t aAddr, uint64_t bAddr, uint16_t m, uint16_t n,
                                        uint16_t k)
{
    AscendC::LocalTensor<float> cL0(AscendC::TPosition::CO1, cAddr, static_cast<uint32_t>(m) * n);
    AscendC::LocalTensor<SrcT> aL0(AscendC::TPosition::A2, aAddr, static_cast<uint32_t>(m) * k);
    AscendC::LocalTensor<SrcT> bL0(AscendC::TPosition::B2, bAddr, static_cast<uint32_t>(k) * n);
    AscendC::MmadParams params;
    params.m = m;
    params.n = n;
    params.k = k;
    params.disableGemv = true;
    params.cmatrixInitVal = Init;
    params.cmatrixSource = false;
    params.unitFlag = 0;
    AscendC::Mmad(cL0, aL0, bL0, params);
}

/** Accumulate the three BF16 coefficient planes for Post (16 rows) or weighted readout (4 rows). */
template <uint16_t Rows = 16U>
MEGA_MHC_ARCH35_DEVICE void DiagonalMad(__cc__ float* c, __ca__ T* high, __ca__ T* mid, __ca__ T* low, __cb__ T* b)
{
    const uint64_t cAddr = reinterpret_cast<uint64_t>(c);
    const uint64_t bAddr = reinterpret_cast<uint64_t>(b);
    RunMmadStep<T, true>(cAddr, reinterpret_cast<uint64_t>(high), bAddr, Rows, 512U, 16U);
    RunMmadStep<T, false>(cAddr, reinterpret_cast<uint64_t>(mid), bAddr, Rows, 512U, 16U);
    RunMmadStep<T, false>(cAddr, reinterpret_cast<uint64_t>(low), bAddr, Rows, 512U, 16U);
}

/** Single 16x128 BF16 Cube panel for 2-part HF32 Pre projection. */
template <bool Init, bool TwoParts = true>
MEGA_MHC_ARCH35_DEVICE void PrePhiMadPanel(__cc__ float* c, __ca__ T* a, __cb__ T* b)
{
    RunMmadStep<T, Init>(reinterpret_cast<uint64_t>(c), reinterpret_cast<uint64_t>(a), reinterpret_cast<uint64_t>(b),
                         16U, static_cast<uint16_t>(ProjectionShape<TwoParts>::Columns),
                         static_cast<uint16_t>(PreStep));
}

/** Single 16x128x16 BF16 Cube panel for Gram diagonal norm accumulation. */
template <bool Init>
MEGA_MHC_ARCH35_DEVICE void PreGramMadPanel(__cc__ float* c, __ca__ T* a, __cb__ T* b)
{
    RunMmadStep<T, Init>(reinterpret_cast<uint64_t>(c), reinterpret_cast<uint64_t>(a), reinterpret_cast<uint64_t>(b),
                         16U, 16U, static_cast<uint16_t>(PreStep));
}

} // namespace MegaMhc::Compute::Fused256

#endif // OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_COMPUTE_FUSED256_CUBE_H
