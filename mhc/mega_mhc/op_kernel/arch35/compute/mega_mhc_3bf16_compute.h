/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_COMPUTE_MEGA_MHC_3BF16_COMPUTE_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_COMPUTE_MEGA_MHC_3BF16_COMPUTE_H

#include "mega_mhc_2bf16_compute.h"

namespace MegaMhc::Compute {
using namespace AscendC;

template <bool SCALED_OUTPUT, bool TwoParts>
__simd_vf__ void DecomposePhiTileVf(__ubuf__ float* src, __ubuf__ bfloat16_t* dst0, __ubuf__ bfloat16_t* dst1,
                                    __ubuf__ bfloat16_t* dst2, uint16_t repeats)
{
    Reg::MaskReg full = MaskForCount(kRegFloatLanes);
    Reg::RegTensor<float> v;
    Reg::RegTensor<float> f0;
    Reg::RegTensor<float> f1;
    Reg::RegTensor<float> r0;
    Reg::RegTensor<float> r1;
    Reg::RegTensor<float> upper;
    Reg::RegTensor<float> lower;
    Reg::RegTensor<float> zero;
    if constexpr (TwoParts) {
        Reg::Duplicate(zero, 0.0f, full);
    }
    Reg::Duplicate(upper, kBf16MaxFinite, full);
    Reg::Duplicate(lower, -kBf16MaxFinite, full);
    Reg::RegTensor<bfloat16_t> b0;
    Reg::RegTensor<bfloat16_t> b1;
    Reg::RegTensor<bfloat16_t> b2;
    for (uint16_t repeat = 0U; repeat < repeats; ++repeat) {
        const uint32_t offset = static_cast<uint32_t>(repeat) * kRegFloatLanes;
        Reg::LoadAlign(v, src + offset);
        if constexpr (TwoParts) {
            SplitFp32PhiIntoTwoBf16(b0, b1, v, upper, lower, zero, full);
        } else {
            CastBf16HighPart(b0, v, upper, lower, full);
            Reg::Cast<float, bfloat16_t, kCastInputToFloat>(f0, b0, full);
            Reg::Sub(r0, v, f0, full);
            Reg::Cast<bfloat16_t, float, kCastFloatToInput>(b1, r0, full);
            Reg::Cast<float, bfloat16_t, kCastInputToFloat>(f1, b1, full);
            Reg::Sub(r1, r0, f1, full);
            if constexpr (SCALED_OUTPUT) {
                Reg::Muls(f1, f1, 256.0f, full);
                Reg::Cast<bfloat16_t, float, kCastFloatToInput>(b1, f1, full);
                Reg::Muls(r1, r1, 65536.0f, full);
            }
            Reg::Cast<bfloat16_t, float, kCastFloatToInput>(b2, r1, full);
            Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(dst2 + offset, b2, full);
        }
        Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(dst0 + offset, b0, full);
        Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(dst1 + offset, b1, full);
    }
}

/** Split phi into BF16 residuals. Fused offline readers undo the two scale factors at reduction. */
template <bool SCALED_OUTPUT, bool TwoParts>
__aicore__ inline void DecomposePhiTile(__ubuf__ float* src, __ubuf__ bfloat16_t* dst0, __ubuf__ bfloat16_t* dst1,
                                        __ubuf__ bfloat16_t* dst2, uint32_t elementCount)
{
    const uint16_t repeats = static_cast<uint16_t>(elementCount / kRegFloatLanes);
    asc_vf_call<DecomposePhiTileVf<SCALED_OUTPUT, TwoParts>>(src, dst0, dst1, dst2, repeats);
}

__simd_vf__ void UnscalePackedPhi3Bf16PlaneVf(__ubuf__ bfloat16_t* buf, uint16_t repeats, float scale)
{
    Reg::MaskReg full = MaskForCount(kRegFloatLanes);
    Reg::RegTensor<bfloat16_t> raw;
    Reg::RegTensor<bfloat16_t> out;
    Reg::RegTensor<float> val;
    Reg::RegTensor<float> scaleVec;
    Reg::Duplicate(scaleVec, scale, full);
    for (uint16_t repeat = 0U; repeat < repeats; ++repeat) {
        const uint32_t offset = static_cast<uint32_t>(repeat) * kRegFloatLanes;
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(raw, buf + offset);
        Reg::Cast<float, bfloat16_t, kCastInputToFloat>(val, raw, full);
        Reg::Mul(val, val, scaleVec, full);
        Reg::Cast<bfloat16_t, float, kCastFloatToInput>(out, val, full);
        Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(buf + offset, out, full);
    }
}

/** Unscale official offline packed BF16 phi planes: plane 1 *= 2^-8, plane 2 *= 2^-16. */
__aicore__ inline void UnscalePackedPhi3Bf16Plane(__ubuf__ bfloat16_t* buf, uint32_t elementCount, float scale)
{
    const uint16_t repeats = static_cast<uint16_t>(elementCount / kRegFloatLanes);
    asc_vf_call<UnscalePackedPhi3Bf16PlaneVf>(buf, repeats, scale);
}

__simd_vf__ void AccumulateProjectionSquaresBf16Vf(__ubuf__ bfloat16_t* input, uint16_t rowCount, uint32_t kCount,
                                                   uint16_t pairedRepeats, uint32_t pairedElems, uint32_t tailElems,
                                                   uint16_t tailRepeats, __ubuf__ float* squares)
{
    Reg::MaskReg fullMask = MaskForCount(kRegFloatLanes);
    Reg::MaskReg scalarMask = MaskForCount(1U);
    Reg::MaskReg mask;
    Reg::RegTensor<bfloat16_t> raw0;
    Reg::RegTensor<bfloat16_t> raw1;
    Reg::RegTensor<float> val0;
    Reg::RegTensor<float> val1;
    Reg::RegTensor<float> sum0;
    Reg::RegTensor<float> sum1;
    Reg::RegTensor<float> partial;
    Reg::RegTensor<float> previous;
    for (uint16_t row = 0U; row < rowCount; ++row) {
        auto rowPtr = input + static_cast<uint32_t>(row) * kCount;
        Reg::Duplicate(sum0, 0.0f, fullMask);
        Reg::Duplicate(sum1, 0.0f, fullMask);
        for (uint16_t repeat = 0U; repeat < pairedRepeats; ++repeat) {
            const uint32_t col = static_cast<uint32_t>(repeat) * kRegPairLanes;
            Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(raw0, rowPtr + col);
            Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(raw1, rowPtr + col + kRegFloatLanes);
            Reg::Cast<float, bfloat16_t, kCastInputToFloat>(val0, raw0, fullMask);
            Reg::Cast<float, bfloat16_t, kCastInputToFloat>(val1, raw1, fullMask);
            Reg::MulAddDst(sum0, val0, val0, fullMask);
            Reg::MulAddDst(sum1, val1, val1, fullMask);
        }
        uint32_t remaining = tailElems;
        for (uint16_t repeat = 0U; repeat < tailRepeats; ++repeat) {
            const uint32_t col = pairedElems + static_cast<uint32_t>(repeat) * kRegFloatLanes;
            mask = Reg::UpdateMask<float>(remaining);
            Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(raw0, rowPtr + col);
            Reg::Cast<float, bfloat16_t, kCastInputToFloat>(val0, raw0, mask);
            Reg::MulAddDst(sum0, val0, val0, mask);
        }
        Reg::Add(sum0, sum0, sum1, fullMask);
        Reg::Reduce<Reg::ReduceType::SUM>(partial, sum0, fullMask);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(previous, squares + row);
        Reg::Add(partial, previous, partial, scalarMask);
        Reg::Store<float>(squares + row, partial, 1U);
    }
}

/** Accumulate squares[r] += sum_c FP32(x2[r, c])^2 for BF16 tile [rows, kCount]. */
__aicore__ inline void AccumulateProjectionSquaresBf16(__ubuf__ bfloat16_t* input, uint32_t rows, uint32_t kCount,
                                                       __ubuf__ float* squares)
{
    const uint16_t rowCount = static_cast<uint16_t>(rows);
    const uint16_t pairedRepeats = static_cast<uint16_t>(kCount / kRegPairLanes);
    const uint32_t pairedElems = static_cast<uint32_t>(pairedRepeats) * kRegPairLanes;
    const uint32_t tailElems = kCount - pairedElems;
    const uint16_t tailRepeats = static_cast<uint16_t>((tailElems + kRegLaneRounding) / kRegFloatLanes);
    asc_vf_call<AccumulateProjectionSquaresBf16Vf>(input, rowCount, kCount, pairedRepeats, pairedElems, tailElems,
                                                   tailRepeats, squares);
}

} // namespace MegaMhc::Compute

#endif // OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_COMPUTE_MEGA_MHC_3BF16_COMPUTE_H
