/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 */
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
 * \file vf_computeScale_dn_mxfp4.h
 * \brief
 */

#ifndef QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_VF_VF_COMPUTESCALE_DN_MXFP4_H_
#define QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_VF_VF_COMPUTESCALE_DN_MXFP4_H_
#include "kernel_tensor.h"
#include "vf_common_def.h"
#include "../cra_config.h"
namespace Mxfp4Api {
using AscendC::LocalTensor;
using namespace AscendC;
using namespace MicroAPI;

#define VMULSCVT false
#define DROPOUT false

// T: half
template <bool clear_gmax, typename T, uint16_t m = 128>
__simd_vf__ inline void computePscaleVF(__ubuf__ uint8_t* mxscale1, __ubuf__ uint8_t* mxscale2, __ubuf__ T* ulmax1,
                                        __ubuf__ T* ulmax2, __ubuf__ T* umax1, __ubuf__ T* umax2,
                                        __ubuf__ T* fixed_gmax, uint16_t firstLoop, uint16_t secondLoop)
{
    MaskReg preg_all16 = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg preg_all8 = CreateMask<uint8_t, MaskPattern::ALL>();

    RegTensor<half> vreg_gmax, vreg_max1, vreg_max2;
    constexpr uint16_t ulmaxLoopRow = m * 8;
    if constexpr (clear_gmax) {
        LoadAlign(vreg_max1, umax1);
        LoadAlign(vreg_max2, umax2);
        Max(vreg_gmax, vreg_max1, vreg_max2, preg_all16);
        StoreAlign(fixed_gmax, vreg_gmax, preg_all16);
    } else {
        LoadAlign(vreg_gmax, fixed_gmax);
    }
    // v9 stores the unshifted local integer exponent k. Fold the fixed
    // anchor and common 2^-CRA_UNIFORM_SHIFT normalization into E8M0 only.
    // Both the persistent numerator and denominator receive this factor.
    Adds(vreg_gmax, vreg_gmax, static_cast<half>(-125.0f + CRA_UNIFORM_SHIFT), preg_all16);

    for (uint16_t i = 0; i < firstLoop; i++) {
        RegTensor<half> vreg_scale1, vreg_scale2, vreg_scale3, vreg_scale4, vreg_scale5, vreg_scale6, vreg_scale7,
            vreg_scale8;
        LoadAlign(vreg_scale1, ulmax1 + (i * ulmaxLoopRow));
        LoadAlign(vreg_scale2, ulmax1 + (i * ulmaxLoopRow + 1 * m));
        LoadAlign(vreg_scale3, ulmax1 + (i * ulmaxLoopRow + 2 * m));
        LoadAlign(vreg_scale4, ulmax1 + (i * ulmaxLoopRow + 3 * m));
        LoadAlign(vreg_scale5, ulmax1 + (i * ulmaxLoopRow + 4 * m));
        LoadAlign(vreg_scale6, ulmax1 + (i * ulmaxLoopRow + 5 * m));
        LoadAlign(vreg_scale7, ulmax1 + (i * ulmaxLoopRow + 6 * m));
        LoadAlign(vreg_scale8, ulmax1 + (i * ulmaxLoopRow + 7 * m));

        Sub(vreg_scale1, vreg_scale1, vreg_gmax, preg_all16);
        Sub(vreg_scale2, vreg_scale2, vreg_gmax, preg_all16);
        Sub(vreg_scale3, vreg_scale3, vreg_gmax, preg_all16);
        Sub(vreg_scale4, vreg_scale4, vreg_gmax, preg_all16);
        Sub(vreg_scale5, vreg_scale5, vreg_gmax, preg_all16);
        Sub(vreg_scale6, vreg_scale6, vreg_gmax, preg_all16);
        Sub(vreg_scale7, vreg_scale7, vreg_gmax, preg_all16);
        Sub(vreg_scale8, vreg_scale8, vreg_gmax, preg_all16);

        // SAT Mode, if < 0, then = 0
        RegTensor<uint8_t> vreg_mxscale1, vreg_mxscale2, vreg_mxscale3, vreg_mxscale4, vreg_mxscale5, vreg_mxscale6,
            vreg_mxscale7, vreg_mxscale8;
        Cast<uint8_t, T, castTraitZero>(vreg_mxscale1, vreg_scale1, preg_all16);
        Cast<uint8_t, T, castTraitOne>(vreg_mxscale2, vreg_scale2, preg_all16);
        Cast<uint8_t, T, castTraitZero>(vreg_mxscale3, vreg_scale3, preg_all16);
        Cast<uint8_t, T, castTraitOne>(vreg_mxscale4, vreg_scale4, preg_all16);
        Cast<uint8_t, T, castTraitZero>(vreg_mxscale5, vreg_scale5, preg_all16);
        Cast<uint8_t, T, castTraitOne>(vreg_mxscale6, vreg_scale6, preg_all16);
        Cast<uint8_t, T, castTraitZero>(vreg_mxscale7, vreg_scale7, preg_all16);
        Cast<uint8_t, T, castTraitOne>(vreg_mxscale8, vreg_scale8, preg_all16);

        Or(vreg_mxscale1, vreg_mxscale1, vreg_mxscale2, preg_all8);
        Or(vreg_mxscale3, vreg_mxscale3, vreg_mxscale4, preg_all8);
        Or(vreg_mxscale5, vreg_mxscale5, vreg_mxscale6, preg_all8);
        Or(vreg_mxscale7, vreg_mxscale7, vreg_mxscale8, preg_all8);

        StoreAlign<uint8_t, DataCopyMode::DATA_BLOCK_COPY>(mxscale1 + i * 32 * 5 * 8 + 32 * 0, vreg_mxscale1, 5,
                                                           preg_all8);

        StoreAlign<uint8_t, DataCopyMode::DATA_BLOCK_COPY>(mxscale1 + i * 32 * 5 * 8 + 32 * 1, vreg_mxscale3, 5,
                                                           preg_all8);

        StoreAlign<uint8_t, DataCopyMode::DATA_BLOCK_COPY>(mxscale1 + i * 32 * 5 * 8 + 32 * 2, vreg_mxscale5, 5,
                                                           preg_all8);

        StoreAlign<uint8_t, DataCopyMode::DATA_BLOCK_COPY>(mxscale1 + i * 32 * 5 * 8 + 32 * 3, vreg_mxscale7, 5,
                                                           preg_all8);
    }

    for (uint16_t i = 0; i < secondLoop; i++) {
        RegTensor<half> vreg_scale1, vreg_scale2, vreg_scale3, vreg_scale4, vreg_scale5, vreg_scale6, vreg_scale7,
            vreg_scale8;
        LoadAlign(vreg_scale1, ulmax2 + (i * ulmaxLoopRow));
        LoadAlign(vreg_scale2, ulmax2 + (i * ulmaxLoopRow + 1 * m));
        LoadAlign(vreg_scale3, ulmax2 + (i * ulmaxLoopRow + m * 2));
        LoadAlign(vreg_scale4, ulmax2 + (i * ulmaxLoopRow + m * 3));
        LoadAlign(vreg_scale5, ulmax2 + (i * ulmaxLoopRow + m * 4));
        LoadAlign(vreg_scale6, ulmax2 + (i * ulmaxLoopRow + m * 5));
        LoadAlign(vreg_scale7, ulmax2 + (i * ulmaxLoopRow + m * 6));
        LoadAlign(vreg_scale8, ulmax2 + (i * ulmaxLoopRow + m * 7));

        Sub(vreg_scale1, vreg_scale1, vreg_gmax, preg_all16);
        Sub(vreg_scale2, vreg_scale2, vreg_gmax, preg_all16);
        Sub(vreg_scale3, vreg_scale3, vreg_gmax, preg_all16);
        Sub(vreg_scale4, vreg_scale4, vreg_gmax, preg_all16);
        Sub(vreg_scale5, vreg_scale5, vreg_gmax, preg_all16);
        Sub(vreg_scale6, vreg_scale6, vreg_gmax, preg_all16);
        Sub(vreg_scale7, vreg_scale7, vreg_gmax, preg_all16);
        Sub(vreg_scale8, vreg_scale8, vreg_gmax, preg_all16);

        // SAT Mode, if < 0, then = 0
        RegTensor<uint8_t> vreg_mxscale1, vreg_mxscale2, vreg_mxscale3, vreg_mxscale4, vreg_mxscale5, vreg_mxscale6,
            vreg_mxscale7, vreg_mxscale8;
        Cast<uint8_t, half, castTraitZero>(vreg_mxscale1, vreg_scale1, preg_all16);
        Cast<uint8_t, half, castTraitOne>(vreg_mxscale2, vreg_scale2, preg_all16);
        Cast<uint8_t, half, castTraitZero>(vreg_mxscale3, vreg_scale3, preg_all16);
        Cast<uint8_t, half, castTraitOne>(vreg_mxscale4, vreg_scale4, preg_all16);
        Cast<uint8_t, half, castTraitZero>(vreg_mxscale5, vreg_scale5, preg_all16);
        Cast<uint8_t, half, castTraitOne>(vreg_mxscale6, vreg_scale6, preg_all16);
        Cast<uint8_t, half, castTraitZero>(vreg_mxscale7, vreg_scale7, preg_all16);
        Cast<uint8_t, half, castTraitOne>(vreg_mxscale8, vreg_scale8, preg_all16);

        Or(vreg_mxscale1, vreg_mxscale1, vreg_mxscale2, preg_all8);
        Or(vreg_mxscale3, vreg_mxscale3, vreg_mxscale4, preg_all8);
        Or(vreg_mxscale5, vreg_mxscale5, vreg_mxscale6, preg_all8);
        Or(vreg_mxscale7, vreg_mxscale7, vreg_mxscale8, preg_all8);

        StoreAlign<uint8_t, DataCopyMode::DATA_BLOCK_COPY>(mxscale2 + i * 32 * 5 * 8 + 32 * 0, vreg_mxscale1, 5,
                                                           preg_all8);

        StoreAlign<uint8_t, DataCopyMode::DATA_BLOCK_COPY>(mxscale2 + i * 32 * 5 * 8 + 32 * 1, vreg_mxscale3, 5,
                                                           preg_all8);

        StoreAlign<uint8_t, DataCopyMode::DATA_BLOCK_COPY>(mxscale2 + i * 32 * 5 * 8 + 32 * 2, vreg_mxscale5, 5,
                                                           preg_all8);

        StoreAlign<uint8_t, DataCopyMode::DATA_BLOCK_COPY>(mxscale2 + i * 32 * 5 * 8 + 32 * 3, vreg_mxscale7, 5,
                                                           preg_all8);
    }
}

#if CRA_TILE_READY_EXECUTOR_ENABLE
// One query anchor, taken only from tile0's eight raw-k vectors. No state
// from another tile or AIV participates in this elementwise row reduction.
template <typename T, uint16_t S1Base = 128>
__simd_vf__ inline void computeTileReadyAnchorVF(__ubuf__ T* anchor, __ubuf__ T* rawK)
{
    static_assert(S1Base == 128, "Tile-ready anchor requires m128/G8");
    MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
    RegTensor<half> maximum, group;
    LoadAlign(maximum, rawK);
    for (uint16_t i = 1; i < 8; ++i) {
        LoadAlign(group, rawK + i * S1Base);
        Max(maximum, maximum, group, all16);
    }
    StoreAlign(anchor, maximum, all16);
}

template <typename T, uint16_t S1Base = 128>
__aicore__ inline void computeTileReadyAnchor(const LocalTensor<T>& anchor, const LocalTensor<T>& rawK)
{
    computeTileReadyAnchorVF<T, S1Base>((__ubuf__ T*)anchor.GetPhyAddr(), (__ubuf__ T*)rawK.GetPhyAddr());
}
#endif

#if CRA_PS_SEPARATE_VF_ENABLE || CRA_TILE_READY_EXECUTOR_ENABLE
// A distinct VF: only this tile's eight raw-k vectors and fixed g0 are read.
template <typename T, uint16_t S1Base = 128>
__simd_vf__ inline void computeTilePscaleVF(__ubuf__ uint8_t* dst, __ubuf__ T* rawK, __ubuf__ T* fixedGmax)
{
    static_assert(S1Base == 128, "Single-tile PS requires m128/G8");
    MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg all8 = CreateMask<uint8_t, MaskPattern::ALL>();
    RegTensor<half> adjusted;
    LoadAlign(adjusted, fixedGmax);
    Adds(adjusted, adjusted, static_cast<half>(-125.0f + CRA_UNIFORM_SHIFT), all16);
    for (uint16_t pair = 0; pair < 4; ++pair) {
        RegTensor<half> even, odd;
        RegTensor<uint8_t> evenBytes, oddBytes;
        LoadAlign(even, rawK + (2 * pair) * S1Base);
        LoadAlign(odd, rawK + (2 * pair + 1) * S1Base);
        Sub(even, even, adjusted, all16);
        Sub(odd, odd, adjusted, all16);
        Cast<uint8_t, T, castTraitZero>(evenBytes, even, all16);
        Cast<uint8_t, T, castTraitOne>(oddBytes, odd, all16);
        Or(evenBytes, evenBytes, oddBytes, all8);
        StoreAlign<uint8_t, DataCopyMode::DATA_BLOCK_COPY>(dst + pair * 32, evenBytes, 5, all8);
    }
}

template <typename T, uint16_t S1Base = 128>
__aicore__ inline void computeTilePscale(const LocalTensor<uint8_t>& dst, const LocalTensor<T>& rawK,
                                         const LocalTensor<T>& fixedGmax)
{
    computeTilePscaleVF<T, S1Base>((__ubuf__ uint8_t*)dst.GetPhyAddr(), (__ubuf__ T*)rawK.GetPhyAddr(),
                                   (__ubuf__ T*)fixedGmax.GetPhyAddr());
}
#endif

#if CRA_KV_HALF_PARALLEL_ENABLE
// Four original 32-key groups; the same anchor and half/SAT/RINT operations.
template <typename T, uint16_t S1Base = 128>
__simd_vf__ inline void computeHalfTilePscaleVF(__ubuf__ uint8_t* dst, __ubuf__ T* rawK, __ubuf__ T* fixedGmax)
{
    static_assert(S1Base == 128, "Half-tile PS requires m128/G4");
    MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg all8 = CreateMask<uint8_t, MaskPattern::ALL>();
    RegTensor<half> adjusted;
    LoadAlign(adjusted, fixedGmax);
    Adds(adjusted, adjusted, static_cast<half>(-125.0f + CRA_UNIFORM_SHIFT), all16);
    for (uint16_t pair = 0; pair < 2; ++pair) {
        RegTensor<half> even, odd;
        RegTensor<uint8_t> evenBytes, oddBytes;
        LoadAlign(even, rawK + (2 * pair) * S1Base);
        LoadAlign(odd, rawK + (2 * pair + 1) * S1Base);
        Sub(even, even, adjusted, all16);
        Sub(odd, odd, adjusted, all16);
        Cast<uint8_t, T, castTraitZero>(evenBytes, even, all16);
        Cast<uint8_t, T, castTraitOne>(oddBytes, odd, all16);
        Or(evenBytes, evenBytes, oddBytes, all8);
        StoreAlign<uint8_t, DataCopyMode::DATA_BLOCK_COPY>(dst + pair * 32, evenBytes, 5, all8);
    }
}

template <typename T, uint16_t S1Base = 128>
__aicore__ inline void computeHalfTilePscale(const LocalTensor<uint8_t>& dst, const LocalTensor<T>& rawK,
                                             const LocalTensor<T>& fixedGmax)
{
    computeHalfTilePscaleVF<T, S1Base>((__ubuf__ uint8_t*)dst.GetPhyAddr(), (__ubuf__ T*)rawK.GetPhyAddr(),
                                       (__ubuf__ T*)fixedGmax.GetPhyAddr());
}
#endif

#if CRA_KV_QUARTER_STREAM_ENABLE
// Two original 32-key groups; the same anchor and half/SAT/RINT operations.
template <typename T, uint16_t S1Base = 128>
__simd_vf__ inline void computeQuarterTilePscaleVF(__ubuf__ uint8_t* dst, __ubuf__ T* rawK, __ubuf__ T* fixedGmax)
{
    static_assert(S1Base == 128, "Quarter-tile PS requires m128/G2");
    MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg all8 = CreateMask<uint8_t, MaskPattern::ALL>();
    RegTensor<half> adjusted;
    LoadAlign(adjusted, fixedGmax);
    Adds(adjusted, adjusted, static_cast<half>(-125.0f + CRA_UNIFORM_SHIFT), all16);
    for (uint16_t pair = 0; pair < 1; ++pair) {
        RegTensor<half> even, odd;
        RegTensor<uint8_t> evenBytes, oddBytes;
        LoadAlign(even, rawK + (2 * pair) * S1Base);
        LoadAlign(odd, rawK + (2 * pair + 1) * S1Base);
        Sub(even, even, adjusted, all16);
        Sub(odd, odd, adjusted, all16);
        Cast<uint8_t, T, castTraitZero>(evenBytes, even, all16);
        Cast<uint8_t, T, castTraitOne>(oddBytes, odd, all16);
        Or(evenBytes, evenBytes, oddBytes, all8);
        StoreAlign<uint8_t, DataCopyMode::DATA_BLOCK_COPY>(dst + pair * 32, evenBytes, 5, all8);
    }
}

template <typename T, uint16_t S1Base = 128>
__aicore__ inline void computeQuarterTilePscale(const LocalTensor<uint8_t>& dst, const LocalTensor<T>& rawK,
                                                const LocalTensor<T>& fixedGmax)
{
    computeQuarterTilePscaleVF<T, S1Base>((__ubuf__ uint8_t*)dst.GetPhyAddr(), (__ubuf__ T*)rawK.GetPhyAddr(),
                                          (__ubuf__ T*)fixedGmax.GetPhyAddr());
}
#endif

template <bool clear_gmax, typename T, uint16_t S1Base = 128>
__aicore__ inline void computePscale(const LocalTensor<uint8_t>& mxscale1, const LocalTensor<uint8_t>& mxscale2,
                                     const LocalTensor<T>& ulmax1, const LocalTensor<T>& ulmax2,
                                     const LocalTensor<T>& umax1, const LocalTensor<T>& umax2,
                                     const LocalTensor<T>& fixedGmax, uint16_t firstLoop, uint16_t secondLoop)
{
    __ubuf__ uint8_t* mxscale1VF = (__ubuf__ uint8_t*)mxscale1.GetPhyAddr();
    __ubuf__ uint8_t* mxscale2VF = (__ubuf__ uint8_t*)mxscale2.GetPhyAddr();
    __ubuf__ T* ulmax1VF = (__ubuf__ T*)ulmax1.GetPhyAddr();
    __ubuf__ T* ulmax2VF = (__ubuf__ T*)ulmax2.GetPhyAddr();
    __ubuf__ T* umax1VF = (__ubuf__ T*)umax1.GetPhyAddr();
    __ubuf__ T* umax2VF = (__ubuf__ T*)umax2.GetPhyAddr();
    __ubuf__ T* fixedGmaxVF = (__ubuf__ T*)fixedGmax.GetPhyAddr();

    computePscaleVF<clear_gmax, T, S1Base>(mxscale1VF, mxscale2VF, ulmax1VF, ulmax2VF, umax1VF, umax2VF, fixedGmaxVF,
                                           firstLoop, secondLoop);
}
} // namespace Mxfp4Api
#endif // QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_VF_VF_COMPUTESCALE_DN_MXFP4_H_
