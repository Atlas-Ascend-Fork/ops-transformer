/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_M16_SPLIT_K_PRODUCER_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_M16_SPLIT_K_PRODUCER_H

#include "layout.h"
#include "../compute/mega_mhc_2bf16_compute.h"

namespace MegaMhc::Schedule::M16SplitK {

__simd_vf__ inline void PackPhiTwoPartVf(__ubuf__ float* src, __ubuf__ bfloat16_t* dst, uint16_t width)
{
    using namespace AscendC;
    Reg::MaskReg full = Compute::MaskForCount(Compute::kRegFloatLanes);
    Reg::RegTensor<float> upper;
    Reg::RegTensor<float> lower;
    Reg::RegTensor<float> zeroFloat;
    Reg::Duplicate(upper, Compute::kBf16MaxFinite, full);
    Reg::Duplicate(lower, -Compute::kBf16MaxFinite, full);
    Reg::Duplicate(zeroFloat, 0.0f, full);
    Reg::MaskReg all16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<int16_t> signedLanes;
    Reg::Arange(signedLanes, int16_t(0));
    auto& lanes = reinterpret_cast<Reg::RegTensor<uint16_t>&>(signedLanes);
    Reg::RegTensor<uint16_t> zero, one, mask15, parity, k, k16, block;
    Reg::MaskReg even;
    Reg::Duplicate(zero, uint16_t(0), all16);
    Reg::Duplicate(one, uint16_t(1), all16);
    Reg::Duplicate(mask15, uint16_t(15), all16);
    Reg::And(parity, lanes, one, all16);
    Reg::Compare<uint16_t, CMPMODE::EQ>(even, parity, zero, all16);
    Reg::ShiftRights(k, lanes, int16_t(1), all16);
    Reg::And(k16, k, mask15, all16);
    Reg::ShiftRights(block, k, int16_t(4), all16);
    Reg::RegTensor<uint16_t> block512, block256, idx48;
    Reg::ShiftLefts(block512, block, int16_t(9), all16);
    Reg::ShiftLefts(block256, block, int16_t(8), all16);
    Reg::Add(idx48, block512, block256, all16);
    Reg::Add(idx48, idx48, k16, all16);
#pragma clang loop unroll(disable)
    for (uint16_t side = 0U; side < static_cast<uint16_t>(width / 64U); ++side) {
#pragma clang loop unroll(disable)
        for (uint16_t row = 0U; row < 24U; ++row) {
            Reg::RegTensor<float> value;
            Reg::RegTensor<bfloat16_t> hi, mid;
            Reg::LoadAlign(value, src + row * width + side * 64U);
            Compute::SplitFp32PhiIntoTwoBf16(hi, mid, value, upper, lower, zeroFloat, full);
            Reg::Scatter(dst + side * 3072U + row * 16U, hi, idx48, even);
            Reg::Scatter(dst + side * 3072U + (row + 24U) * 16U, mid, idx48, even);
        }
    }
}

// Pack [hi, 256 * (phi - hi)] in low UB before Post. Only valid NZ columns go to L1.
template <bool LOCAL = false, bool SYNC_PHI_WITH_COEF = false>
__aicore__ inline void PackTwoPartSlice(__gm__ float* phi, uint32_t k, uint32_t cols, uint32_t l1,
                                        AscendC::TEventID loaded, AscendC::TEventID packed)
{
    constexpr uint32_t rowBytes = kProjectionColumns * sizeof(float);
    const uint32_t pitch = (cols + 63U) & ~63U;
    const uint32_t phiBytes = pitch * rowBytes;
    const bool useFixUb = LOCAL && phiBytes <= 2U * LocalFixSlotBytes;
    static_assert(LocalOutUb + 2U * LocalFixSlotBytes <= LocalRowUb);
    auto* input = reinterpret_cast<__ubuf__ float*>(uint64_t(useFixUb ? LocalOutUb : 0U));
    auto* nz = reinterpret_cast<__ubuf__ bfloat16_t*>(uint64_t(useFixUb ? 0U : phiBytes));
    constexpr uint32_t slices = LOCAL ? HEAD_COUNT / AIV_PER_AIC : 1U;
    const uint32_t width = cols / slices;
    for (uint32_t i = 0; i < slices; ++i) {
        CopyGmToUb(input + i * width, phi + i * (k / HEAD_COUNT), kProjectionColumns, width * sizeof(float),
                   (k - width) * sizeof(float), (pitch - width) / 8U);
    }
    FenceId<AscendC::HardEvent::MTE2_V>(loaded);
    asc_vf_call<PackPhiTwoPartVf>(input, nz, static_cast<uint16_t>(pitch));
    FenceId<AscendC::HardEvent::V_MTE3>(packed);
    CopyUbToL1(reinterpret_cast<__cbuf__ uint16_t*>(uint64_t(l1)), reinterpret_cast<__ubuf__ uint16_t*>(nz), 1U,
               static_cast<uint16_t>(cols * rowBytes / 32U), 0U, 0U);
    if (!SYNC_PHI_WITH_COEF && !useFixUb) {
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

template <typename FnT, bool TWO_PARTS, bool COMPACT, bool WITH_MID, bool SKIP_RMS0>
class Producer {
public:
    static constexpr bool LOCAL = COMPACT && !WITH_MID;
    static constexpr uint32_t PHI_PARTS = TWO_PARTS ? 2U : 3U;
    static constexpr uint32_t PHI_ACTIVE_COLS = PHI_PARTS * kProjectionColumns;
    static constexpr uint32_t PHI_COLS = TWO_PARTS ? PhiColumns2 : PhiColumns3;
    static constexpr uint32_t PRE_FIX_ROW_FLOATS = TWO_PARTS ? 64U : 128U;
    static constexpr bool OFFLINE = AscendC::IsSameType<FnT, bfloat16_t>::value;
    static constexpr bool ONLINE_FP32_FN = !OFFLINE && !TWO_PARTS;
    static constexpr uint32_t PhiStepBytes = PreBaseK * PHI_COLS * sizeof(uint16_t);
    static constexpr uint32_t PhiStageBase = PreUbBase + 2U * PhiStepBytes;
    static constexpr uint32_t PhiStageBytes = ONLINE_FP32_FN ? PHI_ACTIVE_COLS * PhiStride * sizeof(uint16_t) : 0U;
    static constexpr uint32_t PhiBankBytes =
        kProjectionColumns * PhiStride * (ONLINE_FP32_FN ? sizeof(float) : 3U * sizeof(uint16_t));
    static constexpr uint32_t PhiInputBase = PreUbBase + PhiBytes - 2U * PhiBankBytes;
    static_assert(PhiInputBase >= PhiStageBase + PhiStageBytes);
    static_assert(PhiInputBase % UbAlign == 0U && PhiBankBytes % UbAlign == 0U);

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR postMix, GM_ADDR combResMix, GM_ADDR rmsNorm0Weight,
                                GM_ADDR gammaMid, GM_ADDR newResidual, GM_ADDR fn, __gm__ uint8_t* workspace,
                                __gm__ const MegaMhcTilingData* t)
    {
        state_.Init<COMPACT, LOCAL>(t);
        subIdx_ = AscendC::GetSubBlockIdx();
        normEps_ = t->normEps;
        xGm_ = reinterpret_cast<__gm__ bfloat16_t*>(x);
        postMixGm_ = reinterpret_cast<__gm__ float*>(postMix);
        combResMixGm_ = reinterpret_cast<__gm__ float*>(combResMix);
        fnGm_ = reinterpret_cast<__gm__ FnT*>(fn);
        gammaMidGm_ = reinterpret_cast<__gm__ float*>(gammaMid);
        gamma0Gm_ = reinterpret_cast<__gm__ float*>(rmsNorm0Weight);
        newResidualGm_ = reinterpret_cast<__gm__ bfloat16_t*>(newResidual);
        partialMmGm_ = reinterpret_cast<__gm__ float*>(workspace + PartialOffset<COMPACT>(t));
        gramGm_ = reinterpret_cast<__gm__ float*>(workspace);
    }

    __aicore__ inline void Prepare(const VectorEvents& events)
    {
        if constexpr (TWO_PARTS && !OFFLINE) {
            const uint32_t cols = state_.preKSpan / AIV_PER_AIC;
            if constexpr (!LOCAL) {
                if (cols % 64U != 0U) {
                    ZeroUbWords(reinterpret_cast<__ubuf__ uint32_t*>(0ULL),
                                kProjectionColumns * AlignUpBytes(cols, 64U));
                    FenceId<AscendC::HardEvent::V_MTE2>(events.vToMte2[0]);
                }
            }
            const uint32_t offset = state_.preKFirst + subIdx_ * (LOCAL ? 2U * state_.hiddenDim : cols);
            PackTwoPartSlice<LOCAL>(fnGm_ + offset, state_.hiddenDim * HEAD_COUNT, cols,
                                    subIdx_ * cols * PHI_COLS * sizeof(bfloat16_t), events.mte2ToV[0],
                                    events.vToMte3[0]);
        }
        if constexpr (LOCAL) {
            ProducePanel(events);
            FenceId<AscendC::HardEvent::V_MTE2>(events.vToMte2[1]);
            AscendC::CrossCoreSetFlag<SYNC_MODE_ALL_AIV, PIPE_MTE3>(X2_GM_MTE3_TO_MTE2_FLAG);
        } else {
            RunPostAndPackPhi(events);
        }
        AscendC::CrossCoreSetFlag<SYNC_MODE_PAIR_1C2V, PIPE_V>(PRE_V_TO_FIX_FLAG);
        if (!LOCAL && state_.preShard == 0U) {
            LoadAndReducePreGram(events);
        }
    }

    __aicore__ inline void Publish(const VectorEvents& events)
    {
        CompressAndWritePreGroup(events);
        AscendC::PipeBarrier<PIPE_MTE3>();
        AscendC::CrossCoreSetFlag<SYNC_MODE_ALL_AIV, PIPE_MTE3>(PRE_PARTIAL_MTE3_TO_MTE2_FLAG);
        AscendC::CrossCoreWaitFlag<SYNC_MODE_ALL_AIV, PIPE_MTE2>(PRE_PARTIAL_MTE3_TO_MTE2_FLAG);
    }

private:
    __simd_vf__ static inline void ZeroUbWordsVf(__ubuf__ uint32_t* dstUb, uint16_t numBlocks16)
    {
        using namespace AscendC;
        Reg::MaskReg maskAll = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
        Reg::RegTensor<uint32_t> zeros;
        Reg::Duplicate(zeros, 0U, maskAll);
        for (uint16_t blk = 0U; blk < numBlocks16; ++blk) {
            Reg::StoreAlign(dstUb + static_cast<uint32_t>(blk) * 64U, zeros, maskAll);
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }

    __aicore__ inline void ZeroUbWords(__ubuf__ uint32_t* dstUb, uint32_t numWords)
    {
        const uint16_t numBlocks16 = static_cast<uint16_t>((numWords + 63U) >> 6U);
        asc_vf_call<ZeroUbWordsVf>(dstUb, numBlocks16);
    }

    static __simd_callee__ inline void StoreRho(__ubuf__ float* rho, AscendC::Reg::RegTensor<float>& even,
                                                AscendC::Reg::RegTensor<float>& odd, float invD, float eps,
                                                AscendC::Reg::MaskReg& full)
    {
        using namespace AscendC;
        uint32_t lane = 1U;
        auto single = Reg::UpdateMask<float>(lane);
        Reg::RegTensor<float> total, invRms, one;
        Reg::Duplicate(one, 1.0f, single);
        Reg::Add(even, even, odd, full);
        Reg::Reduce<Reg::ReduceType::SUM>(total, even, full);
        Reg::Muls(invRms, total, invD, single);
        Reg::Adds(invRms, invRms, eps, single);
        Reg::Sqrt(invRms, invRms, single);
        Reg::Div(invRms, one, invRms, single);
        Reg::Store<float>(rho, invRms, 1U);
    }

    template <bool GROUPED>
    __simd_vf__ static inline void ComputeRms0Vf(__ubuf__ bfloat16_t* x, __ubuf__ float* rho, float invD,
                                                 uint32_t stride, uint16_t blocks, float eps)
    {
        using namespace AscendC;
        auto full = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::RegTensor<float> e0, o0, e1, o1, e2, o2, e3, o3;
        Reg::Duplicate(e0, 0.0f, full);
        Reg::Duplicate(o0, 0.0f, full);
        if constexpr (GROUPED) {
            Reg::Duplicate(e1, 0.0f, full);
            Reg::Duplicate(o1, 0.0f, full);
            Reg::Duplicate(e2, 0.0f, full);
            Reg::Duplicate(o2, 0.0f, full);
            Reg::Duplicate(e3, 0.0f, full);
            Reg::Duplicate(o3, 0.0f, full);
        }
        for (uint16_t block = 0; block < blocks; ++block) {
            auto* col = x + static_cast<uint32_t>(block) * 128U;
            SumSquares(col, e0, o0, full);
            if constexpr (GROUPED) {
                SumSquares(col + stride, e1, o1, full);
                SumSquares(col + 2U * stride, e2, o2, full);
                SumSquares(col + 3U * stride, e3, o3, full);
            }
        }
        StoreRho(rho, e0, o0, invD, eps, full);
        if constexpr (GROUPED) {
            StoreRho(rho + GramFloats, e1, o1, invD, eps, full);
            StoreRho(rho + 2U * GramFloats, e2, o2, invD, eps, full);
            StoreRho(rho + 3U * GramFloats, e3, o3, invD, eps, full);
        }
    }

    template <bool GROUPED>
    __aicore__ inline void ComputeRms0(__ubuf__ bfloat16_t* x, __ubuf__ float* rho, float invD, uint32_t stride)
    {
        const uint16_t blocks = static_cast<uint16_t>(state_.hiddenDim / 128U);
        asc_vf_call<ComputeRms0Vf<GROUPED>>(x, rho, invD, stride, blocks, normEps_);
    }

    __simd_vf__ static inline void PackPhiStepOnlineFp32Vf(__ubuf__ float* phiInUb, __ubuf__ bfloat16_t* hiPlaneUb,
                                                           __ubuf__ bfloat16_t* midPlaneUb,
                                                           __ubuf__ bfloat16_t* lowPlaneUb, uint16_t phiVecCount16)
    {
        using namespace AscendC;
        uint32_t lanes64 = 64U;
        Reg::MaskReg fullF32 = Reg::UpdateMask<float>(lanes64);
        Reg::MaskReg allU16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
        Reg::RegTensor<float> upper, lower, zero, restored, rem, val;
        Reg::RegTensor<bfloat16_t> hiBf16, midBf16, lowBf16;
        Reg::Duplicate(upper, MegaMhc::Compute::kBf16MaxFinite, fullF32);
        Reg::Duplicate(lower, -MegaMhc::Compute::kBf16MaxFinite, fullF32);
        Reg::Duplicate(zero, 0.0f, fullF32);
        for (uint16_t vecIdx = 0U; vecIdx < phiVecCount16; ++vecIdx) {
            const uint32_t elemOffset = static_cast<uint32_t>(vecIdx) * 64U;
            Reg::LoadAlign(val, phiInUb + elemOffset);
            if constexpr (TWO_PARTS) {
                MegaMhc::Compute::SplitFp32PhiIntoTwoBf16(hiBf16, midBf16, val, upper, lower, zero, fullF32);
                Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(hiPlaneUb + elemOffset, hiBf16, fullF32);
                Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(midPlaneUb + elemOffset, midBf16, fullF32);
            } else {
                MegaMhc::Compute::CastBf16HighPart(hiBf16, val, upper, lower, fullF32);
                Reg::Cast<float, bfloat16_t, CAST_EVEN_TO_F32>(restored, hiBf16, allU16);
                Reg::Sub(rem, val, restored, fullF32);
                Reg::Muls(rem, rem, 256.0f, fullF32);
                Reg::Cast<bfloat16_t, float, CAST_F32_TO_EVEN>(midBf16, rem, fullF32);

                Reg::Cast<float, bfloat16_t, CAST_EVEN_TO_F32>(restored, midBf16, allU16);
                Reg::Sub(rem, rem, restored, fullF32);
                Reg::Muls(rem, rem, 256.0f, fullF32);
                Reg::Cast<bfloat16_t, float, CAST_F32_TO_EVEN>(lowBf16, rem, fullF32);

                Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(hiPlaneUb + elemOffset, hiBf16, fullF32);
                Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(midPlaneUb + elemOffset, midBf16, fullF32);
                Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(lowPlaneUb + elemOffset, lowBf16, fullF32);
            }
        }
    }

    __aicore__ inline void PackPhiStepOnlineFp32(__ubuf__ float* phiInUb, __ubuf__ bfloat16_t* phiStageUb,
                                                 uint32_t phiStageRowElems)
    {
        __ubuf__ bfloat16_t* hiPlaneUb = phiStageUb;
        __ubuf__ bfloat16_t* midPlaneUb = phiStageUb + kProjectionColumns * phiStageRowElems;
        __ubuf__ bfloat16_t* lowPlaneUb = phiStageUb + 2U * kProjectionColumns * phiStageRowElems;
        const uint16_t phiVecCount16 = static_cast<uint16_t>((kProjectionColumns * phiStageRowElems) >> 6U);
        asc_vf_call<PackPhiStepOnlineFp32Vf>(phiInUb, hiPlaneUb, midPlaneUb, lowPlaneUb, phiVecCount16);
    }

    __simd_vf__ static inline void TransposePhiStepToZnUbVf(__ubuf__ bfloat16_t* phiStageUb,
                                                            __ubuf__ bfloat16_t* phiZnUb, uint32_t phiStageRowElems,
                                                            uint16_t baseKFractals16, uint32_t stageStrideBlocks)
    {
        constexpr uint16_t activeColGroups16 = static_cast<uint16_t>(PHI_ACTIVE_COLS >> 3U);
        constexpr uint16_t totalColGroups16 = static_cast<uint16_t>(PHI_COLS >> 3U);
        using namespace AscendC;
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        Reg::MaskReg allBf16 = Reg::CreateMask<bfloat16_t, Reg::MaskPattern::ALL>();
        Reg::MaskReg allU32 = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
        Reg::RegTensor<uint32_t> zeroU32;
        if constexpr (!TWO_PARTS) {
            Reg::Duplicate(zeroU32, 0U, allU32);
        }
        for (uint16_t kBlk = 0U; kBlk < baseKFractals16; ++kBlk) {
            __ubuf__ bfloat16_t* dstBlk =
                phiZnUb + static_cast<uint32_t>(kBlk) * static_cast<uint32_t>(totalColGroups16) * 128U;
            for (uint16_t colGroup = 0U; colGroup < activeColGroups16; ++colGroup) {
                __ubuf__ bfloat16_t* srcPtr = phiStageUb + static_cast<uint32_t>(colGroup) * 8U * phiStageRowElems +
                                              static_cast<uint32_t>(kBlk) * 16U;
                Reg::RegTensor<bfloat16_t> blockVec;
                Reg::LoadAlign<bfloat16_t, Reg::DataCopyMode::DATA_BLOCK_COPY>(blockVec, srcPtr, stageStrideBlocks,
                                                                               allBf16);
                Reg::StoreAlign(dstBlk + static_cast<uint32_t>(colGroup) * 128U, blockVec, allBf16);
            }
            if constexpr (!TWO_PARTS) {
                Reg::StoreAlign(reinterpret_cast<__ubuf__ uint32_t*>(dstBlk + activeColGroups16 * 128U), zeroU32,
                                allU32);
            }
        }
    }

    __aicore__ inline void TransposePhiStepToZnUb(__ubuf__ bfloat16_t* phiStageUb, __ubuf__ bfloat16_t* phiZnUb,
                                                  uint32_t phiStageRowElems, uint32_t stepK)
    {
        const uint16_t baseKFractals16 = static_cast<uint16_t>(stepK >> 4U);
        const uint32_t stageStrideBlocks = phiStageRowElems >> 4U;
        asc_vf_call<TransposePhiStepToZnUbVf>(phiStageUb, phiZnUb, phiStageRowElems, baseKFractals16,
                                              stageStrideBlocks);
    }

    __simd_vf__ static inline void PackHresGroup4Vf(__ubuf__ float* rawHres4Ub, __ubuf__ bfloat16_t* coefOutUb)
    {
        using namespace AscendC;
        uint32_t lanes64 = 64U;
        uint32_t u32Lanes64 = 64U;
        Reg::MaskReg full = Reg::UpdateMask<float>(lanes64);
        Reg::MaskReg fullU32 = Reg::UpdateMask<uint32_t>(u32Lanes64);
        Reg::MaskReg allU16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
        Reg::RegTensor<int32_t> signedLanes;
        Reg::Arange(signedLanes, 0);
        auto& lanes = reinterpret_cast<Reg::RegTensor<uint32_t>&>(signedLanes);
        Reg::RegTensor<uint32_t> mask3, mask15, head, col, colToken, inHead, baseIndex;
        Reg::Duplicate(mask3, 3U, fullU32);
        Reg::Duplicate(mask15, 15U, fullU32);
        Reg::ShiftRights(head, lanes, static_cast<int16_t>(4), fullU32);
        Reg::And(col, lanes, mask15, fullU32);
        Reg::ShiftRights(colToken, col, static_cast<int16_t>(2), fullU32);
        Reg::And(inHead, col, mask3, fullU32);
        Reg::ShiftLefts(inHead, inHead, static_cast<int16_t>(2), fullU32);
        Reg::Add(baseIndex, inHead, head, fullU32);

        constexpr uint16_t kBlocks16 = 4U;
        constexpr uint16_t kParts16 = 3U;
        for (uint16_t block = 0U; block < kBlocks16; ++block) {
            Reg::RegTensor<uint32_t> tokenVec, index;
            Reg::MaskReg validDiag;
            Reg::Duplicate(tokenVec, static_cast<uint32_t>(block), fullU32);
            Reg::Compare<uint32_t, AscendC::CMPMODE::EQ>(validDiag, colToken, tokenVec, fullU32);
            Reg::Adds(index, baseIndex, static_cast<uint32_t>(block) * 16U, fullU32);

            Reg::RegTensor<float> value;
            Reg::Gather(value, rawHres4Ub, index, validDiag);
            for (uint16_t part = 0U; part < kParts16; ++part) {
                Reg::RegTensor<bfloat16_t> rounded;
                Reg::RegTensor<float> restored;
                Reg::Cast<bfloat16_t, float, CAST_F32_TO_EVEN>(rounded, value, full);
                Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(coefOutUb + part * 256U + block * 64U,
                                                                           rounded, full);
                Reg::Cast<float, bfloat16_t, CAST_EVEN_TO_F32>(restored, rounded, allU16);
                Reg::Sub(value, value, restored, full);
            }
        }
    }

    __aicore__ inline void PackHresGroup4(__ubuf__ float* rawHres4Ub, __ubuf__ bfloat16_t* coefOutUb)
    {
        asc_vf_call<PackHresGroup4Vf>(rawHres4Ub, coefOutUb);
    }

    static __simd_callee__ inline void StorePanelHead(__ubuf__ uint16_t* nd, __ubuf__ uint16_t* nz,
                                                      AscendC::Reg::RegTensor<bfloat16_t>& values,
                                                      AscendC::Reg::MaskReg& mask)
    {
        using namespace AscendC;
        Reg::RegTensor<uint16_t> packed, unused;
        auto& bits = reinterpret_cast<Reg::RegTensor<uint16_t>&>(values);
        Reg::DeInterleave(packed, unused, bits, bits);
        Reg::StoreAlign(nd, packed, mask);
        Reg::StoreAlign<uint16_t, Reg::DataCopyMode::DATA_BLOCK_COPY>(nz, packed, HalfPanel, mask);
    }

    __simd_vf__ static inline void ZeroStageGramVf(__ubuf__ float* gramStageUb)
    {
        using namespace AscendC;
        uint32_t lane1 = 1U;
        Reg::MaskReg maskOne = Reg::UpdateMask<float>(lane1);
        Reg::RegTensor<float> zeroOne;
        Reg::Duplicate(zeroOne, 0.0f, maskOne);
        for (uint16_t tok = 0U; tok < static_cast<uint16_t>(StageRows); ++tok) {
            Reg::Store<float>(gramStageUb + tok, zeroOne, 1U);
        }
    }

    template <bool STRIPE>
    __simd_vf__ static inline void AddH0Stage4TokensVf(
        __ubuf__ float* fixResUb, __ubuf__ bfloat16_t* xSliceUb, __ubuf__ float* gamma0SliceUb, __ubuf__ float* rhoUb,
        __ubuf__ float* postMixUb, __ubuf__ bfloat16_t* x2PanelUb, __ubuf__ float* gramStageUb, uint32_t stageRowOffset,
        uint16_t validTok16, uint32_t rhoTokStride, uint32_t tileCols, uint32_t validCols, uint16_t tiles16,
        uint16_t blocks16, uint32_t xRowStride, uint32_t outHeadRows, uint32_t outRowStride, uint32_t separation)
    {
        const uint32_t dTile = tileCols;
        const uint32_t x2HeadRowElems = outRowStride;
        using namespace AscendC;
        if constexpr (!ONLINE_FP32_FN) {
            Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        }
        uint32_t lanes64 = 64U;
        Reg::MaskReg full = Reg::UpdateMask<float>(lanes64);
        Reg::MaskReg allBf16 = Reg::CreateMask<bfloat16_t, Reg::MaskPattern::ALL>();
        uint32_t lanes16 = 64U;
        Reg::MaskReg packedMask = Reg::UpdateMask<uint16_t>(lanes16);
        for (uint16_t tok = 0U; tok < validTok16; ++tok) {
            Reg::RegTensor<float> rhoVec, post0, post1, post2, post3, gramAcc;
            if constexpr (!SKIP_RMS0) {
                Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(rhoVec, rhoUb + tok * rhoTokStride);
            }
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(post0, postMixUb + tok * HEAD_COUNT + 0U);
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(post1, postMixUb + tok * HEAD_COUNT + 1U);
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(post2, postMixUb + tok * HEAD_COUNT + 2U);
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(post3, postMixUb + tok * HEAD_COUNT + 3U);
            Reg::Duplicate(gramAcc, 0.0f, full);

            __ubuf__ float* resTok = nullptr;
            if constexpr (LOCAL) {
                resTok = fixResUb + (tok / StageRows) * (LocalFixSlotBytes / sizeof(float)) +
                         (tok % StageRows) * HEAD_COUNT * dTile;
            } else {
                resTok = fixResUb + tok * HEAD_COUNT * dTile;
            }
            __ubuf__ bfloat16_t* xTok = xSliceUb + tok * xRowStride;
            for (uint16_t tile = 0U; tile < tiles16; ++tile) {
                for (uint16_t blk = 0U; blk < blocks16; ++blk) {
                    const uint32_t lane = static_cast<uint32_t>(blk) * 64U;
                    const uint32_t col = lane + tile * (tileCols / 2U);
                    Reg::RegTensor<bfloat16_t> inBf16, hBf16;
                    Reg::RegTensor<float> hVal;
                    const uint32_t off = lane + tile * separation;
                    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(inBf16, xTok + off);
                    Reg::Cast<float, bfloat16_t, CAST_EVEN_TO_F32>(hVal, inBf16, allBf16);
                    if constexpr (!SKIP_RMS0) {
                        Reg::RegTensor<float> gammaVec;
                        Reg::LoadAlign(gammaVec, gamma0SliceUb + off);
                        Reg::Mul(hVal, hVal, rhoVec, full);
                        Reg::Mul(hVal, hVal, gammaVec, full);
                        Reg::Cast<bfloat16_t, float, CAST_F32_TO_ODD>(hBf16, hVal, full);
                        hVal = reinterpret_cast<Reg::RegTensor<float>&>(hBf16);
                    }
                    Reg::RegTensor<float> r0, r1, r2, r3;
                    Reg::RegTensor<bfloat16_t> o0, o1, o2, o3;
                    Reg::LoadAlign(r0, resTok + 0U * dTile + col);
                    Reg::LoadAlign(r1, resTok + 1U * dTile + col);
                    Reg::LoadAlign(r2, resTok + 2U * dTile + col);
                    Reg::LoadAlign(r3, resTok + 3U * dTile + col);
                    Reg::MulAddDst(r0, hVal, post0, full);
                    Reg::MulAddDst(r1, hVal, post1, full);
                    Reg::MulAddDst(r2, hVal, post2, full);
                    Reg::MulAddDst(r3, hVal, post3, full);
                    Reg::Cast<bfloat16_t, float, CAST_F32_TO_EVEN>(o0, r0, full);
                    Reg::Cast<bfloat16_t, float, CAST_F32_TO_EVEN>(o1, r1, full);
                    Reg::Cast<bfloat16_t, float, CAST_F32_TO_EVEN>(o2, r2, full);
                    Reg::Cast<bfloat16_t, float, CAST_F32_TO_EVEN>(o3, r3, full);
                    if constexpr (LOCAL) {
                        auto* base = reinterpret_cast<__ubuf__ uint16_t*>(x2PanelUb);
                        auto* nd = base + tok * HEAD_COUNT * dTile + stageRowOffset + col;
                        auto* nz = base + HEAD_COUNT * HalfPanel * dTile +
                                   (stageRowOffset * HEAD_COUNT + col) * HalfPanel + tok * 16U;
                        const uint32_t stride = validCols * HalfPanel;
                        StorePanelHead(nd, nz, o0, packedMask);
                        StorePanelHead(nd + dTile, nz + stride, o1, packedMask);
                        StorePanelHead(nd + 2U * dTile, nz + 2U * stride, o2, packedMask);
                        StorePanelHead(nd + 3U * dTile, nz + 3U * stride, o3, packedMask);
                    } else {
                        uint32_t stride = 0U;
                        uint32_t start = 0U;
                        if constexpr (STRIPE) {
                            stride = tileCols / 2U;
                            start = (tile * StageRows + tok) * HEAD_COUNT * stride;
                        } else {
                            stride = outHeadRows * x2HeadRowElems;
                            start = (stageRowOffset + tok) * x2HeadRowElems;
                        }
                        auto* row = x2PanelUb + start + lane;
                        Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(row, o0, full);
                        Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(row + stride, o1, full);
                        Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(row + 2U * stride, o2, full);
                        Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(row + 3U * stride, o3, full);
                    }
                    Reg::Cast<float, bfloat16_t, CAST_EVEN_TO_F32>(r0, o0, allBf16);
                    Reg::Cast<float, bfloat16_t, CAST_EVEN_TO_F32>(r1, o1, allBf16);
                    Reg::Cast<float, bfloat16_t, CAST_EVEN_TO_F32>(r2, o2, allBf16);
                    Reg::Cast<float, bfloat16_t, CAST_EVEN_TO_F32>(r3, o3, allBf16);
                    Reg::MulAddDst(gramAcc, r0, r0, full);
                    Reg::MulAddDst(gramAcc, r1, r1, full);
                    Reg::MulAddDst(gramAcc, r2, r2, full);
                    Reg::MulAddDst(gramAcc, r3, r3, full);
                }
            }
            Reg::RegTensor<float> tokGramSq;
            Reg::Reduce<AscendC::ReduceType::SUM>(tokGramSq, gramAcc, full);
            if constexpr (!ONLINE_FP32_FN) {
                Reg::RegTensor<float> oldGram;
                Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(oldGram, gramStageUb + tok * GramFloats);
                Reg::Add(tokGramSq, oldGram, tokGramSq, full);
                Reg::Store<float>(gramStageUb + tok * GramFloats, tokGramSq, 1U);
            } else {
                Reg::Store<float>(gramStageUb + tok, tokGramSq, 1U);
            }
        }
    }

    template <bool STRIPE = false>
    __aicore__ inline void AddH0Stage4Tokens(__ubuf__ float* fixResUb, __ubuf__ bfloat16_t* xSliceUb,
                                             __ubuf__ float* gamma0SliceUb, __ubuf__ float* rhoUb,
                                             __ubuf__ float* postMixUb, __ubuf__ bfloat16_t* x2PanelUb,
                                             __ubuf__ float* gramStageUb, uint32_t stageRowOffset,
                                             uint32_t validStageTokens, uint32_t rhoTokStride, uint32_t tileCols,
                                             uint32_t validCols, uint32_t xRowStride, uint32_t outHeadRows,
                                             uint32_t outRowStride, uint32_t separation = 0U)
    {
        if (ONLINE_FP32_FN && validStageTokens < StageRows) {
            asc_vf_call<ZeroStageGramVf>(gramStageUb);
        }
        const uint16_t validTok16 = static_cast<uint16_t>(validStageTokens);
        const uint16_t fullBlocks16 = static_cast<uint16_t>(validCols >> 6U);
        constexpr uint16_t tiles16 = STRIPE ? 2U : 1U;
        const uint16_t blocks16 = fullBlocks16 / tiles16;
        asc_vf_call<AddH0Stage4TokensVf<STRIPE>>(
            fixResUb, xSliceUb, gamma0SliceUb, rhoUb, postMixUb, x2PanelUb, gramStageUb, stageRowOffset, validTok16,
            rhoTokStride, tileCols, validCols, tiles16, blocks16, xRowStride, outHeadRows, outRowStride, separation);
    }

    __simd_vf__ static inline void AccumulateWaveGramVf(__ubuf__ float* gramWaveLinesUb, __ubuf__ float* gramStageUb,
                                                        uint16_t validTok16)
    {
        using namespace AscendC;
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        uint32_t lane1 = 1U;
        Reg::MaskReg maskOne = Reg::UpdateMask<float>(lane1);
        for (uint16_t tok = 0U; tok < validTok16; ++tok) {
            Reg::RegTensor<float> prevVal;
            Reg::RegTensor<float> stageVal;
            Reg::Load(prevVal, gramWaveLinesUb + static_cast<uint32_t>(tok) * GramFloats);
            Reg::Load(stageVal, gramStageUb + tok);
            Reg::Add(prevVal, prevVal, stageVal, maskOne);
            Reg::Store<float>(gramWaveLinesUb + static_cast<uint32_t>(tok) * GramFloats, prevVal, 1U);
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }

    __aicore__ inline void AccumulateWaveGram(__ubuf__ float* gramWaveLinesUb, __ubuf__ float* gramStageUb,
                                              uint32_t subValidTokens)
    {
        const uint16_t validTok16 = static_cast<uint16_t>(subValidTokens);
        asc_vf_call<AccumulateWaveGramVf>(gramWaveLinesUb, gramStageUb, validTok16);
    }

    __aicore__ inline void WriteStageX2ToGm(uint32_t subTokenBase, uint32_t subValidTokens, uint32_t colOffset,
                                            uint32_t validStageD, __ubuf__ bfloat16_t* x2TileUb)
    {
        if (subValidTokens == 0U || validStageD == 0U) {
            return;
        }
        const uint32_t hiddenDim = state_.hiddenDim;
        const uint32_t flattenedK = (state_.hiddenDim << 2U);
        const uint32_t frontDTile = WITH_MID ? state_.frontDSpan : state_.frontDTile;
        const int64_t srcGapBlocks = static_cast<int64_t>(((frontDTile - validStageD) * 2U) >> 5U);
        const int64_t dstGapBytes = static_cast<int64_t>((flattenedK - validStageD) * 2U);
        for (uint32_t head = 0U; head < HEAD_COUNT; ++head) {
            const uint64_t dstGmOffset =
                static_cast<uint64_t>(subTokenBase) * flattenedK + head * hiddenDim + state_.dColStart + colOffset;
            CopyUbToGm(newResidualGm_ + dstGmOffset, x2TileUb + head * StageRows * frontDTile,
                       static_cast<uint16_t>(subValidTokens), validStageD * 2U, srcGapBlocks, dstGapBytes);
        }
    }

    __aicore__ inline void CopyPhiStepGmToUb(uint32_t step, uint32_t phiPingPongIndex)
    {
        const uint32_t stepKOffset = step * PreBaseK;
        const uint32_t preKSpan = state_.preKSpan;
        const uint32_t stepK = ClampExtent(stepKOffset, PreBaseK, preKSpan);
        if (stepK == 0U) {
            return;
        }
        const uint64_t fnColOffset = static_cast<uint64_t>(state_.preKFirst) + stepKOffset;
        if constexpr (ONLINE_FP32_FN) {
            __ubuf__ float* phiInUb =
                reinterpret_cast<__ubuf__ float*>(uint64_t(PhiInputBase + phiPingPongIndex * PhiBankBytes));
            const int64_t dstGapBlocks = static_cast<int64_t>(((PhiStride - stepK) * 4U) >> 5U);
            CopyGmToUb(phiInUb, fnGm_ + fnColOffset, static_cast<uint16_t>(kProjectionColumns), stepK * 4U,
                       static_cast<int64_t>(((state_.hiddenDim << 2U) - stepK) * 4U), dstGapBlocks);
        } else if constexpr (OFFLINE) {
            __ubuf__ bfloat16_t* phiInBf16Ub =
                reinterpret_cast<__ubuf__ bfloat16_t*>(uint64_t(PhiInputBase + phiPingPongIndex * PhiBankBytes));
            const uint32_t flattenedK = state_.hiddenDim << 2U;
            const uint64_t planeStride = static_cast<uint64_t>(kProjectionColumns) * flattenedK;
            const int64_t dstGapBlocks = static_cast<int64_t>(((PhiStride - stepK) * 2U) >> 5U);
            for (uint32_t plane = 0U; plane < 3U; ++plane) {
                CopyGmToUb(phiInBf16Ub + plane * kProjectionColumns * PhiStride,
                           fnGm_ + plane * planeStride + fnColOffset, static_cast<uint16_t>(kProjectionColumns),
                           stepK * 2U, static_cast<int64_t>((flattenedK - stepK) * 2U), dstGapBlocks);
            }
        }
    }

    __aicore__ inline uint32_t IssuePhiPrefetch(const VectorEvents& events, uint32_t firstStep, uint32_t localSteps)
    {
        if (localSteps == 0U) {
            return 0U;
        }
        ZeroUbWords(reinterpret_cast<__ubuf__ uint32_t*>(uint64_t(PhiInputBase)), (2U * PhiBankBytes) >> 2U);
        FenceId<AscendC::HardEvent::V_MTE2>(events.vToMte2[0]);

        CopyPhiStepGmToUb(firstStep, 0U);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(events.mte2ToV[0]);
        if (localSteps >= 2U) {
            CopyPhiStepGmToUb(firstStep + 1U, 1U);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(events.mte2ToV[1]);
            return 2U;
        }
        return 1U;
    }

    __aicore__ inline void PackPrePhiToL1(const VectorEvents& events, uint32_t firstStep, uint32_t localSteps,
                                          uint32_t prefetchedSteps)
    {
        if (localSteps == 0U) {
            AscendC::CrossCoreSetFlag<SYNC_MODE_PAIR_1C2V, PIPE_MTE3>(PHI_MTE3_TO_MTE1_FLAG);
            return;
        }
        uint32_t activePrefetched = prefetchedSteps;
        if (activePrefetched == 0U) {
            activePrefetched = IssuePhiPrefetch(events, firstStep, 1U);
        }

        for (uint32_t localIdx = 0U; localIdx < localSteps; ++localIdx) {
            const uint32_t step = firstStep + localIdx;
            const uint32_t phiPingPongIndex = localIdx & 1U;
            if ((localIdx + 1U < localSteps) && (localIdx + 1U >= activePrefetched)) {
                const uint32_t nextPhiPingPongIndex = (localIdx + 1U) & 1U;
                if (localIdx + 1U >= 2U) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(events.vToMte2[nextPhiPingPongIndex]);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(events.mte3ToV[nextPhiPingPongIndex]);
                }
                CopyPhiStepGmToUb(firstStep + localIdx + 1U, nextPhiPingPongIndex);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(events.mte2ToV[nextPhiPingPongIndex]);
            }

            const AscendC::TEventID curMte2ToV = events.mte2ToV[phiPingPongIndex];
            const AscendC::TEventID curVToMte2 = events.vToMte2[phiPingPongIndex];
            const AscendC::TEventID curVToMte3 = events.vToMte3[phiPingPongIndex];
            const AscendC::TEventID curMte3ToV = events.mte3ToV[phiPingPongIndex];
            const uint32_t stepK = ClampExtent(step * PreBaseK, PreBaseK, state_.preKSpan);
            const uint32_t stepPhiBytes = stepK * PHI_COLS * 2U;
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(curMte2ToV);
            __ubuf__ bfloat16_t* phiZnUb =
                reinterpret_cast<__ubuf__ bfloat16_t*>(uint64_t(PreUbBase + phiPingPongIndex * PhiStepBytes));
            if constexpr (ONLINE_FP32_FN) {
                __ubuf__ float* phiInUb =
                    reinterpret_cast<__ubuf__ float*>(uint64_t(PhiInputBase + phiPingPongIndex * PhiBankBytes));
                __ubuf__ bfloat16_t* phiStageUb = reinterpret_cast<__ubuf__ bfloat16_t*>(uint64_t(PhiStageBase));
                PackPhiStepOnlineFp32(phiInUb, phiStageUb, PhiStride);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(curVToMte2);
                TransposePhiStepToZnUb(phiStageUb, phiZnUb, PhiStride, stepK);
            } else {
                __ubuf__ bfloat16_t* phiInBf16Ub =
                    reinterpret_cast<__ubuf__ bfloat16_t*>(uint64_t(PhiInputBase + phiPingPongIndex * PhiBankBytes));
                TransposePhiStepToZnUb(phiInBf16Ub, phiZnUb, PhiStride, stepK);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(curVToMte2);
            }
            FenceId<AscendC::HardEvent::V_MTE3>(curVToMte3);

            const uint64_t dstPhiAddr = static_cast<uint64_t>(step) * PhiStepBytes;
            CopyUbToL1(reinterpret_cast<__cbuf__ uint16_t*>(dstPhiAddr), reinterpret_cast<__ubuf__ uint16_t*>(phiZnUb),
                       1U, static_cast<uint16_t>(stepPhiBytes >> 5U), 0U, 0U);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(curMte3ToV);
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(events.mte3ToV[0]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(events.vToMte2[0]);
        if (localSteps >= 2U) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(events.mte3ToV[1]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(events.vToMte2[1]);
        }
        FenceId<AscendC::HardEvent::V_MTE2>(events.vToMte2[1]);
        AscendC::CrossCoreSetFlag<SYNC_MODE_PAIR_1C2V, PIPE_MTE3>(PHI_MTE3_TO_MTE1_FLAG);
    }

    __simd_vf__ static inline void ReduceSplitTailGramVf(__ubuf__ float* gramReadUb, uint16_t kSplits16,
                                                         uint32_t splitRowStride, uint16_t tailTiles, uint16_t shards,
                                                         uint16_t vectors)
    {
        using namespace AscendC;
        Reg::MaskReg all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::RegTensor<int32_t> order;
        Reg::RegTensor<uint32_t> rowStart, rowMask;
        Reg::Arange(order, 0);
        Reg::Duplicate(rowMask, ~(GramFloats - 1U), all);
        Reg::And(rowStart, reinterpret_cast<Reg::RegTensor<uint32_t>&>(order), rowMask, all);
        Reg::RegTensor<float> tail, current, acc, term;
        Reg::RegTensor<uint32_t> indices;
        for (uint16_t idx = 0U; idx < vectors; ++idx) {
            const uint32_t offset = static_cast<uint32_t>(idx) * 64U;
            Reg::LoadAlign(tail, gramReadUb + (kSplits16 - 1U) * splitRowStride + offset);
            Reg::Duplicate(acc, 0.0f, all);
            Reg::Adds(indices, rowStart, 0U, all);
            for (uint16_t k = 0; k < shards; ++k) {
                Reg::LoadAlign(current, gramReadUb + static_cast<uint32_t>(k) * splitRowStride + offset);
                for (uint16_t part = 0; part < tailTiles; ++part) {
                    Reg::Gather(term, tail, indices);
                    Reg::Add(current, current, term, all);
                    Reg::Adds(indices, indices, 1U, all);
                }
                Reg::Add(acc, acc, current, all);
            }
            Reg::StoreAlign(gramReadUb + offset, acc, all);
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }

    __simd_vf__ static inline void ReduceGramVectorVf(__ubuf__ float* gramReadUb, uint32_t vecOffset,
                                                      uint16_t kSplits16, uint32_t splitRowStride)
    {
        using namespace AscendC;
        uint32_t lanes64 = 64U;
        Reg::MaskReg full = Reg::UpdateMask<float>(lanes64);
        Reg::RegTensor<float> accVec;
        Reg::LoadAlign(accVec, gramReadUb + vecOffset);
        for (uint16_t ks = 1U; ks < kSplits16; ++ks) {
            Reg::RegTensor<float> addVec;
            Reg::LoadAlign(addVec, gramReadUb + static_cast<uint32_t>(ks) * splitRowStride + vecOffset);
            Reg::Add(accVec, accVec, addVec, full);
        }
        Reg::StoreAlign(gramReadUb + vecOffset, accVec, full);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }

    __aicore__ inline void LoadAndReducePreGram(const VectorEvents& events)
    {
        const uint32_t activePanels = state_.panels;
        const uint32_t totalLocalRows = activePanels * HalfPanel;
        const uint32_t ubPreCompactBase = PreUbBase + activePanels * HalfPanel * PRE_FIX_ROW_FLOATS * sizeof(float);
        const uint32_t ubPreGramBase = ubPreCompactBase + activePanels * HalfPanel * PacketFloats * sizeof(float);
        __ubuf__ float* gramReadUb = reinterpret_cast<__ubuf__ float*>(uint64_t(ubPreGramBase));

        const uint32_t tailPanelIdx = activePanels - 1U;
        const uint32_t tailStart = tailPanelIdx * PanelRows + subIdx_ * HalfPanel;
        const uint32_t lastRows = ClampExtent(tailStart, HalfPanel, state_.totalRows);
        const uint32_t fullSubPanels = tailPanelIdx + (lastRows == HalfPanel);
        const uint32_t tailSubValidRows = lastRows == HalfPanel ? 0U : lastRows;

        const bool skipLastTail = state_.splitPostTail && tailStart + HalfPanel >= state_.totalRows && lastRows != 0U;
        if (fullSubPanels < activePanels || skipLastTail) {
            const uint32_t frontDGrid = state_.frontDGrid;
            const uint32_t totalGramFloats = totalLocalRows * frontDGrid * GramFloats;
            ZeroUbWords(reinterpret_cast<__ubuf__ uint32_t*>(gramReadUb), totalGramFloats);
            FenceId<AscendC::HardEvent::V_MTE2>(events.vToMte2[1]);
        }

        const bool anyGramLoaded = (fullSubPanels > 0U) || (tailSubValidRows > 0U);
        if (!anyGramLoaded) {
            return;
        }

        const uint32_t firstSubToken = subIdx_ * HalfPanel;
        constexpr uint32_t subPanelGramBytes = HalfPanel * GramFloats * sizeof(float);
        for (uint32_t ks = 0U; ks < state_.frontDGrid; ++ks) {
            __ubuf__ float* splitGramUb = gramReadUb + ks * totalLocalRows * GramFloats;
            const bool skipTailPlane = skipLastTail && ks + 1U == state_.frontDGrid;
            const uint32_t count = skipTailPlane ? tailPanelIdx : fullSubPanels;
            if (count > 0U) {
                const uint64_t srcOffset =
                    (static_cast<uint64_t>(ks) * state_.panels * PanelRows + firstSubToken) * GramFloats;
                CopyGmToUb(splitGramUb, gramGm_ + srcOffset, static_cast<uint16_t>(count), subPanelGramBytes,
                           static_cast<int64_t>(subPanelGramBytes), 0);
            }
            if (tailSubValidRows > 0U && !skipTailPlane) {
                const uint64_t tailSrcOffset =
                    (static_cast<uint64_t>(ks) * state_.panels * PanelRows + tailStart) * GramFloats;
                CopyGmToUb(splitGramUb + tailPanelIdx * HalfPanel * GramFloats, gramGm_ + tailSrcOffset, 1U,
                           tailSubValidRows * GramFloats * sizeof(float));
            }
        }

        FenceId<AscendC::HardEvent::MTE2_V>(events.mte2ToV[1]);
        const uint32_t vecCount = (totalLocalRows * GramFloats) >> 6U;
        if (state_.frontDGrid > 1U && vecCount > 0U) {
            const uint16_t kSplits16 = static_cast<uint16_t>(state_.frontDGrid);
            const uint32_t splitRowStride = totalLocalRows * GramFloats;
            if (state_.splitPostTail) {
                const uint16_t tailTiles = static_cast<uint16_t>(state_.tailTilesPerShard);
                const uint16_t shards = static_cast<uint16_t>(kSplits16 - 1U);
                const uint16_t vectors = static_cast<uint16_t>(vecCount);
                asc_vf_call<ReduceSplitTailGramVf>(gramReadUb, kSplits16, splitRowStride, tailTiles, shards, vectors);
                return;
            }
            for (uint32_t vecIdx = 0U; vecIdx < vecCount; ++vecIdx) {
                const uint32_t vecOffset = vecIdx * 64U;
                asc_vf_call<ReduceGramVectorVf>(gramReadUb, vecOffset, kSplits16, splitRowStride);
            }
        }
    }

    template <bool WRITE_GRAM>
    __simd_vf__ static inline void CompactProjectionOffline3Bf16Vf(__ubuf__ float* fixInUb, __ubuf__ float* compactUb,
                                                                   __ubuf__ float* gramReadUb, uint16_t rows)
    {
        using namespace AscendC;
        uint32_t active = kProjectionColumns;
        uint32_t width = PacketFloats;
        auto full = Reg::UpdateMask<float>(width);
        auto mask = Reg::UpdateMask<float>(active);
        Reg::RegTensor<float> hi, mid, lo, norm, out;
        if constexpr (!WRITE_GRAM) {
            Reg::Duplicate(norm, 0.0f, full);
        }
        for (uint16_t row = 0U; row < rows; ++row) {
            auto* source = fixInUb + static_cast<uint32_t>(row) * PRE_FIX_ROW_FLOATS;
            Reg::LoadAlign(hi, source);
            Reg::LoadAlign(mid, source + kProjectionColumns);
            Reg::LoadAlign(lo, source + 2U * kProjectionColumns);
            Reg::Muls(mid, mid, 1.0f / 256.0f, mask);
            Reg::Muls(lo, lo, 1.0f / 65536.0f, mask);
            Reg::Add(mid, mid, lo, mask);
            Reg::Add(hi, hi, mid, mask);
            if constexpr (WRITE_GRAM) {
                Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(norm, gramReadUb + row * GramFloats);
            }
            Reg::Select<float>(out, hi, norm, mask);
            Reg::StoreAlign(compactUb + row * PacketFloats, out, full);
        }
    }

    template <bool WRITE_GRAM>
    __simd_vf__ static inline void CompactProjectionVf(__ubuf__ float* fixInUb, __ubuf__ float* compactUb,
                                                       __ubuf__ float* gramReadUb, uint16_t activePanels16)
    {
        using namespace AscendC;
        uint32_t lanes24 = kProjectionColumns;
        uint32_t lanes64 = 64U;
        Reg::MaskReg allU32 = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
        Reg::MaskReg fullF32 = Reg::UpdateMask<float>(lanes64);
        Reg::MaskReg mask24 = Reg::UpdateMask<float>(lanes24);
        Reg::RegTensor<int32_t> seqSigned;
        Reg::Arange(seqSigned, 0);
        auto& lanes = reinterpret_cast<Reg::RegTensor<uint32_t>&>(seqSigned);

        Reg::RegTensor<uint32_t> mask63U, const24U, tmpU32, permShift24, permSub32, permShift48, baseGramIdx;
        Reg::Duplicate(mask63U, 63U, allU32);
        Reg::Duplicate(const24U, kProjectionColumns, allU32);
        Reg::Adds(permShift24, lanes, kProjectionColumns, allU32);
        Reg::And(permShift24, permShift24, mask63U, allU32);
        Reg::Adds(permSub32, lanes, 32U, allU32);
        Reg::And(permSub32, permSub32, mask63U, allU32);

        Reg::MaskReg maskRow1Cols;
        Reg::Adds(tmpU32, lanes, 0xFFFFFFE0U, allU32);
        Reg::Compare<uint32_t, AscendC::CMPMODE::LT>(maskRow1Cols, tmpU32, const24U, allU32);

        Reg::MaskReg maskLow16;
        if constexpr (!TWO_PARTS) {
            uint32_t lanes16 = 16U;
            maskLow16 = Reg::UpdateMask<float>(lanes16);
            Reg::Adds(permShift48, lanes, 48U, allU32);
            Reg::And(permShift48, permShift48, mask63U, allU32);
        }

        Reg::MaskReg maskGram24And56;
        if constexpr (WRITE_GRAM) {
            Reg::RegTensor<uint32_t> const31U;
            Reg::Duplicate(const31U, 31U, allU32);
            Reg::And(tmpU32, lanes, const31U, allU32);
            Reg::Compare<uint32_t, AscendC::CMPMODE::EQ>(maskGram24And56, tmpU32, const24U, allU32);
            Reg::ShiftRights(baseGramIdx, lanes, static_cast<int16_t>(5), allU32);
            Reg::ShiftLefts(baseGramIdx, baseGramIdx, static_cast<int16_t>(3), allU32);
        }

        Reg::RegTensor<float> zeros;
        Reg::Duplicate(zeros, 0.0f, fullF32);

        for (uint16_t panelIdx = 0U; panelIdx < activePanels16; ++panelIdx) {
            Reg::RegTensor<float> gramChunk;
            if constexpr (WRITE_GRAM) {
                Reg::LoadAlign(gramChunk, gramReadUb + static_cast<uint32_t>(panelIdx) * 64U);
            }
            for (uint16_t subPair = 0U; subPair < 4U; ++subPair) {
                const uint32_t row0 = static_cast<uint32_t>(panelIdx) * HalfPanel + static_cast<uint32_t>(subPair) * 2U;
                const uint32_t row1 = row0 + 1U;
                __ubuf__ float* row0In = fixInUb + row0 * PRE_FIX_ROW_FLOATS;
                __ubuf__ float* row1In = fixInUb + row1 * PRE_FIX_ROW_FLOATS;

                Reg::RegTensor<float> r0a, mid0;
                Reg::LoadAlign(r0a, row0In);
                Reg::Gather(mid0, r0a, permShift24);
                Reg::Muls(mid0, mid0, 1.0f / 256.0f, mask24);
                if constexpr (!TWO_PARTS) {
                    Reg::RegTensor<float> r0b, low0a, low0b;
                    Reg::LoadAlign(r0b, row0In + 64U);
                    Reg::Gather(low0a, r0a, permShift48);
                    Reg::Gather(low0b, r0b, permShift48);
                    Reg::Select<float>(low0a, low0a, low0b, maskLow16);
                    Reg::Muls(low0a, low0a, 1.0f / 65536.0f, mask24);
                    Reg::Add(mid0, mid0, low0a, mask24);
                }
                Reg::Add(r0a, r0a, mid0, mask24);

                Reg::RegTensor<float> r1a, mid1;
                Reg::LoadAlign(r1a, row1In);
                Reg::Gather(mid1, r1a, permShift24);
                Reg::Muls(mid1, mid1, 1.0f / 256.0f, mask24);
                if constexpr (!TWO_PARTS) {
                    Reg::RegTensor<float> r1b, low1a, low1b;
                    Reg::LoadAlign(r1b, row1In + 64U);
                    Reg::Gather(low1a, r1a, permShift48);
                    Reg::Gather(low1b, r1b, permShift48);
                    Reg::Select<float>(low1a, low1a, low1b, maskLow16);
                    Reg::Muls(low1a, low1a, 1.0f / 65536.0f, mask24);
                    Reg::Add(mid1, mid1, low1a, mask24);
                }
                Reg::Add(r1a, r1a, mid1, mask24);

                Reg::RegTensor<float> outPair, r1Shifted;
                Reg::Select<float>(outPair, r0a, zeros, mask24);
                Reg::Gather(r1Shifted, r1a, permSub32);
                Reg::Select<float>(outPair, r1Shifted, outPair, maskRow1Cols);
                if constexpr (WRITE_GRAM) {
                    Reg::RegTensor<uint32_t> curGramIdx;
                    Reg::RegTensor<float> gramPlaced;
                    Reg::Adds(curGramIdx, baseGramIdx, static_cast<uint32_t>(subPair) * 16U, allU32);
                    Reg::Gather(gramPlaced, gramChunk, curGramIdx);
                    Reg::Select<float>(outPair, gramPlaced, outPair, maskGram24And56);
                }
                Reg::StoreAlign(compactUb + (static_cast<uint32_t>(panelIdx) * 4U + subPair) * 64U, outPair, fullF32);
            }
        }
    }

    template <bool WRITE_GRAM>
    __aicore__ inline void CompactProjection(__ubuf__ float* fixInUb, __ubuf__ float* compactUb,
                                             __ubuf__ float* gramReadUb, uint16_t activePanels16)
    {
        if constexpr (!ONLINE_FP32_FN && !TWO_PARTS) {
            const uint16_t rows = static_cast<uint16_t>(activePanels16 * HalfPanel);
            asc_vf_call<CompactProjectionOffline3Bf16Vf<WRITE_GRAM>>(fixInUb, compactUb, gramReadUb, rows);
            return;
        }
        asc_vf_call<CompactProjectionVf<WRITE_GRAM>>(fixInUb, compactUb, gramReadUb, activePanels16);
    }

    __aicore__ inline void CompressAndWritePreGroup(const VectorEvents& events)
    {
        const uint32_t activePanels = state_.panels;
        const uint32_t ubPreCompactBase = PreUbBase + activePanels * HalfPanel * PRE_FIX_ROW_FLOATS * sizeof(float);
        const uint32_t ubPreGramBase = ubPreCompactBase + activePanels * HalfPanel * PacketFloats * sizeof(float);
        __ubuf__ float* fixInUb = reinterpret_cast<__ubuf__ float*>(uint64_t(PreUbBase));
        __ubuf__ float* compactUb = reinterpret_cast<__ubuf__ float*>(uint64_t(ubPreCompactBase));
        __ubuf__ float* gramReadUb = reinterpret_cast<__ubuf__ float*>(uint64_t(ubPreGramBase));

        AscendC::CrossCoreWaitFlag<SYNC_MODE_PAIR_1C2V, PIPE_V>(PRE_FIX_TO_V_FLAG);
        const uint16_t activePanels16 = static_cast<uint16_t>(activePanels);
        if constexpr (LOCAL) {
            CompactProjection<true>(fixInUb, compactUb, reinterpret_cast<__ubuf__ float*>(uint64_t(LocalGramUb)), 1U);
        } else if (state_.preShard == 0U) {
            CompactProjection<true>(fixInUb, compactUb, gramReadUb, activePanels16);
        } else {
            CompactProjection<false>(fixInUb, compactUb, gramReadUb, activePanels16);
        }
        FenceId<AscendC::HardEvent::V_MTE3>(events.vToMte3[0]);

        if constexpr (LOCAL) {
            const uint32_t first = state_.mGroup * MixRows + subIdx_ * HalfPanel;
            const uint32_t live = ClampExtent(first, HalfPanel, state_.totalRows);
            if (live > 0U) {
                CopyUbToGm(partialMmGm_ + (first * state_.frontDGrid + state_.preShard) * PacketFloats, compactUb, live,
                           PacketFloats * sizeof(float), 0, (state_.frontDGrid - 1U) * PacketFloats * sizeof(float));
            }
            return;
        }
        const int64_t dstGapBytes = static_cast<int64_t>((CoreCount - 1U) * PacketFloats * sizeof(float));
        for (uint32_t panelIdx = 0U; panelIdx < activePanels; ++panelIdx) {
            const uint32_t subTokenBase = panelIdx * PanelRows + subIdx_ * HalfPanel;
            const uint32_t subValidRows = ClampExtent(subTokenBase, HalfPanel, state_.totalRows);
            if (subValidRows > 0U) {
                const uint64_t packetOffset =
                    (static_cast<uint64_t>(subTokenBase) * CoreCount + state_.preShard) * PacketFloats;
                __gm__ float* dstGm = partialMmGm_ + packetOffset;
                __ubuf__ float* srcUb = compactUb + panelIdx * HalfPanel * PacketFloats;
                CopyUbToGm(dstGm, srcUb, static_cast<uint16_t>(subValidRows), PacketFloats * sizeof(float), 0,
                           dstGapBytes);
            }
        }
    }

    __aicore__ inline void LoadPackedSlice(const VectorEvents& events, uint32_t columns, uint32_t pitch,
                                           uint32_t inputBase)
    {
        auto* in = reinterpret_cast<__ubuf__ bfloat16_t*>(uint64_t(inputBase));
        CopyGmToUb(in, reinterpret_cast<__gm__ bfloat16_t*>(fnGm_) + state_.preKFirst + subIdx_ * columns,
                   static_cast<uint16_t>(PHI_ACTIVE_COLS), columns * 2U, (state_.hiddenDim * HEAD_COUNT - columns) * 2U,
                   (pitch - columns) >> 4U);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(events.mte2ToV[0]);
    }

    __simd_vf__ static inline void NormalizeShardVf(__ubuf__ bfloat16_t* post, __ubuf__ float* gamma,
                                                    __ubuf__ float* sums, __ubuf__ float* preGram, uint32_t span,
                                                    uint16_t blocks, uint16_t shards, uint16_t tokens, float invK,
                                                    float eps)
    {
        using namespace AscendC;
        auto full = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        auto packed = Reg::CreateMask<bfloat16_t, Reg::MaskPattern::ALL>();
        Reg::RegTensor<float> rho, term, one, x, weight, acc, total;
        Reg::RegTensor<bfloat16_t> raw, rounded;
        Reg::Duplicate(one, 1.0f, full);
        for (uint16_t tok = 0; tok < tokens; ++tok) {
            Reg::Duplicate(rho, 0.0f, full);
            for (uint16_t part = 0; part < shards; ++part) {
                Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(term, sums + (part * StageRows + tok) * GramFloats);
                Reg::Add(rho, rho, term, full);
            }
            Reg::Muls(rho, rho, invK, full);
            Reg::Adds(rho, rho, eps, full);
            Reg::Sqrt(rho, rho, full);
            Reg::Div(rho, one, rho, full);
            Reg::Duplicate(acc, 0.0f, full);
            for (uint16_t head = 0; head < static_cast<uint16_t>(HEAD_COUNT); ++head) {
                auto* row = post + (head * StageRows + tok) * span;
                for (uint16_t j = 0; j < blocks; ++j) {
                    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(raw, row + j * 64U);
                    Reg::LoadAlign(weight, gamma + head * span + j * 64U);
                    Reg::Cast<float, bfloat16_t, CAST_EVEN_TO_F32>(x, raw, packed);
                    Reg::Mul(x, x, rho, full);
                    Reg::Mul(x, x, weight, full);
                    Reg::Cast<bfloat16_t, float, CAST_F32_TO_EVEN>(rounded, x, full);
                    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(row + j * 64U, rounded, full);
                    Reg::Cast<float, bfloat16_t, CAST_EVEN_TO_F32>(x, rounded, packed);
                    Reg::MulAddDst(acc, x, x, full);
                }
            }
            Reg::Reduce<Reg::ReduceType::SUM>(total, acc, full);
            Reg::Store<float>(preGram + tok * GramFloats, total, 1U);
        }
    }

    __aicore__ inline void NormalizeShard(__ubuf__ bfloat16_t* post, __ubuf__ float* gamma, __ubuf__ float* sums,
                                          __ubuf__ float* preGram, uint32_t rows)
    {
        const uint32_t span = state_.frontDSpan;
        const uint16_t blocks = static_cast<uint16_t>(state_.validDCols / 64U);
        const uint16_t shards = static_cast<uint16_t>(state_.frontDGrid);
        const uint16_t tokens = static_cast<uint16_t>(rows);
        const float invK = 1.0f / static_cast<float>(HEAD_COUNT * state_.hiddenDim);
        asc_vf_call<NormalizeShardVf>(post, gamma, sums, preGram, span, blocks, shards, tokens, invK, normEps_);
    }

    __aicore__ inline void RunResidentMid(const VectorEvents& events, uint32_t first, uint32_t rows,
                                          __ubuf__ bfloat16_t* post, __ubuf__ float* gamma, __ubuf__ float* preGram)
    {
        static_assert(MaxFrontShards * GramFloats <= CoreCount * PacketFloats);
        constexpr uint16_t midReady = 11U;
        const uint32_t span = state_.frontDSpan;
        const uint32_t plane = state_.panels * PanelRows;
        if (rows != 0U) {
            FenceId<AscendC::HardEvent::V_MTE2>(events.vToMte2[0]);
            CopyGmToUb(gamma, gammaMidGm_ + state_.dColStart, HEAD_COUNT, state_.validDCols * sizeof(float),
                       (state_.hiddenDim - state_.validDCols) * sizeof(float),
                       (span - state_.validDCols) * sizeof(float) / 32U);
        }
        AscendC::PipeBarrier<PIPE_MTE3>();
        AscendC::CrossCoreSetFlag<SYNC_MODE_ALL_AIV, PIPE_MTE3>(midReady);
        AscendC::CrossCoreWaitFlag<SYNC_MODE_ALL_AIV, PIPE_MTE2>(midReady);
        if (rows == 0U) {
            return;
        }
        auto* sums = gamma + HEAD_COUNT * span;
        CopyGmToUb(sums, partialMmGm_ + first * GramFloats, state_.frontDGrid, rows * GramFloats * sizeof(float),
                   (plane - rows) * GramFloats * sizeof(float), StageRows - rows);
        FenceId<AscendC::HardEvent::MTE2_V>(ONLINE_FP32_FN ? events.eventIdMte2ToVAux : events.mte2ToV[1]);
        NormalizeShard(post, gamma, sums, preGram, rows);
        FenceId<AscendC::HardEvent::V_MTE3>(events.eventIdVToMte3Aux);
        WriteStageX2ToGm(first, rows, 0U, state_.validDCols, post);
        CopyUbToGm(gramGm_ + (state_.dSplit * plane + first) * GramFloats, preGram, 1U,
                   rows * GramFloats * sizeof(float));
    }

    __aicore__ inline void LoadPostX(__ubuf__ bfloat16_t* dst, __gm__ bfloat16_t* src, uint32_t rows,
                                     uint32_t hiddenDim)
    {
        const uint32_t cols = state_.validDCols;
        const uint32_t span = state_.frontDSpan;
        if (state_.localTailTiles == 0U) {
            CopyGmToUb(dst, src, static_cast<uint16_t>(rows), cols * 2U, (hiddenDim - cols) * 2U,
                       ((span - cols) * 2U) >> 5U);
            return;
        }
        const uint32_t tailStride = state_.localTailTiles * state_.frontDTile;
        for (uint32_t row = 0; row < rows; ++row) {
            CopyGmToUb(dst + row * span, src + row * hiddenDim, static_cast<uint16_t>(state_.dSplit), cols * 2U,
                       (span - cols) * 2U, ((tailStride - cols) * 2U) >> 5U);
        }
    }

    __aicore__ inline void PublishPostCoefficients(__ubuf__ float* hres, __ubuf__ bfloat16_t* coef, uint64_t base,
                                                   const VectorEvents& events)
    {
        constexpr uint32_t bytes = (LOCAL ? HalfPanel / StageRows : 1U) * L1_COEF_GROUP_BYTES;
        PackHresGroup4(hres, coef);
        if constexpr (LOCAL) {
            PackHresGroup4(hres + StageRows * HEAD_COUNT * HEAD_COUNT, coef + L1_COEF_GROUP_BYTES / 2U);
        }
        FenceId<AscendC::HardEvent::V_MTE3>(events.vToMte3[0]);
        CopyUbToL1(reinterpret_cast<__cbuf__ uint16_t*>(base + subIdx_ * bytes),
                   reinterpret_cast<__ubuf__ uint16_t*>(coef), 1U, bytes >> 5U, 0U, 0U);
        AscendC::CrossCoreSetFlag<SYNC_MODE_PAIR_1C2V, PIPE_MTE3>(COEF_MTE3_TO_MTE1_FLAG_BASE);
    }

    __aicore__ inline void PublishPrefix(const VectorEvents& events)
    {
        FenceId<AscendC::HardEvent::MTE3_MTE2>(events.packDone);
        AscendC::CrossCoreSetFlag<SYNC_MODE_ALL_AIV, PIPE_MTE2>(PREFIX_PUBLICATION);
        AscendC::CrossCoreWaitFlag<SYNC_MODE_ALL_AIV, PIPE_MTE2>(PREFIX_PUBLICATION);
        AscendC::CrossCoreSetFlag<SYNC_MODE_PAIR_1C2V, PIPE_MTE2>(PREFIX_TO_CUBE);
    }

    __aicore__ inline void ProducePanel(const VectorEvents& events)
    {
        const uint32_t first = state_.mGroup * MixRows + subIdx_ * HalfPanel;
        const uint32_t live = ClampExtent(first, HalfPanel, state_.totalRows);
        const uint32_t d = state_.hiddenDim;
        const uint32_t width = state_.frontDTile;
        const uint32_t start = state_.dColStart;
        const uint32_t owner = GetMixCoreIndex();
        auto* hres = reinterpret_cast<__ubuf__ float*>(64ULL * 1024U);
        auto* post = hres + 128U;
        auto* rho = hres + 192U;
        auto* tmp = hres + 256U;
        auto* coef = reinterpret_cast<__ubuf__ bfloat16_t*>(66ULL * 1024U);
        auto* gamma = reinterpret_cast<__ubuf__ float*>(70ULL * 1024U);
        auto* x = reinterpret_cast<__ubuf__ bfloat16_t*>(72ULL * 1024U);
        auto* out = reinterpret_cast<__ubuf__ bfloat16_t*>(uint64_t(LocalOutUb));
        auto* nz = out + HalfPanel * HEAD_COUNT * width;
        auto* fullRow = reinterpret_cast<__ubuf__ bfloat16_t*>(uint64_t(LocalRowUb));
        auto* gram = reinterpret_cast<__ubuf__ float*>(uint64_t(LocalGramUb));
        if (live < HalfPanel) {
            ZeroUbWords(reinterpret_cast<__ubuf__ uint32_t*>(hres), 128U);
            FenceId<AscendC::HardEvent::V_MTE2>(events.vToMte2[0]);
        }
        if (live > 0U) {
            CopyGmToUb(hres, combResMixGm_ + first * 16U, 1U, live * 64U);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(events.mte2ToV[0]);
        if constexpr (!SKIP_RMS0) {
            if (subIdx_ == 0U && owner < state_.totalRows) {
                CopyGmToUb(fullRow, xGm_ + owner * d, 1U, d * 2U);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(events.eventIdMte2ToVAux);
            }
            if (live != 0U) {
                CopyGmToUb(gamma, gamma0Gm_ + start, 1U, width * sizeof(float));
            }
        }
        if (live > 0U) {
            CopyGmToUb(post, postMixGm_ + first * HEAD_COUNT, 1U, live * HEAD_COUNT * 4U);
            CopyGmToUb(x, xGm_ + first * d + start, live, width * 2U, (d - width) * 2U);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(events.mte2ToV[0]);
        PublishPostCoefficients(hres, coef, LocalCoef, events);
        if constexpr (!SKIP_RMS0) {
            if (subIdx_ == 0U && owner < state_.totalRows) {
                ZeroUbWords(reinterpret_cast<__ubuf__ uint32_t*>(tmp), 64U);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(events.eventIdMte2ToVAux);
                AscendC::PipeBarrier<PIPE_V>();
                ComputeRms0<false>(fullRow, tmp, 1.0f / static_cast<float>(d), d);
                FenceId<AscendC::HardEvent::V_MTE3>(events.vToMte3[0]);
                CopyUbToGm(gramGm_ + owner * GramFloats, tmp, 1U, GramFloats * sizeof(float));
            }
            AscendC::CrossCoreSetFlag<SYNC_MODE_ALL_AIV, PIPE_MTE3>(RMS0_READY);
            AscendC::CrossCoreWaitFlag<SYNC_MODE_ALL_AIV, PIPE_MTE2>(RMS0_READY);
            if (live > 0U) {
                CopyGmToUb(rho, gramGm_ + first * GramFloats, 1U, live * GramFloats * sizeof(float));
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(events.mte2ToV[1]);
        ZeroUbWords(reinterpret_cast<__ubuf__ uint32_t*>(gram), 64U);
        if (live < HalfPanel) {
            ZeroUbWords(reinterpret_cast<__ubuf__ uint32_t*>(nz), HalfPanel * HEAD_COUNT * width / 2U);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(events.mte2ToV[1]);
        AscendC::CrossCoreWaitFlag<SYNC_MODE_PAIR_1C2V, PIPE_V>(FRONT_FIX_TO_V_FLAG_BASE);
        AscendC::CrossCoreWaitFlag<SYNC_MODE_PAIR_1C2V, PIPE_V>(FRONT_FIX_TO_V_FLAG_BASE + 1U);
        const uint32_t lead = state_.LeadCols();
        for (uint32_t off = 0; off < width; off += (off == 0U ? lead : width - off)) {
            const uint32_t cols = off == 0U ? lead : width - off;
            if (live != 0U) {
                AddH0Stage4Tokens(reinterpret_cast<__ubuf__ float*>(0ULL) + off, x + off, gamma + off, rho, post, out,
                                  gram, off, live, GramFloats, width, cols, width, HalfPanel, width);
            }
            FenceId<AscendC::HardEvent::V_MTE3>(events.vToMte3[0]);
            const uint32_t tile = off * HEAD_COUNT;
            CopyUbToL1(
                reinterpret_cast<__cbuf__ uint16_t*>(LocalX2 + subIdx_ * HalfPanel * 32ULL + tile * PanelRows * 2U),
                reinterpret_cast<__ubuf__ uint16_t*>(nz + tile * HalfPanel), HEAD_COUNT * cols / 16U, HalfPanel, 0U,
                PanelRows - HalfPanel);
            AscendC::CrossCoreSetFlag<SYNC_MODE_PAIR_1C2V, PIPE_MTE3>(off == 0U ? PANEL_LEAD_READY :
                                                                                  PANEL_SUFFIX_READY);
        }
        if (live != 0U) {
            CopyUbToGm(newResidualGm_ + first * HEAD_COUNT * d + start, out, live * HEAD_COUNT, width * 2U, 0,
                       (d - width) * 2U);
        }
    }

    __aicore__ inline void RunPostAndPackPhi(const VectorEvents& events)
    {
        const uint32_t hiddenDim = state_.hiddenDim;
        const uint32_t frontDTile = state_.frontDTile;
        const uint32_t frontStageCount = state_.frontStageCount;

        constexpr uint32_t stepBytes = COMPACT ? CompactBaseK * PHI_COLS * sizeof(uint16_t) : PhiStepBytes;
        const uint32_t l1FrontCoefBase = AlignUpBytes(state_.preKSteps * stepBytes, L1_SECTION_ALIGN);

        const uint32_t ubFrontFixStageBytes = FixStageBytes(frontDTile);
        const uint32_t znBytes = state_.preKSpan / AIV_PER_AIC * PHI_COLS * sizeof(uint16_t);
        const uint32_t ubFrontMetaBase =
            COMPACT && znBytes > 2U * ubFrontFixStageBytes ? znBytes : 2U * ubFrontFixStageBytes;
        const uint32_t ubFrontGamma0Base = ubFrontMetaBase + PostMetaBytes;
        const uint32_t ubFrontXBase = ubFrontGamma0Base + (SKIP_RMS0 ? 0U : state_.frontDSpan * sizeof(float));
        const uint32_t xRowStrideElems = SKIP_RMS0 ? state_.frontDSpan : AlignUpBytes(hiddenDim, ColumnAlignment);
        const uint32_t ubFrontXBytes = AlignUpBytes(StageRows * xRowStrideElems * 2U + UbAlign, UbAlign);
        const uint32_t ubFrontOutBase = ubFrontXBase + ubFrontXBytes;
        const uint32_t ubFrontOutBankBytes = HEAD_COUNT * StageRows * frontDTile * 2U;
        const uint32_t outBytes = WITH_MID ? Diagonal * state_.frontDSpan * 2U : 2U * ubFrontOutBankBytes;
        const uint32_t ubFrontOutEnd = ubFrontOutBase + AlignUpBytes(outBytes, UbAlign);

        const uint32_t preKSteps = state_.preKSteps;
        const uint32_t sub0PhiCount = (preKSteps + 1U) >> 1U;
        const uint32_t firstPhiStep = (subIdx_ == 0U) ? 0U : sub0PhiCount;
        const uint32_t localPhiSteps = (subIdx_ == 0U) ? sub0PhiCount : (preKSteps - sub0PhiCount);
        const bool canPrefetchPhiDuringFront = (localPhiSteps > 0U) && (ubFrontOutEnd <= PhiInputBase);
        uint32_t phiPrefetchedSteps = 0U;

        __ubuf__ float* hresUb = reinterpret_cast<__ubuf__ float*>(uint64_t(ubFrontMetaBase));
        __ubuf__ float* postMixUb = reinterpret_cast<__ubuf__ float*>(uint64_t(ubFrontMetaBase + 256U));
        __ubuf__ float* rhoUb = reinterpret_cast<__ubuf__ float*>(uint64_t(ubFrontMetaBase + 512U));
        __ubuf__ float* gramWaveLinesUb = reinterpret_cast<__ubuf__ float*>(uint64_t(ubFrontMetaBase + 1024U));
        __ubuf__ float* gramStageUb = reinterpret_cast<__ubuf__ float*>(uint64_t(ubFrontMetaBase + 1280U));
        __ubuf__ bfloat16_t* coefUb = reinterpret_cast<__ubuf__ bfloat16_t*>(uint64_t(ubFrontMetaBase + 1536U));
        __ubuf__ float* gamma0SpanUb = reinterpret_cast<__ubuf__ float*>(uint64_t(ubFrontGamma0Base));
        __ubuf__ bfloat16_t* xUb = reinterpret_cast<__ubuf__ bfloat16_t*>(uint64_t(ubFrontXBase));
        __ubuf__ bfloat16_t* x2OutBank0Ub = reinterpret_cast<__ubuf__ bfloat16_t*>(uint64_t(ubFrontOutBase));
        __ubuf__ bfloat16_t* x2OutBank1Ub =
            reinterpret_cast<__ubuf__ bfloat16_t*>(uint64_t(ubFrontOutBase + ubFrontOutBankBytes));

        const uint32_t mixTokenBase = state_.mGroup * MixRows;
        const bool hasPost = mixTokenBase < state_.totalRows;
        const uint32_t subTokenBase = mixTokenBase + subIdx_ * StageRows;
        const uint32_t subValidTokens = hasPost ? ClampExtent(subTokenBase, StageRows, state_.totalRows) : 0U;

        const float invHiddenDim = 1.0f / static_cast<float>(hiddenDim);
        if (hasPost) {
            if (subValidTokens < StageRows) {
                ZeroUbWords(reinterpret_cast<__ubuf__ uint32_t*>(hresUb), 64U);
                ZeroUbWords(reinterpret_cast<__ubuf__ uint32_t*>(postMixUb), 64U);
                FenceId<AscendC::HardEvent::V_MTE2>(events.vToMte2[0]);
            }
            if (subValidTokens > 0U) {
                CopyGmToUb(hresUb, combResMixGm_ + static_cast<uint64_t>(subTokenBase) * 16U, 1U,
                           subValidTokens * 16U * 4U);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(events.mte2ToV[0]);
                CopyGmToUb(postMixUb, postMixGm_ + static_cast<uint64_t>(subTokenBase) * HEAD_COUNT, 1U,
                           subValidTokens * HEAD_COUNT * 4U);
            }
            if constexpr (!SKIP_RMS0) {
                if (state_.localTailTiles != 0U) {
                    CopyGmToUb(gamma0SpanUb, gamma0Gm_ + state_.dColStart, static_cast<uint16_t>(state_.dSplit),
                               state_.validDCols * sizeof(float),
                               (state_.frontDSpan - state_.validDCols) * sizeof(float),
                               ((state_.localTailTiles * frontDTile - state_.validDCols) * sizeof(float)) >> 5U);
                } else {
                    CopyGmToUb(gamma0SpanUb, gamma0Gm_ + state_.dColStart, 1U, state_.validDCols * sizeof(float));
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(events.eventIdMte2ToVAux);
            }
            if (subValidTokens > 0U) {
                auto* x = xGm_ + static_cast<uint64_t>(subTokenBase) * hiddenDim;
                if constexpr (SKIP_RMS0) {
                    LoadPostX(xUb, x + state_.dColStart, subValidTokens, hiddenDim);
                } else {
                    CopyGmToUb(xUb, x, static_cast<uint16_t>(subValidTokens), hiddenDim * 2U, 0,
                               ((xRowStrideElems - hiddenDim) * 2U) >> 5U);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(events.mte2ToV[1]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(events.mte2ToV[0]);
            }

            PublishPostCoefficients(hresUb, coefUb, l1FrontCoefBase, events);
            ZeroUbWords(reinterpret_cast<__ubuf__ uint32_t*>(gramWaveLinesUb), 64U);
            if constexpr (!SKIP_RMS0) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(events.eventIdMte2ToVAux);
            }
            if (subValidTokens > 0U) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(events.mte2ToV[1]);
                if constexpr (!SKIP_RMS0) {
                    if (!ONLINE_FP32_FN && subValidTokens == StageRows) {
                        ComputeRms0<true>(xUb, rhoUb, invHiddenDim, xRowStrideElems);
                    } else {
                        for (uint32_t tok = 0; tok < subValidTokens; ++tok) {
                            ComputeRms0<false>(xUb + tok * xRowStrideElems, rhoUb + tok * GramFloats, invHiddenDim,
                                               xRowStrideElems);
                        }
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }
        }
        const uint32_t columns = state_.preKSpan / AIV_PER_AIC;
        const uint32_t pitch = columns | 16U;
        const uint32_t inputBase = PreUbBase + PhiBytes - PHI_ACTIVE_COLS * pitch * 2U;
        if constexpr (OFFLINE) {
            if (ubFrontOutEnd <= inputBase) {
                LoadPackedSlice(events, columns, pitch, inputBase);
            }
        } else if constexpr (ONLINE_FP32_FN) {
            if (canPrefetchPhiDuringFront) {
                phiPrefetchedSteps = IssuePhiPrefetch(events, firstPhiStep, localPhiSteps);
            }
        }
        const bool early = !WITH_MID && !ONLINE_FP32_FN && state_.CanPublishPrefix<COMPACT>();
        if (early && !hasPost) {
            PublishPrefix(events);
        }
        if (hasPost) {
            for (uint32_t stageIdx = 0U; stageIdx < frontStageCount; ++stageIdx) {
                const uint32_t stagePingPongIndex = stageIdx & 1U;
                const AscendC::TEventID x2Mte3ToVEvent = events.mte3ToVAux[stagePingPongIndex];
                if (!WITH_MID && !COMPACT && stageIdx >= 2U) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(x2Mte3ToVEvent);
                }
                AscendC::CrossCoreWaitFlag<SYNC_MODE_PAIR_1C2V, PIPE_V>(
                    static_cast<uint16_t>(FRONT_FIX_TO_V_FLAG_BASE + stagePingPongIndex));

                const uint32_t shard = state_.localTailTiles == 0U ? 0U : stageIdx / state_.localTailTiles;
                const uint32_t shardOffset = (stageIdx - shard * state_.localTailTiles) * frontDTile;
                const uint32_t colOffset = shard * state_.frontDSpan + shardOffset;
                const uint32_t validStageD = ClampExtent(shardOffset, frontDTile, state_.validDCols);
                __ubuf__ bfloat16_t* curX2OutUb = (stagePingPongIndex == 0U) ? x2OutBank0Ub : x2OutBank1Ub;
                if constexpr (WITH_MID) {
                    curX2OutUb = x2OutBank0Ub + colOffset;
                }
                if (subValidTokens > 0U && validStageD > 0U) {
                    __ubuf__ float* fixStageUb =
                        reinterpret_cast<__ubuf__ float*>(uint64_t(stagePingPongIndex * ubFrontFixStageBytes));
                    auto* gramLine = gramWaveLinesUb + (state_.localTailTiles == 0U ? 0U : stageIdx);
                    const uint32_t xOffset = SKIP_RMS0 ? stageIdx * frontDTile : state_.dColStart + colOffset;
                    if (early) {
                        const uint32_t off = state_.Stripe(stageIdx);
                        AddH0Stage4Tokens<true>(fixStageUb, xUb + off + (SKIP_RMS0 ? 0U : state_.dColStart),
                                                gamma0SpanUb + off, rhoUb, postMixUb, curX2OutUb, gramLine, 0U,
                                                subValidTokens, GramFloats, frontDTile, frontDTile, xRowStrideElems,
                                                StageRows, frontDTile, state_.frontDSpan / 2U);
                    } else {
                        AddH0Stage4Tokens(fixStageUb, xUb + xOffset, gamma0SpanUb + stageIdx * frontDTile, rhoUb,
                                          postMixUb, curX2OutUb, ONLINE_FP32_FN ? gramStageUb : gramLine, 0U,
                                          subValidTokens, GramFloats, frontDTile, validStageD, xRowStrideElems,
                                          StageRows, WITH_MID ? state_.frontDSpan : frontDTile);
                    }
                    if constexpr (ONLINE_FP32_FN) {
                        AccumulateWaveGram(gramLine, gramStageUb, subValidTokens);
                    }
                }
                AscendC::CrossCoreSetFlag<SYNC_MODE_PAIR_1C2V, PIPE_V>(
                    static_cast<uint16_t>(FRONT_V_TO_FIX_FLAG_BASE + stagePingPongIndex));
                if constexpr (!WITH_MID) {
                    FenceId<AscendC::HardEvent::V_MTE3>(events.eventIdVToMte3Aux);
                    if (early) {
                        const uint32_t halfTile = frontDTile / 2U;
                        if (subValidTokens != 0U) {
                            auto* dst = newResidualGm_ + subTokenBase * HEAD_COUNT * hiddenDim + state_.dColStart +
                                        state_.Stripe(stageIdx);
                            for (uint32_t part = 0; part < 2U; ++part) {
                                CopyUbToGm(dst + part * (state_.frontDSpan / 2U),
                                           curX2OutUb + part * StageRows * HEAD_COUNT * halfTile,
                                           subValidTokens * HEAD_COUNT, halfTile * 2U, 0, (hiddenDim - halfTile) * 2U);
                            }
                        }
                    } else {
                        WriteStageX2ToGm(subTokenBase, subValidTokens, colOffset, validStageD, curX2OutUb);
                    }
                }
                if (early && stageIdx == 2U) {
                    PublishPrefix(events);
                }
                if (!WITH_MID && !COMPACT && (ONLINE_FP32_FN || stageIdx + 2U < frontStageCount)) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(x2Mte3ToVEvent);
                }
            }

            if (subValidTokens > 0U) {
                FenceId<AscendC::HardEvent::V_MTE3>(events.vToMte3[0]);
                const uint64_t dstGramOffset =
                    (static_cast<uint64_t>(state_.dSplit) * state_.panels * PanelRows + subTokenBase) * GramFloats;
                CopyUbToGm((WITH_MID ? partialMmGm_ : gramGm_) + dstGramOffset, gramWaveLinesUb, 1U,
                           subValidTokens * GramFloats * 4U);
                if constexpr (!COMPACT) {
                    FenceId<AscendC::HardEvent::MTE3_V>(events.mte3ToV[0]);
                }
            }

            AscendC::CrossCoreWaitFlag<SYNC_MODE_PAIR_1C2V, PIPE_MTE3>(COEF_MTE1_TO_MTE3_FLAG_BASE);
            if constexpr (!COMPACT && (!ONLINE_FP32_FN || WITH_MID)) {
                if (subValidTokens == 0U) {
                    FenceId<AscendC::HardEvent::MTE3_V>(events.mte3ToV[0]);
                }
            }
            if constexpr (!WITH_MID && !COMPACT && ONLINE_FP32_FN) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(events.mte3ToVAux[0]);
                if (frontStageCount > 1U) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(events.mte3ToVAux[1]);
                }
            }
        }

        if constexpr (WITH_MID) {
            RunResidentMid(events, subTokenBase, subValidTokens, x2OutBank0Ub, gamma0SpanUb, gramWaveLinesUb);
            const bool overlapsGram = OFFLINE && znBytes > ubFrontMetaBase + 1024U;
            if ((ubFrontOutEnd > PreUbBase || overlapsGram) && subValidTokens != 0U) {
                FenceId<AscendC::HardEvent::MTE3_V>(events.mte3ToV[0]);
            }
        }
        AscendC::PipeBarrier<PIPE_MTE3>();
        AscendC::CrossCoreSetFlag<SYNC_MODE_ALL_AIV, PIPE_MTE3>(X2_GM_MTE3_TO_MTE2_FLAG);
        AscendC::CrossCoreWaitFlag<SYNC_MODE_ALL_AIV, PIPE_MTE3>(X2_GM_MTE3_TO_MTE2_FLAG);
        AscendC::CrossCoreSetFlag<SYNC_MODE_PAIR_1C2V, PIPE_MTE3>(X2_GM_READY_TO_AIC_FLAG);
        if constexpr (TWO_PARTS && !OFFLINE) {
            AscendC::CrossCoreSetFlag<SYNC_MODE_PAIR_1C2V, PIPE_MTE3>(PHI_MTE3_TO_MTE1_FLAG);
            FenceId<AscendC::HardEvent::MTE3_MTE2>(events.packDone);
        } else if constexpr (ONLINE_FP32_FN) {
            AscendC::PipeBarrier<PIPE_ALL>();
            PackPrePhiToL1(events, firstPhiStep, localPhiSteps, phiPrefetchedSteps);
        } else {
            if (ubFrontOutEnd > inputBase) {
                AscendC::PipeBarrier<PIPE_ALL>();
                LoadPackedSlice(events, columns, pitch, inputBase);
            }
            auto* in = reinterpret_cast<__ubuf__ bfloat16_t*>(uint64_t(inputBase));
            auto* zn = reinterpret_cast<__ubuf__ bfloat16_t*>(0ULL);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(events.mte2ToV[0]);
            TransposePhiStepToZnUb(in, zn, pitch, columns);
            FenceId<AscendC::HardEvent::V_MTE3>(events.vToMte3[0]);
            const uint32_t bytes = znBytes;
            CopyUbToL1(reinterpret_cast<__cbuf__ uint16_t*>(uint64_t(subIdx_) * bytes),
                       reinterpret_cast<__ubuf__ uint16_t*>(zn), 1U, static_cast<uint16_t>(bytes >> 5U), 0U, 0U);
            AscendC::CrossCoreSetFlag<SYNC_MODE_PAIR_1C2V, PIPE_MTE3>(PHI_MTE3_TO_MTE1_FLAG);
            FenceId<AscendC::HardEvent::MTE3_MTE2>(events.packDone);
        }
    }

    CoreTile state_;
    uint32_t subIdx_;
    float normEps_;
    __gm__ float* gramGm_;
    __gm__ bfloat16_t* xGm_;
    __gm__ float* postMixGm_;
    __gm__ float* combResMixGm_;
    __gm__ FnT* fnGm_;
    __gm__ float* gamma0Gm_;
    __gm__ float* gammaMidGm_;
    __gm__ bfloat16_t* newResidualGm_;
    __gm__ float* partialMmGm_;
};

} // namespace MegaMhc::Schedule::M16SplitK

#endif // OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_M16_SPLIT_K_PRODUCER_H
