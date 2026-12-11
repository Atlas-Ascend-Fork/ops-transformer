/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSA_ARCH92_ONLINE_SOFTMAX_HPP
#define GBSA_ARCH92_ONLINE_SOFTMAX_HPP

#include <type_traits>
#include "gbsa_arch92_fp8_softmax.hpp"
#include "../../../arch/gbsa_resource.hpp"
#include "../../../arch/gbsa_cross_core_sync.hpp"
#include "../../../gbsa_gemm_coord.hpp"
#include "../../../../arch92/gbsa_layout_utils_arch92.hpp"
#include "../../../../tla/gbsa_tla_layout.hpp"
#include "../../../../tla/gbsa_tla_tensor.hpp"

namespace NpuArch::Epilogue::Block {

template <class ElementOutput, class LayoutOutput>
class GbsaArch92OnlineSoftmax {
    static constexpr bool IS_FP8 = AscendC::IsSameType<ElementOutput, fp8_e4m3fn_t>::value;
    static_assert(IS_FP8 || sizeof(ElementOutput) == 2U);
    static_assert(std::is_same_v<LayoutOutput, layout::zN>);

public:
    using ElementInput = float;

    template <class ArchTag>
    __aicore__ inline GbsaArch92OnlineSoftmax(Arch::Resource<ArchTag>& resource, float scale,
                                              const GbsaRegularA6::UbLayout& ub)
        : scaleValue(scale)
    {
        for (uint32_t i = 0; i < S_P_STAGES; ++i) {
            const uint32_t tileElements = ub.qRows * ub.kvRows;
            sBuffers[i] = resource.ubBuf.template GetBufferByByte<float>(tileElements * sizeof(float) * i);
            pBuffers[i] =
                resource.ubBuf.template GetBufferByByte<ElementOutput>(ub.p + tileElements * sizeof(ElementOutput) * i);
        }
        for (uint32_t i = 0; i < P_L1_STAGES; ++i) {
            dmBuffers[i] = resource.ubBuf.template GetBufferByByte<float>(ub.dm + ub.statsRows * sizeof(float) * i);
        }
        runningMax = resource.ubBuf.template GetBufferByByte<float>(ub.gm);
        runningSum = resource.ubBuf.template GetBufferByByte<float>(ub.gl);
    }

    template <class TensorP>
    __aicore__ inline void operator()(TensorP& l1P, GemmCoord tile, bool firstKvTile, uint32_t sSlot, uint32_t l1PSlot,
                                      Arch::CrossCoreFlag scoreFlag, Arch::CrossCoreFlag pFlag)
    {
        const uint32_t m = tile.m();
        const uint32_t n = tile.n();
        const uint16_t mRound = RoundUp(m, ROW_ALIGNMENT);
        const uint16_t nRound = RoundUp(n, SCORE_COL_ALIGNMENT);
        const uint16_t nLoop = n / P_STORE_COL_COUNT;
        const uint32_t tailCols = n % P_STORE_COL_COUNT;
        const uint16_t hasNTail = tailCols != 0U;
        const uint16_t hasSecondTail = tailCols > FLOAT_VECTOR_SIZE;
        const uint32_t firstTail = min(tailCols, FLOAT_VECTOR_SIZE);
        const uint32_t secondTail = tailCols - firstTail;

        auto* s = reinterpret_cast<__ubuf__ float*>(sBuffers[sSlot].GetPhyAddr());
        auto* p = reinterpret_cast<__ubuf__ ElementOutput*>(pBuffers[sSlot].GetPhyAddr());
        auto* gm = reinterpret_cast<__ubuf__ float*>(runningMax.GetPhyAddr());
        auto* gl = reinterpret_cast<__ubuf__ float*>(runningSum.GetPhyAddr());
        auto* dm = reinterpret_cast<__ubuf__ float*>(dmBuffers[l1PSlot].GetPhyAddr());

        Arch::CrossCoreWaitFlag<4, PIPE_V>(scoreFlag);
        if (firstKvTile) {
            ComputeAndUpdateMax<true>(s, gm, dm, m, firstTail, secondTail, scaleValue, nRound, nLoop, hasNTail,
                                      hasSecondTail);
        } else {
            ComputeAndUpdateMax<false>(s, gm, dm, m, firstTail, secondTail, scaleValue, nRound, nLoop, hasNTail,
                                       hasSecondTail);
        }

        // The previous MTE3 copy must finish reading this P scratch slot before V writes it.
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(sSlot + 2);
        const uint32_t copyN = IS_FP8 ? RoundUp(n, FLOAT_VECTOR_SIZE) : n;
        if constexpr (IS_FP8) {
            if (firstKvTile) {
                ComputePAndUpdateSumFP8<true>(p, s, gm, gl, dm, m, n, mRound, nRound, copyN);
            } else {
                ComputePAndUpdateSumFP8<false>(p, s, gm, gl, dm, m, n, mRound, nRound, copyN);
            }
        } else {
            if (firstKvTile) {
                ComputePAndUpdateSum<true>(p, s, gm, gl, dm, m, firstTail, secondTail, tailCols, mRound, nRound, nLoop,
                                           hasNTail, hasSecondTail);
            } else {
                ComputePAndUpdateSum<false>(p, s, gm, gl, dm, m, firstTail, secondTail, tailCols, mRound, nRound, nLoop,
                                            hasNTail, hasSecondTail);
            }
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(sSlot);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(sSlot);
        Arch::CrossCoreSetFlag<4, PIPE_V>(scoreFlag);

        auto ubLayout = tla::MakeLayout<ElementOutput, LayoutOutput>(mRound, IS_FP8 ? copyN : nRound);
        auto ubP = tla::MakeTensor(pBuffers[sSlot], ubLayout, Arch::PositionUB{});
        auto source = GetTile(ubP, tla::MakeCoord(0, 0), tla::MakeShape(m, copyN));
        auto destination = GetTile(l1P, tla::MakeCoord(0, 0), tla::MakeShape(m, copyN));
        Arch::CrossCoreWaitFlag<4, PIPE_MTE3>(pFlag);
        CopyPUbToPL1(destination, source, m);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(sSlot + 2);
        Arch::CrossCoreSetFlag<4, PIPE_MTE3>(pFlag);
        AscendC::PipeBarrier<PIPE_V>();
    }

private:
    static constexpr uint32_t ELE_NUM_PER_C0 = 32U / sizeof(ElementOutput);
    static constexpr uint32_t ROW_ALIGNMENT = 16;
    static constexpr uint32_t SCORE_COL_ALIGNMENT = 16;
    static constexpr uint32_t FLOAT_VECTOR_SIZE = 64;
    static constexpr uint32_t P_STORE_COL_COUNT = 2U * FLOAT_VECTOR_SIZE;
    static constexpr uint32_t S_P_STAGES = 2;
    static constexpr uint32_t P_L1_STAGES = 3;
    static constexpr float MIN_VALUE = -3.402823466e+38F;

    template <class TensorDst, class TensorSrc>
    __aicore__ inline void CopyPUbToPL1(const TensorDst& dst, const TensorSrc& src, uint32_t rows)
    {
        AscendC::DataCopyParams params;
        params.blockCount = tla::get<1, 1>(src.shape());
        params.blockLen = rows;
        params.srcStride = tla::get<1, 1>(src.stride()) / ELE_NUM_PER_C0 - rows;
        params.dstStride = tla::get<1, 1>(dst.stride()) / ELE_NUM_PER_C0 - rows;
        AscendC::DataCopy(dst.data()[dst.layout()(dst.coord())], src.data()[src.layout()(src.coord())], params);
    }

    // Each column iteration processes two FP32 registers from one row.
    // A partial 128-column pair may contain one or two 64-column tails.
    template <bool IsFirstKvSTile>
    static __simd_vf__ inline void ComputeAndUpdateMax(__ubuf__ float* sUb, __ubuf__ float* gmUb, __ubuf__ float* dmUb,
                                                       uint16_t rows, uint32_t firstTail, uint32_t secondTail,
                                                       float scaleValue, uint16_t s2BaseSize, uint16_t nLoop,
                                                       uint16_t hasNTail, uint16_t hasSecondTail)
    {
        using namespace AscendC::Reg;
        RegTensor<float> sVreg0;
        RegTensor<float> sVreg1;
        RegTensor<float> maxVreg;
        RegTensor<float> lmVreg;
        RegTensor<float> gmVreg;
        RegTensor<float> hmVreg;
        RegTensor<float> dmVreg;
        UnalignReg gmUreg;
        UnalignReg dmUreg;
        MaskReg full = CreateMask<float, MaskPattern::ALL>();
        MaskReg tail0 = UpdateMask<float>(firstTail);
        MaskReg tail1 = UpdateMask<float>(secondTail);
        for (uint16_t i = 0; i < rows; ++i) {
            Duplicate(maxVreg, MIN_VALUE);
            for (uint16_t j = 0; j < nLoop; ++j) {
                LoadAlign(sVreg0, sUb + i * s2BaseSize + j * P_STORE_COL_COUNT);
                LoadAlign(sVreg1, sUb + i * s2BaseSize + j * P_STORE_COL_COUNT + FLOAT_VECTOR_SIZE);
                Muls(sVreg0, sVreg0, scaleValue, full);
                Muls(sVreg1, sVreg1, scaleValue, full);
                StoreAlign<float, StoreDist::DIST_NORM_B32>(sUb + i * s2BaseSize + j * P_STORE_COL_COUNT, sVreg0, full);
                StoreAlign<float, StoreDist::DIST_NORM_B32>(
                    sUb + i * s2BaseSize + j * P_STORE_COL_COUNT + FLOAT_VECTOR_SIZE, sVreg1, full);
                Max(sVreg0, sVreg0, sVreg1, full);
                Max(maxVreg, maxVreg, sVreg0, full);
            }
            for (uint16_t j = 0; j < hasNTail; ++j) {
                LoadAlign(sVreg0, sUb + i * s2BaseSize + (nLoop + j) * P_STORE_COL_COUNT);
                Muls(sVreg0, sVreg0, scaleValue, tail0);
                StoreAlign<float, StoreDist::DIST_NORM_B32>(sUb + i * s2BaseSize + (nLoop + j) * P_STORE_COL_COUNT,
                                                            sVreg0, tail0);
                Max<float, MaskMergeMode::MERGING>(maxVreg, maxVreg, sVreg0, tail0);
                for (uint16_t k = 0; k < hasSecondTail; ++k) {
                    LoadAlign(sVreg1,
                              sUb + i * s2BaseSize + (nLoop + j) * P_STORE_COL_COUNT + (k + 1U) * FLOAT_VECTOR_SIZE);
                    Muls(sVreg1, sVreg1, scaleValue, tail1);
                    StoreAlign<float, StoreDist::DIST_NORM_B32>(
                        sUb + i * s2BaseSize + (nLoop + j) * P_STORE_COL_COUNT + (k + 1U) * FLOAT_VECTOR_SIZE, sVreg1,
                        tail1);
                    Max<float, MaskMergeMode::MERGING>(maxVreg, maxVreg, sVreg1, tail1);
                }
            }
            ReduceMax(lmVreg, maxVreg, full);
            if constexpr (IsFirstKvSTile) {
                StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(gmUb, lmVreg, gmUreg, 1);
            } else {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(gmVreg, gmUb);
                Max(hmVreg, lmVreg, gmVreg, full);
                FusedExpSub(dmVreg, gmVreg, hmVreg, full);
                StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(gmUb, hmVreg, gmUreg, 1);
                StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(dmUb, dmVreg, dmUreg, 1);
            }
        }
        vstas(gmUreg, gmUb, 0, POST_UPDATE);
        if constexpr (!IsFirstKvSTile) {
            vstas(dmUreg, dmUb, 0, POST_UPDATE);
        }
    }

    template <bool IsFirstKvSTile>
    static __simd_vf__ inline void ComputePAndUpdateSum(__ubuf__ ElementOutput* pUb, __ubuf__ float* sUb,
                                                        __ubuf__ float* gmUb, __ubuf__ float* glUb,
                                                        __ubuf__ float* dmUb, uint16_t m, uint32_t firstTail,
                                                        uint32_t secondTail, uint32_t tailCols, uint32_t blockStride,
                                                        uint16_t s2BaseSize, uint16_t nLoop, uint16_t hasNTail,
                                                        uint16_t hasSecondTail)
    {
        using namespace AscendC::Reg;
        constexpr static CastTrait castTraitZeroRound = {RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING,
                                                         AscendC::RoundMode::CAST_ROUND};
        RegTensor<float> sVreg0;
        RegTensor<float> sVreg1;
        RegTensor<float> pVreg0;
        RegTensor<float> pVreg1;
        RegTensor<float> sumVreg;
        RegTensor<float> llVreg;
        RegTensor<float> hmVreg;
        RegTensor<float> dmVreg;
        RegTensor<float> glVreg;
        RegTensor<ElementOutput> pVreg160;
        RegTensor<ElementOutput> pVreg161;
        RegTensor<ElementOutput> packedVreg;
        RegTensor<ElementOutput> packedTmpVreg;
        UnalignReg glUreg;
        MaskReg full = CreateMask<float, MaskPattern::ALL>();
        MaskReg outputFull = CreateMask<ElementOutput, MaskPattern::ALL>();
        MaskReg tail0 = UpdateMask<float>(firstTail);
        MaskReg tail1 = UpdateMask<float>(secondTail);
        MaskReg outputTail = UpdateMask<ElementOutput>(tailCols);
        for (uint16_t i = 0; i < m; ++i) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(hmVreg, gmUb + i);
            Duplicate(sumVreg, 0.0f);
            for (uint16_t j = 0; j < nLoop; ++j) {
                LoadAlign(sVreg0, sUb + i * s2BaseSize + j * P_STORE_COL_COUNT);
                LoadAlign(sVreg1, sUb + i * s2BaseSize + j * P_STORE_COL_COUNT + FLOAT_VECTOR_SIZE);
                FusedExpSub(pVreg0, sVreg0, hmVreg, full);
                FusedExpSub(pVreg1, sVreg1, hmVreg, full);
                Cast<ElementOutput, float, castTraitZeroRound>(pVreg160, pVreg0, full);
                Cast<ElementOutput, float, castTraitZeroRound>(pVreg161, pVreg1, full);
                DeInterleave(packedVreg, packedTmpVreg, pVreg160, pVreg161);
                // NZ: advance eight C0 blocks for each pair of FP32 registers.
                StoreAlign<ElementOutput, DataCopyMode::DATA_BLOCK_COPY>(
                    pUb + i * ELE_NUM_PER_C0 + j * P_STORE_COL_COUNT * blockStride, packedVreg, blockStride,
                    outputFull);
                Add(pVreg0, pVreg0, pVreg1, full);
                Add(sumVreg, sumVreg, pVreg0, full);
            }
            for (uint16_t j = 0; j < hasNTail; ++j) {
                LoadAlign(sVreg0, sUb + i * s2BaseSize + (nLoop + j) * P_STORE_COL_COUNT);
                FusedExpSub(pVreg0, sVreg0, hmVreg, tail0);
                Cast<ElementOutput, float, castTraitZeroRound>(pVreg160, pVreg0, full);
                DeInterleave(packedVreg, packedTmpVreg, pVreg160, pVreg160);
                for (uint16_t k = 0; k < hasSecondTail; ++k) {
                    LoadAlign(sVreg1,
                              sUb + i * s2BaseSize + (nLoop + j) * P_STORE_COL_COUNT + (k + 1U) * FLOAT_VECTOR_SIZE);
                    FusedExpSub(pVreg1, sVreg1, hmVreg, tail1);
                    Cast<ElementOutput, float, castTraitZeroRound>(pVreg161, pVreg1, full);
                    DeInterleave(packedVreg, packedTmpVreg, pVreg160, pVreg161);
                    Add<float, MaskMergeMode::MERGING>(pVreg0, pVreg0, pVreg1, tail1);
                }
                StoreAlign<ElementOutput, DataCopyMode::DATA_BLOCK_COPY>(
                    pUb + i * ELE_NUM_PER_C0 + (nLoop + j) * P_STORE_COL_COUNT * blockStride, packedVreg, blockStride,
                    outputTail);
                Add<float, MaskMergeMode::MERGING>(sumVreg, sumVreg, pVreg0, tail0);
            }
            ReduceSum(llVreg, sumVreg, full);
            if constexpr (IsFirstKvSTile) {
                StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(glUb, llVreg, glUreg, 1);
            } else {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(dmVreg, dmUb + i);
                LoadAlign<float, LoadDist::DIST_BRC_B32>(glVreg, glUb);
                Mul(glVreg, glVreg, dmVreg, full);
                Add(glVreg, glVreg, llVreg, full);
                StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(glUb, glVreg, glUreg, 1);
            }
        }
        vstas(glUreg, glUb, 0, POST_UPDATE);
    }

    float scaleValue;
    AscendC::LocalTensor<float> sBuffers[S_P_STAGES];
    AscendC::LocalTensor<ElementOutput> pBuffers[S_P_STAGES];
    AscendC::LocalTensor<float> dmBuffers[P_L1_STAGES];
    AscendC::LocalTensor<float> runningMax;
    AscendC::LocalTensor<float> runningSum;
};

} // namespace NpuArch::Epilogue::Block

#endif // GBSA_ARCH92_ONLINE_SOFTMAX_HPP
