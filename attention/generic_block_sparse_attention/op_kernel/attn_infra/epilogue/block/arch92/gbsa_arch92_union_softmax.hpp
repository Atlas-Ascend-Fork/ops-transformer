/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSA_ARCH92_UNION_SOFTMAX_HPP
#define GBSA_ARCH92_UNION_SOFTMAX_HPP

#include <type_traits>
#include "gbsa_arch92_fp8_softmax.hpp"
#include "gbsa_arch92_union_mask.hpp"
#include "../../../arch/gbsa_cross_core_sync.hpp"
#include "../../../arch/gbsa_resource.hpp"
#include "../../../gbsa_gemm_coord.hpp"
#include "../../../../tla/gbsa_tla_tensor.hpp"

namespace NpuArch::Epilogue::Block {

template <class ElementOutput>
class GbsaArch92UnionSoftmax {
    static constexpr uint32_t LANES = 64U;
    static constexpr bool IS_FP8 = std::is_same_v<ElementOutput, fp8_e4m3fn_t>;
    static constexpr uint32_t N_Z_ROWS = 32U / sizeof(ElementOutput);
    static constexpr uint32_t N_Z_COLS = 16U;
    static constexpr uint32_t S_P_STAGES = 2U;
    static constexpr uint32_t P_L1_STAGES = GbsaRegularA6::P_L1_STAGES;
    static constexpr float EMPTY_MAX = GbsaArch92UnionMask<true>::EMPTY_MAX;
    static_assert(IS_FP8 || sizeof(ElementOutput) == 2U);

public:
    using ElementInput = float;

    template <class ArchTag>
    __aicore__ inline GbsaArch92UnionSoftmax(Arch::Resource<ArchTag>& resource, float scale,
                                             const GbsaRegularA6::UbLayout& ub)
        : scale_(scale),
          scorePitch_(ub.qRows)
    {
        const uint32_t tileElements = ub.qRows * ub.kvRows;
        tileElements_ = tileElements;
        statsRows_ = ub.statsRows;
        for (uint32_t slot = 0; slot < S_P_STAGES; ++slot) {
            probabilities_[slot] =
                resource.ubBuf.template GetBufferByByte<ElementOutput>(ub.p + slot * tileElements * sizeof(uint16_t));
        }
        // AscendC::LocalTensor is 96 B and bisheng counts every one of them in the AIV
        // kernel frame (which is capped at 4096 B).  Keep only the ones that are really
        // needed as tensors and carry raw __ubuf__ pointers for the rest.
        scoresBase_ = reinterpret_cast<__ubuf__ float*>(resource.ubBuf.template GetBufferByByte<float>(0).GetPhyAddr());
        dmBase_ = reinterpret_cast<__ubuf__ float*>(resource.ubBuf.template GetBufferByByte<float>(ub.dm).GetPhyAddr());
        runningMax_ =
            reinterpret_cast<__ubuf__ float*>(resource.ubBuf.template GetBufferByByte<float>(ub.gm).GetPhyAddr());
        runningSum_ =
            reinterpret_cast<__ubuf__ float*>(resource.ubBuf.template GetBufferByByte<float>(ub.gl).GetPhyAddr());
        maskUb_ = resource.ubBuf.template GetBufferByByte<int32_t>(GbsaRegularA6::UnionMaskOffset(ub));
    }

    __aicore__ inline void SetExactMask(const AscendC::GlobalTensor<int32_t>& mask)
    {
        mask_ = mask;
    }

    template <class TensorP>
    __aicore__ inline void operator()(TensorP& l1P, GemmCoord tile, bool firstKvTile, uint32_t sSlot, uint32_t l1PSlot,
                                      Arch::CrossCoreFlag scoreFlag, Arch::CrossCoreFlag pFlag, uint64_t maskOffset,
                                      uint32_t heads, bool lastKvTile)
    {
        const uint32_t rows = tile.m();
        const uint32_t kv = tile.n();
        const uint32_t kvRound = RoundUp(kv, N_Z_COLS);
        const uint32_t rowsRound = RoundUp(rows, N_Z_ROWS);
        auto* scores = scoresBase_ + sSlot * tileElements_;
        auto* probabilities = reinterpret_cast<__ubuf__ ElementOutput*>(probabilities_[sSlot].GetPhyAddr());
        auto* maximum = runningMax_;
        auto* sum = runningSum_;
        auto* delta = dmBase_ + l1PSlot * statsRows_;

        GbsaArch92UnionMask<true>::CopyTile(maskUb_, mask_[maskOffset], kv);
        auto* mask = reinterpret_cast<__ubuf__ int32_t*>(maskUb_.GetPhyAddr());
        Arch::CrossCoreWaitFlag<4, PIPE_V>(scoreFlag);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(sSlot + 2U);
        // bisheng 15.0.5: a runtime branch inside a __simd_vf__ function makes the VF
        // instruction selector crash (SIGSEGV in "HiIPU VF DAG->DAG Pattern Instruction
        // Selection").  Dispatch the branch-free template variants from here instead.
        if (scale_ > 0.0F) {
            RunRows<true>(scores, probabilities, mask, maximum, sum, delta, kv, kvRound, rows, rowsRound, heads,
                          firstKvTile);
        } else {
            RunRows<false>(scores, probabilities, mask, maximum, sum, delta, kv, kvRound, rows, rowsRound, heads,
                           firstKvTile);
        }
        if (lastKvTile) {
            GbsaArch92UnionMask<true>::FixEmptyRows(maximum, sum, rows);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(sSlot);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(sSlot);
        Arch::CrossCoreSetFlag<4, PIPE_V>(scoreFlag);

        // The DN store produces the complete nZ tile including zero padding.
        Arch::CrossCoreWaitFlag<4, PIPE_MTE3>(pFlag);
        AscendC::DataCopy(l1P.data()[l1P.layout()(l1P.coord())], probabilities_[sSlot], rowsRound * kvRound);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(sSlot + 2U);
        Arch::CrossCoreSetFlag<4, PIPE_MTE3>(pFlag);
        AscendC::PipeBarrier<PIPE_V>();
    }

private:
    template <bool StableCenter>
    __aicore__ inline void RunRows(__ubuf__ float* scores, __ubuf__ ElementOutput* probabilities,
                                   __ubuf__ int32_t* mask, __ubuf__ float* maximum, __ubuf__ float* sum,
                                   __ubuf__ float* delta, uint32_t kv, uint32_t kvRound, uint32_t rows,
                                   uint32_t rowsRound, uint32_t heads, bool firstKvTile)
    {
        for (uint32_t rowBase = 0; rowBase < rows; rowBase += LANES) {
            const uint32_t activeRows = min(rows - rowBase, LANES);
            const uint32_t paddedRows = min(rowsRound - rowBase, LANES);
            auto* p = probabilities + rowBase * kvRound;
            if (firstKvTile) {
                ComputeDn<true, StableCenter>(scores + rowBase, mask, p, maximum + rowBase, sum + rowBase,
                                              delta + rowBase, kv, kvRound, scorePitch_, rowBase, heads, activeRows,
                                              paddedRows, scale_);
            } else {
                ComputeDn<false, StableCenter>(scores + rowBase, mask, p, maximum + rowBase, sum + rowBase,
                                               delta + rowBase, kv, kvRound, scorePitch_, rowBase, heads, activeRows,
                                               paddedRows, scale_);
            }
        }
    }
    static __simd_callee__ inline void StoreProbability(__ubuf__ ElementOutput* dst,
                                                        AscendC::Reg::RegTensor<float>& probability, uint32_t kvRound,
                                                        AscendC::Reg::MaskReg& active, AscendC::Reg::MaskReg& padded)
    {
        using namespace AscendC::Reg;
        RegTensor<ElementOutput> packed, unused;
        if constexpr (IS_FP8) {
            static constexpr CastTrait trait = {RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING,
                                                AscendC::RoundMode::CAST_RINT};
            RegTensor<float> scaled;
            RegTensor<ElementOutput> converted, halfPacked;
            Muls(scaled, probability, FP8_P_QUANT_SCALE, active);
            Cast<ElementOutput, float, trait>(converted, scaled, active);
            DeInterleave(
                reinterpret_cast<RegTensor<uint16_t>&>(halfPacked), reinterpret_cast<RegTensor<uint16_t>&>(unused),
                reinterpret_cast<RegTensor<uint16_t>&>(converted), reinterpret_cast<RegTensor<uint16_t>&>(converted));
            DeInterleave(packed, unused, halfPacked, halfPacked);
        } else {
            static constexpr CastTrait trait = {RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING,
                                                AscendC::RoundMode::CAST_ROUND};
            RegTensor<ElementOutput> converted;
            Cast<ElementOutput, float, trait>(converted, probability, active);
            DeInterleave(packed, unused, converted, converted);
        }
        // Each 32-byte block holds Q lanes at one KV position.
        StoreAlign<ElementOutput, DataCopyMode::DATA_BLOCK_COPY>(dst, packed, kvRound, padded);
    }

    template <bool FirstKvTile, bool StableCenter>
    static __simd_callee__ inline void AccumulateProbability(
        __ubuf__ float* scoreRow, __ubuf__ ElementOutput* dst, AscendC::Reg::RegTensor<float>& subtotal,
        AscendC::Reg::RegTensor<float>& rawMax, AscendC::Reg::RegTensor<float>& center,
        AscendC::Reg::RegTensor<float>& offset, AscendC::Reg::RegTensor<float>& excluded,
        AscendC::Reg::RegTensor<float>& zero, float scale, uint32_t kvRound, AscendC::Reg::MaskReg& loadLanes,
        AscendC::Reg::MaskReg& active, AscendC::Reg::MaskReg& padded)
    {
        using namespace AscendC::Reg;
        RegTensor<float> score, probability;
        MaskReg masked;
        LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(score, scoreRow, 1U, loadLanes);
        if constexpr (StableCenter) {
            Sub(probability, score, rawMax, active);
            Muls(probability, probability, scale, active);
            if constexpr (!FirstKvTile) {
                Add(probability, probability, offset, active);
            }
            Exp(probability, probability, active);
        } else {
            FusedExpSub(probability, score, center, active);
        }
        Compare<float, AscendC::CMPMODE::EQ>(masked, score, excluded, active);
        Select(probability, zero, probability, masked);
        Add(subtotal, subtotal, probability, active);
        StoreProbability(dst, probability, kvRound, active, padded);
    }

    template <bool FirstKvTile, bool StableCenter>
    static __simd_vf__ inline void ComputeDn(__ubuf__ float* scores, __ubuf__ int32_t* mask, __ubuf__ ElementOutput* p,
                                             __ubuf__ float* maximum, __ubuf__ float* sum, __ubuf__ float* delta,
                                             uint32_t kv, uint32_t kvRound, uint32_t scorePitch, uint32_t rowBase,
                                             uint32_t heads, uint32_t rows, uint32_t paddedRows, float scale)
    {
        using namespace AscendC::Reg;
        uint32_t activeRows = rows;
        MaskReg active = UpdateMask<float>(activeRows);
        // A narrow Q tile can have fewer score columns than the 32-row FP8 P fractal.
        uint32_t loadRows = min(paddedRows, scorePitch);
        MaskReg loadLanes = UpdateMask<float>(loadRows);
        MaskReg padded = UpdateMask<ElementOutput>(paddedRows);
        MaskReg intLanes = CreateMask<int32_t, MaskPattern::ALL>();
        RegTensor<int32_t> lane, token, boundary, one, tokenBit, word, zeroInt;
        RegTensor<float> score, rawMax, tileMax, oldMax, mergedMax, center, offset, rescale, oldSum;
        RegTensor<float> excluded, zero, sum0, sum1, sum2, sum3;
        MaskReg selected, empty;
        Arange<int32_t>(lane, 0);
        Duplicate(one, 1);
        Duplicate(zeroInt, 0);
        Duplicate(token, static_cast<int32_t>(rowBase / heads));
        for (uint32_t i = (rowBase / heads + 1U) * heads - rowBase; i < rows; i += heads) {
            Duplicate(boundary, static_cast<int32_t>(i));
            Compare<int32_t, AscendC::CMPMODE::GE>(selected, lane, boundary, intLanes);
            Add<int32_t, MaskMergeMode::MERGING>(token, token, one, selected);
        }
        ShiftLeft(tokenBit, one, token, intLanes);

        constexpr bool stableCenter = StableCenter;
        Duplicate(excluded, EMPTY_MAX);
        Duplicate(zero, 0.0F);
        Duplicate(rawMax, EMPTY_MAX);
        // Each loaded DN row is one KV position across the current Q lanes.
        for (uint32_t i = 0; i < kv; ++i) {
            LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(score, scores + i * scorePitch, 1U, loadLanes);
            LoadAlign<int32_t, LoadDist::DIST_BRC_B32>(word, mask + i);
            And(word, word, tokenBit, intLanes);
            Compare<int32_t, AscendC::CMPMODE::NE>(selected, word, zeroInt, intLanes);
            if (!stableCenter) {
                Muls(score, score, scale, active);
            }
            Select(score, score, excluded, selected);
            StoreAlign(scores + i * scorePitch, score, active);
            Max(rawMax, rawMax, score, active);
        }
        for (uint32_t i = kv; i < kvRound; ++i) {
            StoreAlign(scores + i * scorePitch, excluded, active);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

        tileMax = rawMax;
        if (stableCenter) {
            Compare<float, AscendC::CMPMODE::EQ>(empty, rawMax, excluded, active);
            Muls(tileMax, rawMax, scale, active);
            Select(tileMax, excluded, tileMax, empty);
        }
        if constexpr (FirstKvTile) {
            mergedMax = tileMax;
        } else {
            LoadAlign(oldMax, maximum);
            Max(mergedMax, oldMax, tileMax, active);
            FusedExpSub(rescale, oldMax, mergedMax, active);
            StoreAlign(delta, rescale, active);
        }
        StoreAlign(maximum, mergedMax, active);

        Compare<float, AscendC::CMPMODE::EQ>(empty, mergedMax, excluded, active);
        Select(center, zero, mergedMax, empty);
        if (stableCenter) {
            Select(rawMax, zero, rawMax, empty);
            if constexpr (!FirstKvTile) {
                Sub(offset, tileMax, center, active);
            }
        }

        Duplicate(sum0, 0.0F);
        Duplicate(sum1, 0.0F);
        Duplicate(sum2, 0.0F);
        Duplicate(sum3, 0.0F);
        // As on A5, keep four independent KV accumulators and merge their sums pairwise.
        const uint32_t quarter = kvRound / 4U;
        for (uint32_t i = 0; i < quarter; ++i) {
            const uint32_t c1 = i + quarter;
            const uint32_t c2 = c1 + quarter;
            const uint32_t c3 = c2 + quarter;
            AccumulateProbability<FirstKvTile, StableCenter>(scores + i * scorePitch, p + i * N_Z_ROWS, sum0, rawMax,
                                                             center, offset, excluded, zero, scale, kvRound, loadLanes,
                                                             active, padded);
            AccumulateProbability<FirstKvTile, StableCenter>(scores + c1 * scorePitch, p + c1 * N_Z_ROWS, sum1, rawMax,
                                                             center, offset, excluded, zero, scale, kvRound, loadLanes,
                                                             active, padded);
            AccumulateProbability<FirstKvTile, StableCenter>(scores + c2 * scorePitch, p + c2 * N_Z_ROWS, sum2, rawMax,
                                                             center, offset, excluded, zero, scale, kvRound, loadLanes,
                                                             active, padded);
            AccumulateProbability<FirstKvTile, StableCenter>(scores + c3 * scorePitch, p + c3 * N_Z_ROWS, sum3, rawMax,
                                                             center, offset, excluded, zero, scale, kvRound, loadLanes,
                                                             active, padded);
        }
        Add(sum0, sum0, sum2, active);
        Add(sum1, sum1, sum3, active);
        Add(sum0, sum0, sum1, active);
        if constexpr (!FirstKvTile) {
            LoadAlign(oldSum, sum);
            Mul(oldSum, oldSum, rescale, active);
            Add(sum0, oldSum, sum0, active);
        }
        StoreAlign(sum, sum0, active);
    }

    float scale_;
    uint32_t scorePitch_;
    uint32_t tileElements_ = 0U;
    uint32_t statsRows_ = 0U;
    __ubuf__ float* scoresBase_ = nullptr;
    __ubuf__ float* dmBase_ = nullptr;
    __ubuf__ float* runningMax_ = nullptr;
    __ubuf__ float* runningSum_ = nullptr;
    AscendC::LocalTensor<ElementOutput> probabilities_[S_P_STAGES];
    AscendC::LocalTensor<int32_t> maskUb_;
    AscendC::GlobalTensor<int32_t> mask_;
};

} // namespace NpuArch::Epilogue::Block

#endif // GBSA_ARCH92_UNION_SOFTMAX_HPP
