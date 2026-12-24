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
    static constexpr uint32_t LANES = GbsaRegularA6::UNION_P_ROWS;
    static constexpr bool IS_BF16 = std::is_same_v<ElementOutput, bfloat16_t>;
    static constexpr bool IS_FP8 = std::is_same_v<ElementOutput, fp8_e4m3fn_t>;
    // Match A5 FP8: scale scores in pass 1, then use FusedExpSub in pass 2.
    // Disable for the original positive-scale, center-before-scale path.
    static constexpr bool FP8_SCALE_BEFORE_MAX = true;
    // Disable to retain BF16 center-before-scale for large common score offsets.
    static constexpr bool BF16_SCALE_BEFORE_MAX = true;
    static constexpr bool FP8_MASK_IN_PASS1 = IS_FP8 && FP8_SCALE_BEFORE_MAX;
    static constexpr bool FP8_MERGE_CAST = true;
    static constexpr uint32_t FP8_FULL_KV = 256U;
    static constexpr bool PADDED_P = IS_FP8 ? GbsaRegularA6::UNION_PADDED_P8 : GbsaRegularA6::UNION_PADDED_P16;
    static constexpr uint32_t STRIPES = IS_FP8 ? GbsaRegularA6::UNION_FP8_STRIPES : 2U;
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
                resource.ubBuf.template GetBufferByByte<ElementOutput>(ub.p + slot * ((ub.lo - ub.p) / S_P_STAGES));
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
                                      uint32_t heads, bool lastKvTile, uint32_t stateRow, uint32_t maskBase,
                                      bool paired, uint32_t remainingKv)
    {
        const uint32_t rows = tile.m();
        const uint32_t kv = tile.n();
        const uint32_t kvRound = RoundUp(kv, N_Z_COLS);
        const uint32_t rowsRound = RoundUp(rows, N_Z_ROWS);
        auto* scores = scoresBase_ + sSlot * tileElements_;
        auto* probabilities = reinterpret_cast<__ubuf__ ElementOutput*>(probabilities_[sSlot].GetPhyAddr());
        auto* maximum = runningMax_ + stateRow;
        auto* sum = runningSum_ + stateRow;
        auto* delta = dmBase_ + l1PSlot * statsRows_ + stateRow;

        // Both halves read the same mask words, with token bits relative to the original group.
        if (!paired || (firstKvTile && stateRow == 0U)) {
            auto maskSlot = maskUb_[maskBase];
            GbsaArch92UnionMask<true>::CopyTile(maskSlot, mask_[maskOffset], kv);
        }
        auto* mask = reinterpret_cast<__ubuf__ int32_t*>(maskUb_.GetPhyAddr()) + maskBase;
        Arch::CrossCoreWaitFlag<4, PIPE_V>(scoreFlag);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(sSlot + 2U);
        // bisheng 15.0.5: a runtime branch inside a __simd_vf__ function makes the VF
        // instruction selector crash (SIGSEGV in "HiIPU VF DAG->DAG Pattern Instruction
        // Selection").  Dispatch the branch-free template variants from here instead.
        constexpr bool scaleBeforeMax = (IS_FP8 && FP8_SCALE_BEFORE_MAX) || (IS_BF16 && BF16_SCALE_BEFORE_MAX);
        if (!scaleBeforeMax && scale_ > 0.0F) {
            RunRows<true>(scores, probabilities, mask, maximum, sum, delta, kv, kvRound, rows, rowsRound, heads,
                          firstKvTile, stateRow);
        } else {
            RunRows<false>(scores, probabilities, mask, maximum, sum, delta, kv, kvRound, rows, rowsRound, heads,
                           firstKvTile, stateRow);
        }
        if constexpr (IS_FP8) {
            // RunRows is the last reader of S. The mask prefetch and empty-row fixup use
            // separate UB regions. Keep P ownership with MTE3 until its L1 copy finishes.
            Arch::CrossCoreSetFlag<4, PIPE_V>(scoreFlag);
        }
        // While V finishes the second half, MTE2 can fill the opposite mask slot.
        // A successor implies a full current tile. Copy only live words on the tail.
        if (paired && stateRow != 0U && remainingKv != 0U) {
            auto nextSlot = maskUb_[kv - maskBase];
            GbsaArch92UnionMask<true>::CopyTile(nextSlot, mask_[maskOffset + kv], min(kv, remainingKv));
        }
        if (lastKvTile) {
            GbsaArch92UnionMask<true>::FixEmptyRows(maximum, sum, rows);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(sSlot);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(sSlot);
        if constexpr (!IS_FP8) {
            Arch::CrossCoreSetFlag<4, PIPE_V>(scoreFlag);
        }

        Arch::CrossCoreWaitFlag<4, PIPE_MTE3>(pFlag);
        const auto dst = l1P.layout()(l1P.coord());
        if constexpr (IS_FP8 && PADDED_P) {
            // UB [quarter][plane][KV][32 rows] -> L1 [plane][quarter][KV][32 rows].
            // Copy all four quarters of one plane, skipping the other plane and both pads.
            const uint32_t quarter = kvRound / STRIPES;
            const uint32_t stride = quarter + GbsaRegularA6::UNION_P_PAD_BLOCKS;
            AscendC::DataCopyParams params;
            params.blockCount = STRIPES;
            params.blockLen = quarter;
            params.srcStride = 2U * stride - quarter;
            params.dstStride = 0U;
            for (uint32_t row = 0; row < rowsRound; row += LANES) {
                const uint32_t src = row * STRIPES * stride;
                const uint32_t out = dst + row * kvRound;
                AscendC::DataCopy(l1P.data()[out], probabilities_[sSlot][src], params);
                if (row + N_Z_ROWS < rowsRound) {
                    AscendC::DataCopy(l1P.data()[out + N_Z_ROWS * kvRound],
                                      probabilities_[sSlot][src + N_Z_ROWS * stride], params);
                }
            }
        } else if constexpr (PADDED_P) {
            // Split each 64-row group into two KV halves. Skip the UB pad and interleave
            // the halves in L1. Only copy live 16-row planes from a partial final group.
            const uint32_t halfKv = kvRound / 2U;
            const uint32_t stride = halfKv + GbsaRegularA6::UNION_P_PAD_BLOCKS;
            AscendC::DataCopyParams params;
            params.blockLen = halfKv;
            params.srcStride = GbsaRegularA6::UNION_P_PAD_BLOCKS;
            params.dstStride = halfKv;
            for (uint32_t row = 0; row < rowsRound; row += LANES) {
                params.blockCount = min(rowsRound - row, LANES) / N_Z_ROWS;
                const uint32_t src = row * 2U * stride;
                const uint32_t out = dst + row * kvRound;
                AscendC::DataCopy(l1P.data()[out], probabilities_[sSlot][src], params);
                AscendC::DataCopy(l1P.data()[out + halfKv * N_Z_ROWS], probabilities_[sSlot][src + LANES * stride],
                                  params);
            }
        } else {
            AscendC::DataCopy(l1P.data()[dst], probabilities_[sSlot], rowsRound * kvRound);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(sSlot + 2U);
        Arch::CrossCoreSetFlag<4, PIPE_MTE3>(pFlag);
        AscendC::PipeBarrier<PIPE_V>();
    }

private:
    template <bool StableCenter, uint32_t Columns, uint32_t Pitch, uint32_t Rows>
    __aicore__ inline void RunBf16Rows(__ubuf__ float* scores, __ubuf__ int32_t* mask, __ubuf__ ElementOutput* p,
                                       __ubuf__ float* maximum, __ubuf__ float* sum, __ubuf__ float* delta,
                                       uint32_t rowBase, uint32_t heads, bool firstKvTile)
    {
        if (firstKvTile) {
            ComputeDn<true, StableCenter, false, Columns, Pitch, Rows>(
                scores, mask, p, maximum, sum, delta, Columns, Columns, Pitch, rowBase, heads, Rows, Rows, scale_);
        } else {
            ComputeDn<false, StableCenter, false, Columns, Pitch, Rows>(
                scores, mask, p, maximum, sum, delta, Columns, Columns, Pitch, rowBase, heads, Rows, Rows, scale_);
        }
    }

    template <bool StableCenter>
    __aicore__ inline void RunRows(__ubuf__ float* scores, __ubuf__ ElementOutput* probabilities,
                                   __ubuf__ int32_t* mask, __ubuf__ float* maximum, __ubuf__ float* sum,
                                   __ubuf__ float* delta, uint32_t kv, uint32_t kvRound, uint32_t rows,
                                   uint32_t rowsRound, uint32_t heads, bool firstKvTile, uint32_t stateRow)
    {
        if constexpr (FP8_MASK_IN_PASS1 && !StableCenter) {
            if (rows == LANES && scorePitch_ == LANES && kv == FP8_FULL_KV) {
                if (firstKvTile) {
                    ComputeDn<true, false, true>(scores, mask, probabilities, maximum, sum, delta, kv, kvRound,
                                                 scorePitch_, stateRow, heads, rows, rowsRound, scale_);
                } else {
                    ComputeDn<false, false, true>(scores, mask, probabilities, maximum, sum, delta, kv, kvRound,
                                                  scorePitch_, stateRow, heads, rows, rowsRound, scale_);
                }
                return;
            }
        }
        for (uint32_t rowBase = 0; rowBase < rows; rowBase += LANES) {
            const uint32_t activeRows = min(rows - rowBase, LANES);
            const uint32_t paddedRows = min(rowsRound - rowBase, LANES);
            const uint32_t pPitch = PADDED_P ? kvRound + STRIPES * GbsaRegularA6::UNION_P_PAD_BLOCKS : kvRound;
            auto* p = probabilities + rowBase * pPitch;
            if constexpr (IS_BF16 && (StableCenter || BF16_SCALE_BEFORE_MAX)) {
                // Match the physical score pitch. A 96-row group uses two VF calls (64 + 32).
                if (kv == 256U && scorePitch_ == 64U && activeRows == 64U) {
                    RunBf16Rows<StableCenter, 256U, 64U, 64U>(scores + rowBase, mask, p, maximum + rowBase,
                                                              sum + rowBase, delta + rowBase, stateRow + rowBase, heads,
                                                              firstKvTile);
                    continue;
                }
                if (kv == 128U && scorePitch_ == 64U && activeRows == 64U) {
                    RunBf16Rows<StableCenter, 128U, 64U, 64U>(scores + rowBase, mask, p, maximum + rowBase,
                                                              sum + rowBase, delta + rowBase, stateRow + rowBase, heads,
                                                              firstKvTile);
                    continue;
                }
                if (kv == 64U && scorePitch_ == 128U && activeRows == 64U) {
                    RunBf16Rows<StableCenter, 64U, 128U, 64U>(scores + rowBase, mask, p, maximum + rowBase,
                                                              sum + rowBase, delta + rowBase, stateRow + rowBase, heads,
                                                              firstKvTile);
                    continue;
                }
                if (kv == 64U && scorePitch_ == 128U && activeRows == 32U) {
                    RunBf16Rows<StableCenter, 64U, 128U, 32U>(scores + rowBase, mask, p, maximum + rowBase,
                                                              sum + rowBase, delta + rowBase, stateRow + rowBase, heads,
                                                              firstKvTile);
                    continue;
                }
            }
            if (firstKvTile) {
                ComputeDn<true, StableCenter>(scores + rowBase, mask, p, maximum + rowBase, sum + rowBase,
                                              delta + rowBase, kv, kvRound, scorePitch_, stateRow + rowBase, heads,
                                              activeRows, paddedRows, scale_);
            } else {
                ComputeDn<false, StableCenter>(scores + rowBase, mask, p, maximum + rowBase, sum + rowBase,
                                               delta + rowBase, kv, kvRound, scorePitch_, stateRow + rowBase, heads,
                                               activeRows, paddedRows, scale_);
            }
        }
    }

    // Transpose KV-major cast results into nZ order, one 32-byte block (8 words) at a time.
    // FP8 packs four stripes across two Q planes. BF16/FP16 pack two stripes across four planes.
    static __simd_callee__ inline void MakeStripeIndex(AscendC::Reg::RegTensor<uint32_t>& index,
                                                       AscendC::Reg::RegTensor<int32_t>& lane,
                                                       AscendC::Reg::MaskReg& full)
    {
        using namespace AscendC::Reg;
        // Output [plane | stripe | word:3] reads [stripe | plane | word:3].
        constexpr int16_t stripeBits = IS_FP8 ? 2 : 1;
        constexpr int16_t planeBits = 3 - stripeBits;
        RegTensor<int32_t> bits, word, stripe, plane;
        Duplicate(bits, 7);
        And(word, lane, bits, full);
        Duplicate(bits, ((1 << stripeBits) - 1) << 3);
        And(stripe, lane, bits, full);
        ShiftLefts(stripe, stripe, planeBits, full);
        Duplicate(bits, ((1 << planeBits) - 1) << (3 + stripeBits));
        And(plane, lane, bits, full);
        ShiftRights(plane, plane, stripeBits, full);
        Or(word, word, stripe, full);
        Or(reinterpret_cast<RegTensor<int32_t>&>(index), word, plane, full);
    }

    static __simd_callee__ inline void StoreFp8Stripes(__ubuf__ ElementOutput* dst,
                                                       AscendC::Reg::RegTensor<ElementOutput>& p0,
                                                       AscendC::Reg::RegTensor<ElementOutput>& p1,
                                                       AscendC::Reg::RegTensor<ElementOutput>& p2,
                                                       AscendC::Reg::RegTensor<ElementOutput>& p3,
                                                       AscendC::Reg::RegTensor<uint32_t>& index, uint32_t quarter,
                                                       AscendC::Reg::MaskReg& padded)
    {
        using namespace AscendC::Reg;
        RegTensor<uint16_t> lo, hi, unused;
        RegTensor<ElementOutput> compact, ignored;
        DeInterleave(lo, unused, reinterpret_cast<RegTensor<uint16_t>&>(p0),
                     reinterpret_cast<RegTensor<uint16_t>&>(p1));
        DeInterleave(hi, unused, reinterpret_cast<RegTensor<uint16_t>&>(p2),
                     reinterpret_cast<RegTensor<uint16_t>&>(p3));
        DeInterleave(compact, ignored, reinterpret_cast<RegTensor<ElementOutput>&>(lo),
                     reinterpret_cast<RegTensor<ElementOutput>&>(hi));
        if constexpr (PADDED_P) {
            // DeInterleave already yields four pairs of 32-byte planes in quarter order.
            StoreAlign<ElementOutput, DataCopyMode::DATA_BLOCK_COPY>(
                dst, compact, quarter + GbsaRegularA6::UNION_P_PAD_BLOCKS, padded);
        } else {
            StoreStripes(dst, compact, index, quarter, padded);
        }
    }

    static __simd_callee__ inline void StoreStripes(__ubuf__ ElementOutput* dst,
                                                    AscendC::Reg::RegTensor<ElementOutput>& compact,
                                                    AscendC::Reg::RegTensor<uint32_t>& index, uint32_t stride,
                                                    AscendC::Reg::MaskReg& padded)
    {
        using namespace AscendC::Reg;
        RegTensor<uint32_t> stripes;
        Gather(stripes, reinterpret_cast<RegTensor<uint32_t>&>(compact), index);
        StoreAlign<ElementOutput, DataCopyMode::DATA_BLOCK_COPY>(
            dst, reinterpret_cast<RegTensor<ElementOutput>&>(stripes), stride, padded);
    }

    template <bool FirstKvTile, bool StableCenter>
    static __simd_callee__ inline void AccumulateProbability(
        __ubuf__ float* scoreRow, AscendC::Reg::RegTensor<ElementOutput>& converted,
        AscendC::Reg::RegTensor<float>& subtotal, AscendC::Reg::RegTensor<float>& rawMax,
        AscendC::Reg::RegTensor<float>& center, AscendC::Reg::RegTensor<float>& offset,
        AscendC::Reg::RegTensor<float>& excluded, AscendC::Reg::RegTensor<float>& zero, float scale,
        AscendC::Reg::MaskReg& loadLanes, AscendC::Reg::MaskReg& active)
    {
        using namespace AscendC::Reg;
        RegTensor<float> score, probability;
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
        if constexpr (!FP8_MASK_IN_PASS1 || StableCenter) {
            MaskReg masked;
            Compare<float, AscendC::CMPMODE::EQ>(masked, score, excluded, active);
            Select(probability, zero, probability, masked);
        }
        Add(subtotal, subtotal, probability, active);
        if constexpr (IS_FP8) {
            static constexpr CastTrait trait = {RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING,
                                                AscendC::RoundMode::CAST_RINT};
            Muls(probability, probability, FP8_P_QUANT_SCALE, active);
            Cast<ElementOutput, float, trait>(converted, probability, active);
        } else {
            static constexpr CastTrait trait = {RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING,
                                                AscendC::RoundMode::CAST_ROUND};
            Cast<ElementOutput, float, trait>(converted, probability, active);
        }
    }

    // Disable and rebuild for the single-accumulator Union baseline.
    static constexpr bool UNION_PASS1_X4 = true;

    template <bool FirstKvTile, bool StableCenter, bool FullFp8 = false, uint32_t Bf16Columns = 0U,
              uint32_t Bf16Pitch = 0U, uint32_t Bf16Rows = 0U>
    static __simd_vf__ inline void ComputeDn(__ubuf__ float* scores, __ubuf__ int32_t* mask, __ubuf__ ElementOutput* p,
                                             __ubuf__ float* maximum, __ubuf__ float* sum, __ubuf__ float* delta,
                                             uint32_t kv, uint32_t kvRound, uint32_t scorePitch, uint32_t rowBase,
                                             uint32_t heads, uint32_t rows, uint32_t paddedRows, float scale)
    {
        using namespace AscendC::Reg;
        if constexpr (FullFp8) {
            kv = kvRound = FP8_FULL_KV;
            scorePitch = rows = paddedRows = LANES;
        } else if constexpr (Bf16Columns != 0U) {
            kv = kvRound = Bf16Columns;
            scorePitch = Bf16Pitch;
            rows = paddedRows = Bf16Rows;
        }
        uint32_t activeRows = rows;
        MaskReg active = UpdateMask<float>(activeRows);
        // A narrow Q tile can have fewer score columns than the 32-row FP8 P fractal.
        uint32_t loadRows = min(paddedRows, scorePitch);
        MaskReg loadLanes = UpdateMask<float>(loadRows);
        uint32_t storeElements = STRIPES * (PADDED_P ? LANES : paddedRows);
        MaskReg padded = UpdateMask<ElementOutput>(storeElements);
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
        // Mask after scaling. exp(-inf - center) is zero, including padded columns.
        // Keep the max accumulators finite so two empty tiles never subtract infinities.
        constexpr bool maskInPass1 = FP8_MASK_IN_PASS1 && !StableCenter;
        Duplicate(excluded, maskInPass1 ? -__builtin_inff() : EMPTY_MAX);
        Duplicate(zero, 0.0F);
        Duplicate(rawMax, EMPTY_MAX);
        // Each DN row is one KV position. Keep four independent mask and maximum chains.
        const uint32_t bulk = UNION_PASS1_X4 ? kv / 4U * 4U : 0U;
        if constexpr (UNION_PASS1_X4) {
            RegTensor<float> s0, s1, s2, s3, max1, max2, max3;
            RegTensor<int32_t> w0, w1, w2, w3;
            MaskReg visible0, visible1, visible2, visible3;
            Duplicate(max1, EMPTY_MAX);
            Duplicate(max2, EMPTY_MAX);
            Duplicate(max3, EMPTY_MAX);
            for (uint32_t i = 0; i < bulk; i += 4U) {
                auto* row = scores + i * scorePitch;
                LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(s0, row, 1U, loadLanes);
                LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(s1, row + scorePitch, 1U, loadLanes);
                LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(s2, row + 2U * scorePitch, 1U, loadLanes);
                LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(s3, row + 3U * scorePitch, 1U, loadLanes);
                LoadAlign<int32_t, LoadDist::DIST_BRC_B32>(w0, mask + i);
                LoadAlign<int32_t, LoadDist::DIST_BRC_B32>(w1, mask + i + 1U);
                LoadAlign<int32_t, LoadDist::DIST_BRC_B32>(w2, mask + i + 2U);
                LoadAlign<int32_t, LoadDist::DIST_BRC_B32>(w3, mask + i + 3U);
                And(w0, w0, tokenBit, intLanes);
                And(w1, w1, tokenBit, intLanes);
                And(w2, w2, tokenBit, intLanes);
                And(w3, w3, tokenBit, intLanes);
                Compare<int32_t, AscendC::CMPMODE::NE>(visible0, w0, zeroInt, intLanes);
                Compare<int32_t, AscendC::CMPMODE::NE>(visible1, w1, zeroInt, intLanes);
                Compare<int32_t, AscendC::CMPMODE::NE>(visible2, w2, zeroInt, intLanes);
                Compare<int32_t, AscendC::CMPMODE::NE>(visible3, w3, zeroInt, intLanes);
                if constexpr (!StableCenter) {
                    Muls(s0, s0, scale, active);
                    Muls(s1, s1, scale, active);
                    Muls(s2, s2, scale, active);
                    Muls(s3, s3, scale, active);
                }
                Select(s0, s0, excluded, visible0);
                Select(s1, s1, excluded, visible1);
                Select(s2, s2, excluded, visible2);
                Select(s3, s3, excluded, visible3);
                StoreAlign(row, s0, active);
                StoreAlign(row + scorePitch, s1, active);
                StoreAlign(row + 2U * scorePitch, s2, active);
                StoreAlign(row + 3U * scorePitch, s3, active);
                Max(rawMax, rawMax, s0, active);
                Max(max1, max1, s1, active);
                Max(max2, max2, s2, active);
                Max(max3, max3, s3, active);
            }
            Max(rawMax, rawMax, max2, active);
            Max(max1, max1, max3, active);
            Max(rawMax, rawMax, max1, active);
        }
        // Only real positions have mask words. Padding is filled separately below.
        for (uint32_t i = bulk; i < kv; ++i) {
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

        if constexpr (maskInPass1) {
            Duplicate(excluded, EMPTY_MAX); // Running max and FixEmptyRows use the finite sentinel.
        }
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
        RegTensor<uint32_t> stripeIndex;
        if constexpr (!PADDED_P) {
            MakeStripeIndex(stripeIndex, lane, intLanes);
        }
        if constexpr (FullFp8) {
            // Two adjacent KV positions per quarter. Keep each running sum in KV order.
            constexpr uint32_t step = FP8_FULL_KV / 4U * LANES;
            static constexpr CastTrait trait = {RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING,
                                                AscendC::RoundMode::CAST_RINT};
            for (uint32_t i = 0; i < quarter; i += 2U) {
                auto* base = scores + i * LANES;
                RegTensor<float> even0, even1, even2, even3, odd0, odd1, odd2, odd3;
                LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(even0, base, 1U, loadLanes);
                LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(even1, base + 1U * step, 1U, loadLanes);
                LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(even2, base + 2U * step, 1U, loadLanes);
                LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(even3, base + 3U * step, 1U, loadLanes);
                FusedExpSub(even0, even0, center, active);
                LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(odd0, base + LANES, 1U, loadLanes);
                FusedExpSub(even1, even1, center, active);
                LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(odd1, base + 1U * step + LANES, 1U, loadLanes);
                FusedExpSub(even2, even2, center, active);
                LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(odd2, base + 2U * step + LANES, 1U, loadLanes);
                FusedExpSub(even3, even3, center, active);
                LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(odd3, base + 3U * step + LANES, 1U, loadLanes);
                FusedExpSub(odd0, odd0, center, active);
                Add(sum0, sum0, even0, active);
                FusedExpSub(odd1, odd1, center, active);
                Add(sum1, sum1, even1, active);
                FusedExpSub(odd2, odd2, center, active);
                Add(sum2, sum2, even2, active);
                FusedExpSub(odd3, odd3, center, active);
                Add(sum3, sum3, even3, active);
                Muls(even0, even0, FP8_P_QUANT_SCALE, active);
                Add(sum0, sum0, odd0, active);
                Muls(even1, even1, FP8_P_QUANT_SCALE, active);
                Add(sum1, sum1, odd1, active);
                Muls(even2, even2, FP8_P_QUANT_SCALE, active);
                Add(sum2, sum2, odd2, active);
                Muls(even3, even3, FP8_P_QUANT_SCALE, active);
                Add(sum3, sum3, odd3, active);
                if constexpr (FP8_MERGE_CAST && PADDED_P) {
                    // Pack [even0, odd0, even2, odd2] and [even1, odd1, even3, odd3] per lane.
                    // Split word pairs by quarter first, then split bytes by KV parity.
                    static constexpr CastTrait mergeOne = {RegLayout::ONE, SatMode::SAT, MaskMergeMode::MERGING,
                                                           AscendC::RoundMode::CAST_RINT};
                    static constexpr CastTrait mergeTwo = {RegLayout::TWO, SatMode::SAT, MaskMergeMode::MERGING,
                                                           AscendC::RoundMode::CAST_RINT};
                    static constexpr CastTrait mergeThree = {RegLayout::THREE, SatMode::SAT, MaskMergeMode::MERGING,
                                                             AscendC::RoundMode::CAST_RINT};
                    RegTensor<ElementOutput> packed02, packed13, even, odd;
                    RegTensor<uint16_t> low, high;
                    Cast<ElementOutput, float, trait>(packed02, even0, active);
                    Muls(odd0, odd0, FP8_P_QUANT_SCALE, active);
                    Cast<ElementOutput, float, trait>(packed13, even1, active);
                    Muls(odd1, odd1, FP8_P_QUANT_SCALE, active);
                    Cast<ElementOutput, float, mergeOne>(packed02, odd0, active);
                    Muls(odd2, odd2, FP8_P_QUANT_SCALE, active);
                    Cast<ElementOutput, float, mergeOne>(packed13, odd1, active);
                    Muls(odd3, odd3, FP8_P_QUANT_SCALE, active);
                    Cast<ElementOutput, float, mergeTwo>(packed02, even2, active);
                    Cast<ElementOutput, float, mergeTwo>(packed13, even3, active);
                    Cast<ElementOutput, float, mergeThree>(packed02, odd2, active);
                    Cast<ElementOutput, float, mergeThree>(packed13, odd3, active);
                    DeInterleave(low, high, reinterpret_cast<RegTensor<uint16_t>&>(packed02),
                                 reinterpret_cast<RegTensor<uint16_t>&>(packed13));
                    DeInterleave(even, odd, reinterpret_cast<RegTensor<ElementOutput>&>(low),
                                 reinterpret_cast<RegTensor<ElementOutput>&>(high));
                    const uint32_t stride = quarter + GbsaRegularA6::UNION_P_PAD_BLOCKS;
                    StoreAlign<ElementOutput, DataCopyMode::DATA_BLOCK_COPY>(p + i * N_Z_ROWS, even, stride, padded);
                    StoreAlign<ElementOutput, DataCopyMode::DATA_BLOCK_COPY>(p + (i + 1U) * N_Z_ROWS, odd, stride,
                                                                             padded);
                } else {
                    RegTensor<ElementOutput> p0, p1, p2, p3;
                    Cast<ElementOutput, float, trait>(p0, even0, active);
                    Muls(odd0, odd0, FP8_P_QUANT_SCALE, active);
                    Cast<ElementOutput, float, trait>(p1, even1, active);
                    Muls(odd1, odd1, FP8_P_QUANT_SCALE, active);
                    Cast<ElementOutput, float, trait>(p2, even2, active);
                    Muls(odd2, odd2, FP8_P_QUANT_SCALE, active);
                    Cast<ElementOutput, float, trait>(p3, even3, active);
                    Muls(odd3, odd3, FP8_P_QUANT_SCALE, active);
                    StoreFp8Stripes(p + i * N_Z_ROWS, p0, p1, p2, p3, stripeIndex, quarter, padded);
                    Cast<ElementOutput, float, trait>(p0, odd0, active);
                    Cast<ElementOutput, float, trait>(p1, odd1, active);
                    Cast<ElementOutput, float, trait>(p2, odd2, active);
                    Cast<ElementOutput, float, trait>(p3, odd3, active);
                    StoreFp8Stripes(p + (i + 1U) * N_Z_ROWS, p0, p1, p2, p3, stripeIndex, quarter, padded);
                }
            }
        } else {
            RegTensor<ElementOutput> p0, p1, p2, p3;
            for (uint32_t i = 0; i < quarter; ++i) {
                const uint32_t c1 = i + quarter;
                const uint32_t c2 = c1 + quarter;
                const uint32_t c3 = c2 + quarter;
                if constexpr (Bf16Columns != 0U) {
                    // Four independent KV quarters, preserving the original per-quarter sum order.
                    RegTensor<float> prob0, prob1, prob2, prob3;
                    MaskReg masked0, masked1, masked2, masked3;
                    constexpr uint32_t step = Bf16Columns / 4U * Bf16Pitch;
                    auto* base = scores + i * Bf16Pitch;
                    LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(prob0, base, 1U, loadLanes);
                    LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(prob1, base + 1U * step, 1U, loadLanes);
                    LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(prob2, base + 2U * step, 1U, loadLanes);
                    LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(prob3, base + 3U * step, 1U, loadLanes);
                    Compare<float, AscendC::CMPMODE::EQ>(masked0, prob0, excluded, active);
                    Compare<float, AscendC::CMPMODE::EQ>(masked1, prob1, excluded, active);
                    Compare<float, AscendC::CMPMODE::EQ>(masked2, prob2, excluded, active);
                    Compare<float, AscendC::CMPMODE::EQ>(masked3, prob3, excluded, active);
                    if constexpr (StableCenter) {
                        Sub(prob0, prob0, rawMax, active);
                        Sub(prob1, prob1, rawMax, active);
                        Sub(prob2, prob2, rawMax, active);
                        Sub(prob3, prob3, rawMax, active);
                        Muls(prob0, prob0, scale, active);
                        Muls(prob1, prob1, scale, active);
                        Muls(prob2, prob2, scale, active);
                        Muls(prob3, prob3, scale, active);
                        if constexpr (!FirstKvTile) {
                            Add(prob0, prob0, offset, active);
                            Add(prob1, prob1, offset, active);
                            Add(prob2, prob2, offset, active);
                            Add(prob3, prob3, offset, active);
                        }
                        Exp(prob0, prob0, active);
                        Exp(prob1, prob1, active);
                        Exp(prob2, prob2, active);
                        Exp(prob3, prob3, active);
                    } else {
                        FusedExpSub(prob0, prob0, center, active);
                        FusedExpSub(prob1, prob1, center, active);
                        FusedExpSub(prob2, prob2, center, active);
                        FusedExpSub(prob3, prob3, center, active);
                    }
                    Select(prob0, zero, prob0, masked0);
                    Select(prob1, zero, prob1, masked1);
                    Select(prob2, zero, prob2, masked2);
                    Select(prob3, zero, prob3, masked3);
                    Add(sum0, sum0, prob0, active);
                    Add(sum1, sum1, prob1, active);
                    Add(sum2, sum2, prob2, active);
                    Add(sum3, sum3, prob3, active);
                    static constexpr CastTrait trait = {RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING,
                                                        AscendC::RoundMode::CAST_ROUND};
                    Cast<ElementOutput, float, trait>(p0, prob0, active);
                    Cast<ElementOutput, float, trait>(p1, prob1, active);
                    Cast<ElementOutput, float, trait>(p2, prob2, active);
                    Cast<ElementOutput, float, trait>(p3, prob3, active);
                } else {
                    AccumulateProbability<FirstKvTile, StableCenter>(scores + i * scorePitch, p0, sum0, rawMax, center,
                                                                     offset, excluded, zero, scale, loadLanes, active);
                    AccumulateProbability<FirstKvTile, StableCenter>(scores + c1 * scorePitch, p1, sum1, rawMax, center,
                                                                     offset, excluded, zero, scale, loadLanes, active);
                    AccumulateProbability<FirstKvTile, StableCenter>(scores + c2 * scorePitch, p2, sum2, rawMax, center,
                                                                     offset, excluded, zero, scale, loadLanes, active);
                    AccumulateProbability<FirstKvTile, StableCenter>(scores + c3 * scorePitch, p3, sum3, rawMax, center,
                                                                     offset, excluded, zero, scale, loadLanes, active);
                }
                if constexpr (IS_FP8) {
                    StoreFp8Stripes(p + i * N_Z_ROWS, p0, p1, p2, p3, stripeIndex, quarter, padded);
                } else if constexpr (PADDED_P) {
                    // Each pair produces four 32-byte blocks per half. ZEROING casts fill inactive rows.
                    const uint32_t stride = 2U * quarter + GbsaRegularA6::UNION_P_PAD_BLOCKS;
                    RegTensor<ElementOutput> compact, unused;
                    DeInterleave(compact, unused, p0, p2);
                    StoreAlign<ElementOutput, DataCopyMode::DATA_BLOCK_COPY>(p + i * N_Z_ROWS, compact, stride, padded);
                    DeInterleave(compact, unused, p1, p3);
                    StoreAlign<ElementOutput, DataCopyMode::DATA_BLOCK_COPY>(p + c1 * N_Z_ROWS, compact, stride,
                                                                             padded);
                } else {
                    // Opposite quarters are half a KV tile apart. Two strides reach the next Q plane.
                    RegTensor<ElementOutput> compact, unused;
                    DeInterleave(compact, unused, p0, p2);
                    StoreStripes(p + i * N_Z_ROWS, compact, stripeIndex, 2U * quarter, padded);
                    DeInterleave(compact, unused, p1, p3);
                    StoreStripes(p + c1 * N_Z_ROWS, compact, stripeIndex, 2U * quarter, padded);
                }
            }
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
