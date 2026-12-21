/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KV_COMPRESS_EPILOG_FP8_E8M0_H
#define KV_COMPRESS_EPILOG_FP8_E8M0_H

#include <type_traits>
#include "kv_compress_epilog_fp4_fp8_e8m0_common.h"
#include "kernel_tiling/kernel_tiling.h"

namespace KvCompressEpilogMx {
using namespace AscendC;
namespace Reg = AscendC::Reg;

template <typename TCache, typename TSlot, bool isPagedCache>
class MxFp8E8m0 {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR slotMapping, GM_ADDR cache,
                                const KvCompressEpilogTilingData* tilingDataPtr, TPipe* pipePtr)
    {
        tilingData = tilingDataPtr;
        slotLimit = tilingData->cacheRows;
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(x));
        slotMappingGm.SetGlobalBuffer(reinterpret_cast<__gm__ TSlot*>(slotMapping));
        cacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(cache));
        cacheRowBytes = tilingData->dataCol + RoundUp<uint8_t>(tilingData->scaleCol);
        const int64_t xRowBytes = tilingData->d * sizeof(uint16_t);
        const bool group32 = tilingData->perGroupSize == GROUP_SIZE_32;
        const int64_t inputGuardBytes = group32 ? (GROUP32_VALUES_PER_LOOP - tilingData->d % GROUP32_VALUES_PER_LOOP) %
                                                      GROUP32_VALUES_PER_LOOP * sizeof(uint16_t) :
                                                  RoundUp<uint8_t>(GetVecLen());
        pipePtr->InitBuffer(xQue, DOUBLE_BUFFER_NUM, tilingData->rowFactor * xRowBytes + inputGuardBytes);
        pipePtr->InitBuffer(cacheQue, DOUBLE_BUFFER_NUM, tilingData->rowFactor * cacheRowBytes);
        if (group32) {
            scaleStride = (tilingData->scaleCol + FP32_REG_ELEM_NUM - 1) / FP32_REG_ELEM_NUM * FP32_REG_ELEM_NUM;
            const int64_t scratchRowBytes = scaleStride * (sizeof(float) + sizeof(bfloat16_t));
            pipePtr->InitBuffer(quantScratch, tilingData->rowFactor * scratchRowBytes);
        }
    }

    __aicore__ inline void Process()
    {
        const int64_t curBlockIdx = GetBlockIdx();
        const int64_t usedCoreNums = GetBlockNum();
        const int64_t rowOuterLoop =
            curBlockIdx == usedCoreNums - 1 ? tilingData->rowLoopOfTailBlock : tilingData->rowLoopOfFormerBlock;
        const int64_t tailRowFactor = curBlockIdx == usedCoreNums - 1 ? tilingData->tailRowFactorOfTailBlock :
                                                                        tilingData->tailRowFactorOfFormerBlock;
        const int64_t xGmBaseOffset = curBlockIdx * tilingData->rowOfFormerBlock * tilingData->d;
        const int64_t slotMappingGmBaseOffset = curBlockIdx * tilingData->rowOfFormerBlock;
        LocalTensor<uint8_t> prevCacheLocal;
        int64_t prevSlotMappingGmOffset = 0;
        int64_t prevRowFactor = 0;
        for (int64_t rowOuterIdx = 0; rowOuterIdx < rowOuterLoop; ++rowOuterIdx) {
            const int64_t curRowFactor = rowOuterIdx == rowOuterLoop - 1 ? tailRowFactor : tilingData->rowFactor;
            const int64_t slotMappingGmOffset = slotMappingGmBaseOffset + rowOuterIdx * tilingData->rowFactor;
            const int64_t xGmOffset = xGmBaseOffset + rowOuterIdx * tilingData->rowFactor * tilingData->d;
            auto curXLocal = xQue.AllocTensor<uint16_t>();
            CopyIn(xGm[xGmOffset], curXLocal, 1, curRowFactor * tilingData->d);
            xQue.EnQue(curXLocal);
            auto xLocal = xQue.DeQue<uint16_t>();
            auto cacheLocal = cacheQue.AllocTensor<uint8_t>();
            if (tilingData->perGroupSize == GROUP_SIZE_32) {
                auto scratchLocal = quantScratch.Get<float>();
                auto amaxLocalAddr = reinterpret_cast<__ubuf__ float*>(scratchLocal.GetPhyAddr());
                auto inverseScaleLocalAddr =
                    reinterpret_cast<__ubuf__ bfloat16_t*>(amaxLocalAddr + curRowFactor * scaleStride);
                auto xLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(xLocal.GetPhyAddr());
                auto cacheLocalAddr = reinterpret_cast<__ubuf__ uint8_t*>(cacheLocal.GetPhyAddr());
                ComputeGroup32AmaxVf(xLocalAddr, amaxLocalAddr, curRowFactor, tilingData->d, scaleStride);
                PipeBarrier<PIPE_V>();
                ComputeGroup32InvScaleVf<TCache>(amaxLocalAddr, inverseScaleLocalAddr,
                                                 cacheLocalAddr + tilingData->dataCol, curRowFactor, scaleStride,
                                                 cacheRowBytes, tilingData->scaleCol);
                PipeBarrier<PIPE_V>();

                // Keep tail selection outside the VF loops so the compiler can emit VLOOP.
                const int64_t tail = tilingData->d % GROUP32_VALUES_PER_LOOP;
                const int64_t fullCols = tilingData->d - tail;
                if (fullCols != 0) {
                    QuantizeGroup32Vf<GROUP32_VALUES_PER_LOOP>(xLocalAddr, inverseScaleLocalAddr, cacheLocalAddr,
                                                               curRowFactor, tilingData->d, scaleStride, cacheRowBytes,
                                                               fullCols);
                }
                if (tail != 0) {
                    auto xTail = xLocalAddr + fullCols;
                    auto inverseTail = inverseScaleLocalAddr + fullCols / GROUP_SIZE_32;
                    auto cacheTail = cacheLocalAddr + fullCols;
                    if (tail == 64) {
                        QuantizeGroup32Vf<64>(xTail, inverseTail, cacheTail, curRowFactor, tilingData->d, scaleStride,
                                              cacheRowBytes, 64);
                    } else if (tail == 128) {
                        QuantizeGroup32Vf<128>(xTail, inverseTail, cacheTail, curRowFactor, tilingData->d, scaleStride,
                                               cacheRowBytes, 128);
                    } else {
                        QuantizeGroup32Vf<192>(xTail, inverseTail, cacheTail, curRowFactor, tilingData->d, scaleStride,
                                               cacheRowBytes, 192);
                    }
                }
            } else {
                QuantizeGroup128Vf(reinterpret_cast<__ubuf__ uint16_t*>(xLocal.GetPhyAddr()),
                                   reinterpret_cast<__ubuf__ uint8_t*>(cacheLocal.GetPhyAddr()), curRowFactor,
                                   tilingData->d, cacheRowBytes, tilingData->dataCol, tilingData->scaleCol);
            }
            xQue.FreeTensor(xLocal);
            cacheQue.EnQue(cacheLocal);
            // Scatter the previous tile while the vector unit processes the current one.
            if (rowOuterIdx != 0) {
                Scatter(prevCacheLocal, prevSlotMappingGmOffset, prevRowFactor);
                cacheQue.FreeTensor(prevCacheLocal);
            }
            prevCacheLocal = cacheQue.DeQue<uint8_t>();
            prevSlotMappingGmOffset = slotMappingGmOffset;
            prevRowFactor = curRowFactor;
        }
        Scatter(prevCacheLocal, prevSlotMappingGmOffset, prevRowFactor);
        cacheQue.FreeTensor(prevCacheLocal);
    }

private:
    __aicore__ inline void Scatter(const LocalTensor<uint8_t>& cacheLocal, int64_t slotMappingGmOffset,
                                   int64_t curRowFactor)
    {
        for (int64_t rowInnerIdx = 0; rowInnerIdx < curRowFactor; ++rowInnerIdx) {
            const int64_t slot = slotMappingGm.GetValue(slotMappingGmOffset + rowInnerIdx);
            if (slot >= 0 && slot < slotLimit) {
                ScatterRow(cacheLocal[rowInnerIdx * cacheRowBytes], slot);
            }
        }
    }

    __aicore__ inline void ScatterRow(const LocalTensor<uint8_t>& cacheLocal, int64_t slot)
    {
        const int64_t dataColNum = tilingData->dataCol;
        const int64_t scaleColNum = tilingData->scaleCol;
        if constexpr (isPagedCache) {
            const int64_t cacheGmBaseOffset = (slot / SLOTS_PER_ROW) * tilingData->kvCacheRowStride;
            const int64_t slotInPage = slot % SLOTS_PER_ROW;
            const int64_t dataGmOffset = cacheGmBaseOffset + slotInPage * dataColNum;
            const int64_t scaleGmOffset = cacheGmBaseOffset + SLOTS_PER_ROW * dataColNum + slotInPage * scaleColNum;
            CopyOut(cacheLocal, cacheGm[dataGmOffset], 1, dataColNum);
            CopyOut(cacheLocal[dataColNum], cacheGm[scaleGmOffset], 1, scaleColNum);
        } else {
            const int64_t cacheGmOffset = slot * tilingData->kvCacheRowStride;
            CopyOut(cacheLocal, cacheGm[cacheGmOffset], 1, dataColNum + scaleColNum);
        }
    }

    template <uint16_t validCols>
    static __simd_vf__ inline void QuantizeGroup32Vf(__ubuf__ uint16_t* xLocalAddr,
                                                     __ubuf__ bfloat16_t* inverseScaleAddr, __ubuf__ uint8_t* cacheAddr,
                                                     uint16_t rows, uint32_t curColNum, uint32_t scaleStride,
                                                     uint32_t cacheRowBytes, uint32_t colCount)
    {
        using namespace AscendC::Reg;
        using Fp8 = std::conditional_t<IsSameType<TCache, fp8_e5m2_t>::value, fp8_e5m2_t, fp8_e4m3fn_t>;
        MaskReg bf16Mask = CreateMask<bfloat16_t, MaskPattern::ALL>();
        MaskReg fp32Mask = CreateMask<float, MaskPattern::ALL>();
        MaskReg byteMask = CreateMask<uint8_t, MaskPattern::ALL>();
        uint32_t count = validCols;
        MaskReg storeMask = UpdateMask<uint8_t>(count);
        for (uint16_t row = 0; row < rows; ++row) {
            for (uint16_t col = 0; col < colCount; col += GROUP32_VALUES_PER_LOOP) {
                RegTensor<bfloat16_t> even, odd, inverse;
                LoadAlign<bfloat16_t, LoadDist::DIST_DINTLV_B16>(
                    even, odd, reinterpret_cast<__ubuf__ bfloat16_t*>(xLocalAddr + row * curColNum + col));
                LoadAlign<bfloat16_t, LoadDist::DIST_E2B_B16>(
                    inverse, inverseScaleAddr + row * scaleStride + col / GROUP_SIZE_32);
                Mul(even, even, inverse, bf16Mask);
                Mul(odd, odd, inverse, bf16Mask);
                // The even/odd load and the two BF16 cast parts yield lanes 4i + {0,1,2,3}.
                // Place each lane directly into its byte of the final FP8 vector.
                RegTensor<float> x0, x1, x2, x3;
                Cast<float, bfloat16_t, castTraitBf16ToFp32Even>(x0, even, bf16Mask);
                Cast<float, bfloat16_t, castTraitBf16ToFp32Even>(x1, odd, bf16Mask);
                Cast<float, bfloat16_t, castTraitBf16ToFp32Odd>(x2, even, bf16Mask);
                Cast<float, bfloat16_t, castTraitBf16ToFp32Odd>(x3, odd, bf16Mask);
                RegTensor<Fp8> q0, q1, q2, q3;
                Cast<Fp8, float, castTraitFp32RintNoSat>(q0, x0, fp32Mask);
                Cast<Fp8, float, castTraitFp32ToFp8Part1>(q1, x1, fp32Mask);
                Cast<Fp8, float, castTraitFp32ToFp8Part2>(q2, x2, fp32Mask);
                Cast<Fp8, float, castTraitFp32ToFp8Part3>(q3, x3, fp32Mask);
                RegTensor<uint8_t> left, right;
                Or(left, reinterpret_cast<RegTensor<uint8_t>&>(q0), reinterpret_cast<RegTensor<uint8_t>&>(q1),
                   byteMask);
                Or(right, reinterpret_cast<RegTensor<uint8_t>&>(q2), reinterpret_cast<RegTensor<uint8_t>&>(q3),
                   byteMask);
                Or(left, left, right, byteMask);
                StoreAlign(cacheAddr + row * cacheRowBytes + col, left, storeMask);
            }
        }
    }

    // Follow VFProcessSwigluGroupQuantVf: reduce two FP32 halves, merge their
    // maxima, then reuse the input registers for normalization and conversion.
    static __simd_vf__ inline void QuantizeGroup128Vf(__ubuf__ uint16_t* xLocalAddr, __ubuf__ uint8_t* cacheLocalAddr,
                                                      uint16_t curRowNum, uint32_t curColNum, uint32_t cacheRowBytes,
                                                      uint32_t dataColNum, uint16_t scaleColNum)
    {
        using namespace AscendC::Reg;
        constexpr bool isE5m2 = IsSameType<TCache, fp8_e5m2_t>::value;
        using Fp8Type = std::conditional_t<isE5m2, fp8_e5m2_t, fp8_e4m3fn_t>;
        constexpr uint16_t groupSize = 128;
        MaskReg fp32Mask = CreateMask<float, MaskPattern::ALL>();
        MaskReg scaleMask = CreateMask<float, MaskPattern::VL1>();
        // carry the amax mantissa and subtract the format exponent in one uint32 add.
        RegTensor<uint32_t> scaleExponentMask, scaleExponentOffset, inverseExponentBase;
        Duplicate(scaleExponentMask, FP32_EXPONENT_MASK, scaleMask);
        Duplicate(scaleExponentOffset, isE5m2 ? E5M2_EXPONENT_OFFSET : E4M3_EXPONENT_OFFSET, scaleMask);
        Duplicate(inverseExponentBase, INVERSE_EXPONENT_BASE, scaleMask);
        for (uint16_t rowIdx = 0; rowIdx < curRowNum; ++rowIdx) {
            auto xRowLocalAddr = xLocalAddr + rowIdx * curColNum;
            auto dataLocalAddr = cacheLocalAddr + rowIdx * cacheRowBytes;
            auto scaleLocalAddr = dataLocalAddr + dataColNum;
            for (uint16_t groupIdx = 0; groupIdx < scaleColNum; ++groupIdx) {
                auto groupLocalAddr = xRowLocalAddr + groupIdx * groupSize;
                RegTensor<bfloat16_t> xFirstBf16Reg, xSecondBf16Reg;
                RegTensor<float> valueFirstReg, valueSecondReg, absFirstReg, absSecondReg;
                LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(
                    xFirstBf16Reg, reinterpret_cast<__ubuf__ bfloat16_t*>(groupLocalAddr));
                LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(
                    xSecondBf16Reg, reinterpret_cast<__ubuf__ bfloat16_t*>(groupLocalAddr + FP32_REG_ELEM_NUM));
                Cast<float, bfloat16_t, castTraitBf16ToFp32Even>(valueFirstReg, xFirstBf16Reg, fp32Mask);
                Cast<float, bfloat16_t, castTraitBf16ToFp32Even>(valueSecondReg, xSecondBf16Reg, fp32Mask);
                Abs(absFirstReg, valueFirstReg, fp32Mask);
                Abs(absSecondReg, valueSecondReg, fp32Mask);
                RegTensor<float> maxFirstReg, maxSecondReg, amax;
                Reduce<ReduceType::MAX>(maxFirstReg, absFirstReg, fp32Mask);
                Reduce<ReduceType::MAX>(maxSecondReg, absSecondReg, fp32Mask);
                Max(amax, maxFirstReg, maxSecondReg, scaleMask);
                Maxs(amax, amax, MXFP8_MIN_AMAX, scaleMask);
                RegTensor<uint32_t> scaleBits, scaleExponent, inverseScaleBits;
                Add(scaleBits, reinterpret_cast<RegTensor<uint32_t>&>(amax), scaleExponentOffset, scaleMask);
                And(scaleBits, scaleBits, scaleExponentMask, scaleMask);
                Sub(inverseScaleBits, inverseExponentBase, scaleBits, scaleMask);
                ShiftRights(scaleExponent, scaleBits, FP32_EXPONENT_SHIFT, scaleMask);
                StoreAlign<uint8_t, StoreDist::DIST_FIRST_ELEMENT_B8>(
                    scaleLocalAddr + groupIdx, reinterpret_cast<RegTensor<uint8_t>&>(scaleExponent), scaleMask);
                RegTensor<float> inverseScaleBroadcast;
                Duplicate(inverseScaleBroadcast, reinterpret_cast<RegTensor<float>&>(inverseScaleBits), fp32Mask);
                Mul(valueFirstReg, valueFirstReg, inverseScaleBroadcast, fp32Mask);
                Mul(valueSecondReg, valueSecondReg, inverseScaleBroadcast, fp32Mask);
                {
                    RegTensor<Fp8Type> quantizedReg;
                    Cast<Fp8Type, float, castTraitFp32RintNoSat>(quantizedReg, valueFirstReg, fp32Mask);
                    StoreAlign<Fp8Type, StoreDist::DIST_PACK4_B32>(
                        reinterpret_cast<__ubuf__ Fp8Type*>(dataLocalAddr + groupIdx * groupSize + 0), quantizedReg,
                        fp32Mask);
                }
                {
                    RegTensor<Fp8Type> quantizedReg;
                    Cast<Fp8Type, float, castTraitFp32RintNoSat>(quantizedReg, valueSecondReg, fp32Mask);
                    StoreAlign<Fp8Type, StoreDist::DIST_PACK4_B32>(
                        reinterpret_cast<__ubuf__ Fp8Type*>(dataLocalAddr + groupIdx * groupSize + FP32_REG_ELEM_NUM),
                        quantizedReg, fp32Mask);
                }
            }
        }
    }

    const KvCompressEpilogTilingData* tilingData;
    GlobalTensor<uint16_t> xGm;
    GlobalTensor<TSlot> slotMappingGm;
    GlobalTensor<uint8_t> cacheGm;
    TQue<QuePosition::VECIN, 1> xQue;
    TQue<QuePosition::VECOUT, 1> cacheQue;
    TBuf<QuePosition::VECCALC> quantScratch;
    int64_t slotLimit = 0;
    int64_t scaleStride = 0;
    int64_t cacheRowBytes = 0;
};
} // namespace KvCompressEpilogMx
#endif
