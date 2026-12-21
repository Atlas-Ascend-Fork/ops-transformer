/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KV_COMPRESS_EPILOG_FP4_E8M0_H
#define KV_COMPRESS_EPILOG_FP4_E8M0_H

#include "kv_compress_epilog_fp4_fp8_e8m0_common.h"
#include "kernel_tiling/kernel_tiling.h"

namespace KvCompressEpilogMx {
using namespace AscendC;
namespace Reg = AscendC::Reg;

template <typename TSlot, bool isPagedCache>
class MxFp4E8m0 {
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
        const int64_t inputGuardBytes = (GROUP32_VALUES_PER_LOOP - tilingData->d % GROUP32_VALUES_PER_LOOP) %
                                        GROUP32_VALUES_PER_LOOP * sizeof(uint16_t);
        scaleStride = (tilingData->scaleCol + FP32_REG_ELEM_NUM - 1) / FP32_REG_ELEM_NUM * FP32_REG_ELEM_NUM;
        const int64_t scratchRowBytes = scaleStride * (sizeof(float) + sizeof(bfloat16_t));
        pipePtr->InitBuffer(xQue, DOUBLE_BUFFER_NUM, tilingData->rowFactor * xRowBytes + inputGuardBytes);
        pipePtr->InitBuffer(cacheQue, DOUBLE_BUFFER_NUM, tilingData->rowFactor * cacheRowBytes);
        pipePtr->InitBuffer(quantScratch, tilingData->rowFactor * scratchRowBytes);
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
            auto scratchLocal = quantScratch.Get<float>();
            auto amaxLocalAddr = reinterpret_cast<__ubuf__ float*>(scratchLocal.GetPhyAddr());
            auto inverseScaleLocalAddr =
                reinterpret_cast<__ubuf__ bfloat16_t*>(amaxLocalAddr + curRowFactor * scaleStride);
            auto xLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(xLocal.GetPhyAddr());
            auto cacheLocalAddr = reinterpret_cast<__ubuf__ uint8_t*>(cacheLocal.GetPhyAddr());
            ComputeGroup32AmaxVf(xLocalAddr, amaxLocalAddr, curRowFactor, tilingData->d, scaleStride);
            PipeBarrier<PIPE_V>();
            ComputeGroup32InvScaleVf<fp4x2_e2m1_t>(amaxLocalAddr, inverseScaleLocalAddr,
                                                   cacheLocalAddr + tilingData->dataCol, curRowFactor, scaleStride,
                                                   cacheRowBytes, tilingData->scaleCol);
            PipeBarrier<PIPE_V>();

            // Keep tail selection outside the VF loops so the compiler can emit VLOOP.
            const int64_t tail = tilingData->d % GROUP32_VALUES_PER_LOOP;
            const int64_t fullCols = tilingData->d - tail;
            if (fullCols != 0) {
                QuantizeVf<GROUP32_VALUES_PER_LOOP>(xLocalAddr, inverseScaleLocalAddr, cacheLocalAddr, curRowFactor,
                                                    tilingData->d, scaleStride, cacheRowBytes, fullCols);
            }
            if (tail != 0) {
                auto xTail = xLocalAddr + fullCols;
                auto inverseTail = inverseScaleLocalAddr + fullCols / GROUP_SIZE_32;
                auto cacheTail = cacheLocalAddr + fullCols / 2;
                if (tail == 64) {
                    QuantizeVf<64>(xTail, inverseTail, cacheTail, curRowFactor, tilingData->d, scaleStride,
                                   cacheRowBytes, 64);
                } else if (tail == 128) {
                    QuantizeVf<128>(xTail, inverseTail, cacheTail, curRowFactor, tilingData->d, scaleStride,
                                    cacheRowBytes, 128);
                } else {
                    QuantizeVf<192>(xTail, inverseTail, cacheTail, curRowFactor, tilingData->d, scaleStride,
                                    cacheRowBytes, 192);
                }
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
    static __simd_vf__ inline void QuantizeVf(__ubuf__ uint16_t* xLocalAddr, __ubuf__ bfloat16_t* inverseScaleAddr,
                                              __ubuf__ uint8_t* cacheAddr, uint16_t rows, uint32_t curColNum,
                                              uint32_t scaleStride, uint32_t cacheRowBytes, uint32_t colCount)
    {
        using namespace AscendC::Reg;
        MaskReg all = CreateMask<bfloat16_t, MaskPattern::ALL>();
        uint32_t firstCount = validCols < BF16_REG_ELEM_NUM ? validCols : BF16_REG_ELEM_NUM;
        MaskReg firstMask = UpdateMask<bfloat16_t>(firstCount);
        uint32_t secondCount = validCols > BF16_REG_ELEM_NUM ? validCols - BF16_REG_ELEM_NUM : 0;
        MaskReg secondMask = UpdateMask<bfloat16_t>(secondCount);
        for (uint16_t row = 0; row < rows; ++row) {
            for (uint16_t col = 0; col < colCount; col += GROUP32_VALUES_PER_LOOP) {
                RegTensor<bfloat16_t> evenReg, oddReg, inverse, first, second;
                RegTensor<fp4x2_e2m1_t> firstFp4, secondFp4;
                LoadAlign<bfloat16_t, LoadDist::DIST_DINTLV_B16>(
                    evenReg, oddReg, reinterpret_cast<__ubuf__ bfloat16_t*>(xLocalAddr + row * curColNum + col));
                LoadAlign<bfloat16_t, LoadDist::DIST_E2B_B16>(
                    inverse, inverseScaleAddr + row * scaleStride + col / GROUP_SIZE_32);
                Mul(evenReg, evenReg, inverse, all);
                Mul(oddReg, oddReg, inverse, all);
                Interleave(first, second, evenReg, oddReg);
                Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4>(firstFp4, first, firstMask);
                auto dst = reinterpret_cast<__ubuf__ int8_t*>(cacheAddr + row * cacheRowBytes + col / 2);
                StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(dst, reinterpret_cast<RegTensor<int8_t>&>(firstFp4),
                                                              firstMask);
                if constexpr (validCols > BF16_REG_ELEM_NUM) {
                    Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4>(secondFp4, second, secondMask);
                    StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(
                        dst + BF16_REG_ELEM_NUM / 2, reinterpret_cast<RegTensor<int8_t>&>(secondFp4), secondMask);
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
