/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file flash_attn_dropout.h
 * \brief FlashAttn tile dropout mask generation using the regbase Philox primitives.
 */
#ifndef FLASH_ATTN_DROPOUT_H_
#define FLASH_ATTN_DROPOUT_H_

#include <limits>

#include "kernel_operator.h"
#include "flash_attn_common_def.h"
#include "../../../common/op_kernel/arch35/dropmask.h"
#include "../../../common/op_kernel/const_def.h"

namespace FlashAttnKernel {

// tileS2Size 按 Philox 每个 counter 生成的元素数对齐。
template <FA_LAYOUT qLayout, uint32_t tileRows, uint32_t tileS2Size>
class FlashAttnDropout {
    static constexpr uint32_t PHILOX_BYTES_PER_COUNTER = regbaseutil::philoxRandomNumAlignSize;
    static constexpr uint32_t RANDOM_UINT32_PER_INDEX = PHILOX_BYTES_PER_COUNTER / sizeof(uint32_t);
    static constexpr uint32_t MASK_BYTES_PER_INDEX = PHILOX_BYTES_PER_COUNTER / std::numeric_limits<uint8_t>::digits;
    // 公共接口至少写入128字节掩码，逐行复制时预留一个完整向量。
    static constexpr uint32_t ROW_SCRATCH_BYTES = 256U;
    static constexpr uint32_t COLUMNS = tileS2Size / PHILOX_BYTES_PER_COUNTER;
    static constexpr uint32_t INDEX_BYTES = tileRows * COLUMNS * sizeof(uint32_t);

public:
    static constexpr uint32_t INDEX_BUF_BYTES = INDEX_BYTES + ROW_SCRATCH_BYTES;
    static constexpr uint32_t MASK_BUF_BYTES = tileRows * tileS2Size / std::numeric_limits<uint8_t>::digits;

    // 传入非空 tile 和按上述大小分配的 UB 缓冲。索引缓冲切换或被覆盖时，调用方需强制刷新。
    template <typename QSeqLensTool, typename KvSeqLensTool>
    __aicore__ inline void GenerateMask(const RunInfo& runInfo, const ConstInfo_t& constInfo,
                                        QSeqLensTool& qSeqLensTool, KvSeqLensTool& kvSeqLensTool,
                                        const AscendC::LocalTensor<uint8_t>& indexBuf,
                                        const AscendC::LocalTensor<uint8_t>& maskBuf, bool forceRefresh)
    {
        uint32_t rowStride = AttentionCommon::CeilDiv<uint64_t>(runInfo.actS2Size, PHILOX_BYTES_PER_COUNTER);
        uint64_t batchIndex = GetBatchIndex(runInfo, constInfo, qSeqLensTool, kvSeqLensTool, rowStride);
        AscendC::PhiloxKey key = {static_cast<uint32_t>(constInfo.seed), static_cast<uint32_t>(constInfo.seed >> 32)};
        // 每个KV头内直接使用读取顺序的合轴行号（BSND/TND为S1G，BNSD为GS1）。
        uint64_t rowStart = static_cast<uint64_t>(runInfo.n2Idx) * constInfo.gSize * runInfo.actS1Size +
                            runInfo.gS1Idx + runInfo.vecMbaseIdx;
        uint64_t tileIndex = batchIndex + rowStart * rowStride + runInfo.s2Idx / PHILOX_BYTES_PER_COUNTER;
        AscendC::LocalTensor<int32_t> indices = indexBuf.template ReinterpretCast<int32_t>();
        UpdateIndexCache(indices, runInfo.actVecMSize, rowStride, forceRefresh);
        if (unlikely(indexCache_.splitRows)) {
            GenMaskByRows(maskBuf, indexBuf[INDEX_BYTES], indices, runInfo.actVecMSize, rowStride, tileIndex, key,
                          constInfo);
            return;
        }
        AscendC::PhiloxCounter counter;
        SetCounter(counter, constInfo.dropCounter, tileIndex);
        regbaseutil::GenMaskByIndexVec(maskBuf, indices, key, counter,
                                       static_cast<uint16_t>(runInfo.actVecMSize * COLUMNS * RANDOM_UINT32_PER_INDEX),
                                       constInfo.keepProbUint8);
    }

private:
    struct IndexCache {
        uint32_t rows = 0;
        uint32_t rowStride = 0;
        bool splitRows = false;
    };

    uint32_t batch_ = 0;
    uint64_t batchOffset_ = 0; // 前序 batch 每个 Q head 的 counter 数量之和
    IndexCache indexCache_;

    template <typename QSeqLensTool, typename KvSeqLensTool>
    __aicore__ inline uint64_t GetBatchIndex(const RunInfo& runInfo, const ConstInfo_t& constInfo,
                                             QSeqLensTool& qSeqLensTool, KvSeqLensTool& kvSeqLensTool,
                                             uint32_t rowStride)
    {
        uint64_t heads = static_cast<uint64_t>(constInfo.n2Size) * constInfo.gSize;
        if constexpr (qLayout != FA_LAYOUT::TND) {
            if (constInfo.seqUsedQSize == 0 && constInfo.seqUsedKvSize == 0) {
                return static_cast<uint64_t>(runInfo.bIdx) * heads * runInfo.actS1Size * rowStride;
            }
        }
        if (runInfo.bIdx < batch_) {
            batch_ = 0;
            batchOffset_ = 0;
        }
        while (batch_ < runInfo.bIdx) {
            uint64_t qLen = qSeqLensTool.GetActualSeqLength(batch_);
            uint64_t kvLen = kvSeqLensTool.GetActualSeqLength(batch_);
            batchOffset_ += qLen * AttentionCommon::CeilDiv<uint64_t>(kvLen, PHILOX_BYTES_PER_COUNTER);
            ++batch_;
        }
        return batchOffset_ * heads;
    }

    __aicore__ inline void UpdateIndexCache(AscendC::LocalTensor<int32_t>& indices, uint32_t rows, uint32_t rowStride,
                                            bool forceRefresh)
    {
        if (!forceRefresh && indexCache_.rows == rows && indexCache_.rowStride == rowStride) {
            return;
        }
        // Philox counter 承载块起点，uint32 索引承载块内相对距离。
        indexCache_.splitRows = (rowStride != 0) && ((rows - 1) > ((0xffffffffULL - (COLUMNS - 1)) / rowStride));
        if (indexCache_.splitRows) {
            // 逐行设置counter起点，索引仅表示列偏移。
            regbaseutil::GenIndexVec(indices, 1, COLUMNS, 0);
        } else {
            regbaseutil::GenIndexVec(indices, rows, COLUMNS, rowStride);
        }
        indexCache_.rows = rows;
        indexCache_.rowStride = rowStride;
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline static void SetCounter(AscendC::PhiloxCounter& counter, uint64_t base, uint64_t relativeIndex)
    {
        uint64_t sum = base + relativeIndex;
        counter[0] = static_cast<uint32_t>(sum);
        counter[1] = static_cast<uint32_t>(sum >> 32);
        counter[2] = static_cast<uint32_t>(sum < base);
        counter[3] = 0;
    }

    __simd_vf__ inline static void CopyMaskRow(__ubuf__ uint8_t* dst, __ubuf__ uint8_t* src, const uint32_t bytes)
    {
        AscendC::Reg::RegTensor<uint8_t> value;
        AscendC::Reg::UnalignRegForStore ureg;
        AscendC::Reg::LoadAlign(value, src);
        AscendC::Reg::StoreUnAlign<uint8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(dst, value, ureg, bytes);
        AscendC::Reg::StoreUnAlignPost<uint8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(dst, ureg, 0);
    }

    __aicore__ inline static void GenMaskByRows(const AscendC::LocalTensor<uint8_t>& maskBuf,
                                                const AscendC::LocalTensor<uint8_t>& scratch,
                                                const AscendC::LocalTensor<int32_t>& indices, uint32_t rows,
                                                uint32_t rowStride, uint64_t tileIndex, const AscendC::PhiloxKey& key,
                                                const DropConstInfo& dropInfo)
    {
        constexpr uint32_t rowBytes = COLUMNS * MASK_BYTES_PER_INDEX;
        for (uint32_t row = 0; row < rows; ++row) {
            AscendC::PhiloxCounter counter;
            SetCounter(counter, dropInfo.dropCounter, tileIndex + static_cast<uint64_t>(row) * rowStride);
            regbaseutil::GenMaskByIndexVec(scratch, indices, key, counter,
                                           static_cast<uint16_t>(COLUMNS * RANDOM_UINT32_PER_INDEX),
                                           dropInfo.keepProbUint8);
            AscendC::PipeBarrier<PIPE_V>();
            CopyMaskRow((__ubuf__ uint8_t*)maskBuf[row * rowBytes].GetPhyAddr(),
                        (__ubuf__ uint8_t*)scratch.GetPhyAddr(), rowBytes);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }
};

} // namespace FlashAttnKernel

#endif // FLASH_ATTN_DROPOUT_H_
