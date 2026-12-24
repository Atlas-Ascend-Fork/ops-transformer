/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSA_ARCH92_PREPARE_KV_OFFSETS_HPP
#define GBSA_ARCH92_PREPARE_KV_OFFSETS_HPP

#include "../../../arch/gbsa_resource.hpp"
#include "../../../../arch92/gbsa_decode_pipeline_arch92.hpp"
#include "../../../../arch92/gbsa_tensor_layout_arch92.hpp"

namespace NpuArch::Epilogue::Block {

template <bool PAGED_CACHE_FLAG_, bool RESIDUAL_BLOCK_FLAG_, uint32_t ELEMENT_BYTES_, bool PRESERVE_KV_ORDER = false>
class GbsaArch92PrepareKvOffsets {
public:
    static constexpr bool PAGED_CACHE_FLAG = PAGED_CACHE_FLAG_;
    static constexpr bool RESIDUAL_BLOCK_FLAG = RESIDUAL_BLOCK_FLAG_;

    template <class ArchTag>
    __aicore__ inline GbsaArch92PrepareKvOffsets(Arch::Resource<ArchTag>& resource, const GbsaRegularA6::UbLayout& ub,
                                                 uint32_t tileSize, uint32_t l1TileN, uint32_t blockY,
                                                 uint32_t pageSize, uint64_t tokenStride, uint64_t kPageStride,
                                                 uint64_t vPageStride)
        : tileSize_(tileSize),
          l1TileN_(l1TileN),
          blockY_(blockY),
          pageSize_(pageSize),
          tokenStride_(tokenStride),
          kPageStride_(kPageStride),
          vPageStride_(vPageStride)
    {
        groupWords_ = GbsaKernelArch92::CalcKvOffsetGroupWords<PAGED_CACHE_FLAG>(l1TileN_, blockY_);
        recordsBufMask_ = ub.descriptorBuffers - 1U;
        for (uint32_t i = 0; i < ub.descriptorBuffers; ++i) {
            recordsBuf_[i] =
                resource.ubBuf.template GetBufferByByte<uint64_t>(ub.descriptors + i * groupWords_ * sizeof(uint64_t));
        }
    }

    // The ring spans M tiles and tasks. PV returns a slot once it has issued the V loads.
    template <bool IsShort>
    __aicore__ __attribute__((always_inline)) void Publish(AscendC::GlobalTensor<uint64_t>& workspace,
                                                           uint32_t tileWords, const __gm__ int32_t* sparseIdx,
                                                           const __gm__ int32_t* blockTable, uint32_t tileIdx,
                                                           uint32_t validTokens, uint32_t explicitCount,
                                                           uint32_t residualId, uint32_t& usedSlots)
    {
        const uint32_t slot = tileIdx % GbsaRegularA6::KV_DESCRIPTOR_SLOTS;
        const uint32_t slotBit = 1U << slot;
        const uint32_t flagOffset = GbsaRegularA6::KV_DESCRIPTOR_FLAG_OFFSET[slot];
        if ((usedSlots & slotBit) != 0U) {
            AscendC::CrossCoreWaitFlag<4, PIPE_S>(GbsaRegularA6::KV_DESCRIPTOR_FREE_FLAG_BASE + flagOffset);
        }
        const uint32_t tokens = min(tileSize_, validTokens - tileIdx * tileSize_);
        PrepareGroups<IsShort>(workspace[static_cast<uint64_t>(slot) * tileWords], sparseIdx, blockTable, tileIdx,
                               tokens, explicitCount, residualId);
        // Flag 15 only covers the first group. Always publish the complete tile as well.
        AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(GbsaRegularA6::KV_DESCRIPTOR_READY_FLAG_BASE + flagOffset);
        usedSlots |= slotBit;
    }

private:
    template <bool IsShort>
    __aicore__ inline void PrepareGroups(AscendC::GlobalTensor<uint64_t> info,
                                         const __gm__ int32_t* __restrict__ sparseIdx,
                                         const __gm__ int32_t* __restrict__ blockTable, uint32_t tileIdx,
                                         uint32_t tileTokens, uint32_t explicitCount, uint32_t residualId)
    {
        // Meta packs (sourceStride << 32) | (length << 1) | (ndNum - 1).
        // Dense records: [offset, meta]. PA records: [K offset, V offset, K meta, V meta].
        constexpr uint32_t recordWords = PAGED_CACHE_FLAG ? 4U : 2U;
        const uint32_t groupNum = (tileTokens + l1TileN_ - 1U) / l1TileN_;
        for (uint32_t groupIdx = 0; groupIdx < groupNum; ++groupIdx) {
            // Alternate across actual groups, including groups in successive tiles/tasks.
            // Only wait when reusing this half; the other half may still be copying.
            const auto eventId = static_cast<event_t>(EVENT_ID5 + recordsBufIdx_);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(eventId);
            auto records_ = recordsBuf_[recordsBufIdx_];
            // Events 5/6 protect the descriptor scratch slots across MTE3 copies.
            auto records = reinterpret_cast<__ubuf__ uint64_t*>(records_.GetPhyAddr());
            auto groupInfo = info[groupIdx * groupWords_];
            const uint32_t groupBegin = groupIdx * l1TileN_;
            const uint32_t groupTokens = min(l1TileN_, tileTokens - groupBegin);
            const uint32_t compactBegin = tileIdx * tileSize_ + groupBegin;
            uint32_t inner = compactBegin % blockY_;
            uint32_t count = 0;
            uint32_t dealtLenAccum = 0;
            uint32_t previousLen = 0;
            uint32_t previousPage = 0;
            uint32_t previousPageEnd = 0;
            uint64_t previousOffset = 0;
            uint64_t previousVOffset = 0;
            for (uint32_t blockIdx = compactBegin / blockY_; dealtLenAccum < groupTokens; ++blockIdx) {
                const uint32_t rows = min(blockY_ - inner, groupTokens - dealtLenAccum);
                // These read-only inputs never alias the descriptor workspace.
                int32_t blockId;
                if constexpr (RESIDUAL_BLOCK_FLAG) {
                    blockId = blockIdx == explicitCount ? static_cast<int32_t>(residualId) : sparseIdx[blockIdx];
                } else {
                    blockId = sparseIdx[blockIdx];
                }
                const uint64_t sourceToken = static_cast<uint64_t>(blockId) * blockY_ + inner;
                // A page split produces ordinary entries; Cube never parses pages.
                for (uint32_t copied = 0; copied < rows;) {
                    uint32_t len = rows - copied;
                    uint64_t token = sourceToken + copied;
                    uint64_t kOffset = 0;
                    uint64_t vOffset = 0;
                    uint32_t pageInner = 0;
                    uint32_t page = 0;
                    if constexpr (PAGED_CACHE_FLAG) {
                        pageInner = token % pageSize_;
                        page = blockTable[token / pageSize_];
                        len = min(len, pageSize_ - pageInner);
                        kOffset = static_cast<uint64_t>(page) * kPageStride_;
                        vOffset = static_cast<uint64_t>(page) * vPageStride_;
                        token = pageInner;
                    }
                    kOffset += token * tokenStride_;
                    vOffset += token * tokenStride_;
                    const uint32_t word = 8U + count * recordWords;
                    if constexpr (PAGED_CACHE_FLAG) {
                        const bool reverse = kOffset < previousOffset;
                        const uint64_t kStride = reverse ? previousOffset - kOffset : kOffset - previousOffset;
                        const uint64_t vStride =
                            vOffset < previousVOffset ? previousVOffset - vOffset : vOffset - previousVOffset;
                        if (previousLen != 0U && page == previousPage && pageInner == previousPageEnd) {
                            // Within one physical page both K and V use tokenStride_.
                            // Extend an unpaired run without changing valid token order.
                            previousLen += len;
                            records[word - 2U] = static_cast<uint64_t>(previousLen) << 1U;
                            records[word - 1U] = static_cast<uint64_t>(previousLen) << 1U;
                        } else if (previousLen == blockY_ && len == blockY_ && (!PRESERVE_KV_ORDER || !reverse) &&
                                   reverse == (vOffset < previousVOffset) && kStride <= 0xFFFFFFFFULL &&
                                   vStride <= 0xFFFFFFFFULL && kStride % COPY_ALIGNMENT == 0U &&
                                   vStride % COPY_ALIGNMENT == 0U) {
                            // Reorder K and V together, only within this group. Short page/tail
                            // fragments stay single, so valid tokens never move into padded columns.
                            if (reverse) {
                                records[word - 4U] = kOffset;
                                records[word - 3U] = vOffset;
                            }
                            records[word - 2U] = (kStride << 32U) | (static_cast<uint64_t>(len) << 1U) | 1U;
                            records[word - 1U] = (vStride << 32U) | (static_cast<uint64_t>(len) << 1U) | 1U;
                            previousLen = 0;
                        } else {
                            records[word] = kOffset;
                            records[word + 1U] = vOffset;
                            records[word + 2U] = static_cast<uint64_t>(len) << 1U;
                            records[word + 3U] = static_cast<uint64_t>(len) << 1U;
                            ++count;
                            previousLen = len;
                            previousOffset = kOffset;
                            previousVOffset = vOffset;
                        }
                        previousPage = page;
                        previousPageEnd = pageInner + len;
                    } else {
                        const uint64_t stride = kOffset - previousOffset;
                        if (previousLen != 0U && kOffset == previousOffset + previousLen * tokenStride_) {
                            // Adjacent blocks share the token stride and need only one copy.
                            previousLen += len;
                            records[word - 1U] = static_cast<uint64_t>(previousLen) << 1U;
                        } else if (previousLen == blockY_ && len == blockY_ && stride <= 0xFFFFFFFFULL &&
                                   stride % COPY_ALIGNMENT == 0U) {
                            records[word - 1U] = (stride << 32U) | (static_cast<uint64_t>(len) << 1U) | 1U;
                            previousLen = 0;
                        } else {
                            records[word] = kOffset;
                            records[word + 1U] = static_cast<uint64_t>(len) << 1U;
                            ++count;
                            previousLen = len;
                            previousOffset = kOffset;
                        }
                    }
                    copied += len;
                }
                dealtLenAccum += rows;
                inner = 0;
            }
            records[0] = count;
            const uint32_t copyWords = (8U + count * recordWords + 3U) / 4U * 4U;
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(eventId);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(eventId);
            AscendC::DataCopy(groupInfo, records_, copyWords);
            if constexpr (IsShort) {
                if (groupIdx == 0U && GbsaRegularA6::Decode::PublishFirstGroup(tileIdx, groupNum)) {
                    AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(GbsaRegularA6::Decode::FIRST_GROUP_READY);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(eventId);
            recordsBufIdx_ ^= recordsBufMask_;
        }
    }

    static_assert(32U % ELEMENT_BYTES_ == 0U, "ELEMENT_BYTES_ must divide 32 for copy alignment");
    static constexpr uint32_t COPY_ALIGNMENT = 32U / ELEMENT_BYTES_;

    AscendC::LocalTensor<uint64_t> recordsBuf_[2];
    uint32_t recordsBufIdx_ = 0;
    uint32_t recordsBufMask_;
    uint32_t tileSize_;
    uint32_t l1TileN_;
    uint32_t blockY_;
    uint32_t pageSize_;
    uint32_t groupWords_;
    uint64_t tokenStride_;
    uint64_t kPageStride_;
    uint64_t vPageStride_;
};

} // namespace NpuArch::Epilogue::Block

#endif // GBSA_ARCH92_PREPARE_KV_OFFSETS_HPP
