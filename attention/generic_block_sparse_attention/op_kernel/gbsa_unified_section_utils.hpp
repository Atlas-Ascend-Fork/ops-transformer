/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSA_UNIFIED_SECTION_UTILS_HPP
#define GBSA_UNIFIED_SECTION_UTILS_HPP

#include "gbsa_unified_section_protocol.hpp"
#include "arch35/gbsa_layout_utils.hpp"

// Arch35-specific head cursor and chunk/row slicing helpers layered over gbsa_unified_section_protocol.hpp.
namespace GbsaUnified {

// Iterate one core's rows without ending the pipeline at an empty section.
// Only the producer advances this cursor. Consumers use the saved tile state.
struct SpanRowCursor {
    const __gm__ int32_t* section;
    CoreRange range{};
    uint32_t nextRow = 0U;
#ifdef __DAV_VEC__
    uint32_t combines = 0U;
    const __gm__ GbsaMetadata::CombineSchedule* records = nullptr;
#endif

    __aicore__ inline bool Next(const UnifiedSpan& span, bool isL1, uint32_t core, uint32_t& row)
    {
        while (nextRow >= range.rowEnd) {
            if (section >= span.end) {
                return false;
            }
            if (isL1) {
                const L1Section sec{section};
                section = sec.Next();
                range = sec.ReadCoreRange(core);
            } else {
                const L2Section sec{section};
                section = sec.Next();
                range = sec.ReadCoreRange(core);
#ifdef __DAV_VEC__
                combines = sec.Combines();
                records = combines != 0U ? sec.Records() : nullptr;
#endif
            }
            nextRow = range.firstRow;
        }
        row = nextRow++;
        return true;
    }

#ifdef __DAV_VEC__
    __aicore__ inline bool FindPartial(uint32_t task, uint32_t core, uint32_t& index) const
    {
        uint32_t count = 0U;
        return combines != 0U &&
               GbsaFd::FindPartialTask(records, static_cast<int32_t>(combines), task, core, index, count);
    }
#endif
};

// Unified sections visit [batch, KV head, Q token] in order within each Run.
struct HeadCursor {
    GbsaKernelArch35::BatchSeqInfo qSeq{};
    GbsaKernelArch35::BatchSeqInfo kvSeq{};
    uint64_t firstPage = 0U;
    uint64_t kvPairBase = 0U;
    uint64_t nextKvPairBase = 0U;
    uint32_t nextBatch = 0U;
    uint32_t rowStart = 0U;
    uint32_t rowEnd = 0U;
    uint32_t head = 0U;
    uint32_t headStart = 0U;
    uint32_t headEnd = 0U;
    // Union (maskType=3): cumulative actual group prefix and per-batch group count.
    uint32_t groupBase = 0U;
    uint32_t nextGroupBase = 0U;
    uint32_t unitCount = 0U;
};

template <GbsaKernelArch35::Format QFormat, GbsaKernelArch35::Format KvFormat, bool IsPaged,
          bool TrackTndKvPairs = false, bool IsUnion = false, class CuTensor, class UsedTensor, class BlockTableTensor>
__aicore__ inline bool AdvanceHeadCursor(uint32_t taskId, uint32_t batchCount, uint32_t kvHeads, uint32_t qSeqCapacity,
                                         uint32_t kvSeqCapacity, uint32_t maxBlocksPerBatch, bool hasSequsedQ,
                                         bool hasSequsedKv, CuTensor& cuQ, CuTensor& cuKv, UsedTensor& gSequsedQ,
                                         UsedTensor& gSequsedKv, BlockTableTensor& blockTable, HeadCursor& cursor,
                                         uint32_t blockShapeX = 1U)
{
    if (taskId >= cursor.headEnd) {
        if (taskId >= cursor.rowEnd) {
            do {
                if (cursor.nextBatch >= batchCount) {
                    return false;
                }
                const uint32_t b = cursor.nextBatch;
                cursor.rowStart = cursor.rowEnd;
                GbsaKernelArch35::ReadBatchSeqInfo<QFormat>(cuQ, gSequsedQ, hasSequsedQ, b, cursor.qSeq, qSeqCapacity);
                if (cursor.qSeq.actualLen > cursor.qSeq.storageLen) {
                    return false;
                }
                if constexpr (TrackTndKvPairs && !IsPaged && KvFormat == GbsaKernelArch35::Format::TND) {
                    const uint64_t kvLen = static_cast<uint64_t>(cuKv.GetValue(b + 1U) - cuKv.GetValue(b));
                    cursor.kvPairBase = cursor.nextKvPairBase;
                    cursor.nextKvPairBase += (kvLen + 63U) / 64U;
                }
                const uint32_t units =
                    IsUnion ? (cursor.qSeq.actualLen + blockShapeX - 1U) / blockShapeX : cursor.qSeq.actualLen;
                if constexpr (IsUnion) {
                    cursor.groupBase = cursor.nextGroupBase;
                    cursor.nextGroupBase += units;
                    cursor.unitCount = units;
                }
                cursor.rowEnd += units * kvHeads;
                ++cursor.nextBatch;
            } while (taskId >= cursor.rowEnd);
            const uint32_t batch = cursor.nextBatch - 1U;
            if constexpr (IsPaged) {
                cursor.kvSeq.actualLen = static_cast<uint32_t>(gSequsedKv.GetValue(batch));
                if (cursor.kvSeq.actualLen != 0U) {
                    cursor.firstPage = blockTable.GetValue(static_cast<uint64_t>(batch) * maxBlocksPerBatch);
                }
            } else {
                GbsaKernelArch35::ReadBatchSeqInfo<KvFormat>(cuKv, gSequsedKv, hasSequsedKv, batch, cursor.kvSeq,
                                                             kvSeqCapacity);
            }
        }
        const uint32_t unitsPerHead = IsUnion ? cursor.unitCount : cursor.qSeq.actualLen;
        cursor.head = (taskId - cursor.rowStart) / unitsPerHead;
        cursor.headStart = cursor.rowStart + cursor.head * unitsPerHead;
        cursor.headEnd = cursor.headStart + unitsPerHead;
    }
    return true;
}

template <bool HasResidualBlock, bool ClipVisible = true, class Indices>
__aicore__ inline void SliceL1ChunkRange(Indices& indices, __gm__ const int32_t* ids, uint32_t explicitBlocks,
                                         uint32_t residualBlock, uint32_t visible, uint32_t blockShapeY,
                                         const UnifiedSpan& span, uint64_t& sparseOffset, uint32_t& outExplicitBlocks,
                                         uint32_t& outKvTokens, uint32_t* outExplicitBegin = nullptr)
{
    const uint64_t chunkStartToken = static_cast<uint64_t>(span.l1GBegin) * blockShapeY;
    if (visible <= chunkStartToken) {
        outExplicitBlocks = 0U;
        outKvTokens = 0U;
        if (outExplicitBegin != nullptr) {
            *outExplicitBegin = 0U;
        }
        return;
    }
    const uint32_t rawBegin = span.l1GBegin == 0U ? 0U : LowerBoundU32(ids, explicitBlocks, span.l1GBegin);
    const uint32_t rawEnd = (span.l1SplitIdx + 1U == span.l1SplitNum) ?
                                explicitBlocks :
                                LowerBoundU32(ids + rawBegin, explicitBlocks - rawBegin, span.l1GEnd) + rawBegin;
    sparseOffset += rawBegin;
    outExplicitBlocks = rawEnd - rawBegin;
    if (outExplicitBegin != nullptr) {
        *outExplicitBegin = rawBegin;
    }
    if constexpr (HasResidualBlock) {
        const uint32_t residualSize = visible % blockShapeY;
        const bool residualInChunk =
            residualSize != 0U && residualBlock >= span.l1GBegin && residualBlock < span.l1GEnd;
        outKvTokens = outExplicitBlocks * blockShapeY + (residualInChunk ? residualSize : 0U);
    } else if constexpr (!ClipVisible) {
        outKvTokens = outExplicitBlocks * blockShapeY;
    } else {
        GbsaKernelArch35::CalcSparseKvSize<false>(indices, explicitBlocks, rawBegin, rawEnd, blockShapeY, visible,
                                                  outKvTokens);
    }
}

template <bool HasResidualBlock, bool ClipVisible = true, class Indices>
__aicore__ inline void SliceL2RowRange(Indices& indices, uint32_t explicitBlocks, uint32_t visible,
                                       uint32_t blockShapeY, bool hasBlockStart, bool hasBlockEnd, uint32_t firstBlock,
                                       uint32_t lastBlock, uint64_t& sparseOffset, uint32_t& outExplicitBlocks,
                                       uint32_t& outKvTokens, uint32_t* outExplicitBegin = nullptr)
{
    const uint32_t blocks = explicitBlocks + static_cast<uint32_t>(HasResidualBlock && visible % blockShapeY != 0U);
    uint32_t begin = 0U;
    uint32_t end = blocks;
    uint32_t explicitBegin = 0U;
    if (hasBlockStart || hasBlockEnd) {
        begin = hasBlockStart ? min(firstBlock, blocks) : 0U;
        end = hasBlockEnd ? min(lastBlock, blocks) : blocks;
        explicitBegin = min(begin, explicitBlocks);
        sparseOffset += explicitBegin;
        outExplicitBlocks = min(end, explicitBlocks) - explicitBegin;
    } else {
        outExplicitBlocks = explicitBlocks;
    }
    if (outExplicitBegin != nullptr) {
        *outExplicitBegin = explicitBegin;
    }
    if constexpr (!HasResidualBlock) {
        if constexpr (!ClipVisible) {
            outKvTokens = (end - begin) * blockShapeY;
        } else if ((visible % blockShapeY) == 0U) {
            // With a block-aligned visible end all selected blocks are complete.
            outKvTokens = (end - begin) * blockShapeY;
        } else {
            GbsaKernelArch35::CalcSparseKvSize<false>(indices, explicitBlocks, begin, end, blockShapeY, visible,
                                                      outKvTokens);
        }
    } else {
        GbsaKernelArch35::CalcSparseKvSize<true>(indices, explicitBlocks, begin, end, blockShapeY, visible,
                                                 outKvTokens);
    }
}

} // namespace GbsaUnified

#endif // GBSA_UNIFIED_SECTION_UTILS_HPP
