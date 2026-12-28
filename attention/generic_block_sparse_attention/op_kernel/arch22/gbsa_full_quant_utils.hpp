/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef GBSA_FULL_QUANT_UTILS_HPP
#define GBSA_FULL_QUANT_UTILS_HPP

#include <cstdint>

namespace GbsaKernelArch22::Int8 {

// Shared by host sizing, device addressing and the standalone contract tests.
struct FullQuantLayout {
    static constexpr uint32_t KIB = 1024;
    static constexpr uint32_t ROWS = 128;
    static constexpr uint32_t VECTOR_ROWS = 8;
    static constexpr uint32_t MAX_VECTOR_ROWS = ROWS / 2;
    static constexpr uint32_t PV_ROWS = 64;
    static constexpr uint32_t HEAD_DIM = 256;
    static constexpr uint32_t KV_TILE = 512;
    static constexpr uint32_t PAGE_TOKENS = 128;
    static constexpr uint32_t PAGES_PER_TILE = KV_TILE / PAGE_TOKENS;
    static constexpr uint32_t L1_KV_ROWS = 256;
    static constexpr uint32_t QK_COLUMNS = 256;
    static constexpr uint32_t QK_REDUCTION = 128;
    static constexpr uint32_t PV_REDUCTION = 256;
    static constexpr uint32_t STAGES = 3;
    static constexpr uint32_t PRE_LAUNCH = 2;
    static constexpr uint32_t DOUBLE_BUFFER = 2;

    static constexpr uint32_t Q_BYTES = ROWS * HEAD_DIM;
    static constexpr uint32_t KV_SLOT_BYTES = L1_KV_ROWS * HEAD_DIM;
    static constexpr uint32_t P_BYTES = ROWS * KV_TILE;
    static constexpr uint32_t S_BYTES = ROWS * KV_TILE * sizeof(int32_t);
    static constexpr uint32_t O_BYTES = ROWS * HEAD_DIM * sizeof(int32_t);
    static constexpr uint32_t L1_Q = 0;
    static constexpr uint32_t L1_K = L1_Q + Q_BYTES;
    static constexpr uint32_t L1_V = L1_K + DOUBLE_BUFFER * KV_SLOT_BYTES;
    static constexpr uint32_t L1_P = L1_V + DOUBLE_BUFFER * KV_SLOT_BYTES;
    static constexpr uint32_t L1_END = L1_P + STAGES * P_BYTES;
    static constexpr uint32_t L0A_Q = 0;
    static constexpr uint32_t L0A_P = Q_BYTES;
    static constexpr uint32_t L0A_END = L0A_P + PV_ROWS * KV_TILE;
    static constexpr uint32_t L0B_SLOT_BYTES = QK_REDUCTION * QK_COLUMNS;
    static constexpr uint32_t L0C_S_SLOT_BYTES = 32 * KIB;
    static constexpr uint32_t L0C_SHARED_SLOT_BYTES = 64 * KIB;
    static constexpr uint32_t L0C_O = DOUBLE_BUFFER * L0C_S_SLOT_BYTES;
    static constexpr uint32_t L0C_END = L0C_O + DOUBLE_BUFFER * L0C_S_SLOT_BYTES;
    static constexpr uint32_t WORKSPACE_BYTES = STAGES * (S_BYTES + P_BYTES + O_BYTES);
};

// Host tiling uses only FullQuantLayout. Sparse copy plans depend on Ascend C device types.
#if defined(__aicore__) || defined(__CCE_AICORE__)
struct Page {
    // One compact 128-column compute chunk, potentially spanning many sparse blocks.
    uint64_t sourceToken = 0;
    uint32_t firstIndex = 0;
    uint32_t endIndex = 0;
    uint32_t validTokens = 0;
    uint32_t planBegin = 0;
    uint32_t planEnd = 0;
    bool contiguous = true;
};

// Token spans preserve sparse-list order. Cube retains one plan per pipeline
// slot for QK/PV; each Vector builds the same mapping for its own Kscale copy.
struct CopySpan {
    uint64_t token;
    uint32_t length;
};

struct CopyPlan {
    CopySpan spans[FullQuantLayout::KV_TILE];
    __aicore__ inline void SetSpan(uint32_t index, uint64_t token, uint32_t length)
    {
        spans[index] = {token, length};
    }
    __aicore__ inline CopySpan GetSpan(uint32_t index) const
    {
        return spans[index];
    }
};

struct KvCopyRecord {
    uint64_t key;
    uint64_t value;
    uint16_t keyStride;
    uint16_t valueStride;
    uint16_t rows;
    uint16_t dstRow;
    uint16_t ndNum;
};

struct KvCopyPlan {
    KvCopyRecord records[FullQuantLayout::KV_TILE];
    uint32_t begin[FullQuantLayout::PAGES_PER_TILE];
    uint32_t end[FullQuantLayout::PAGES_PER_TILE];
};

// Like the FP16 plan, only retain the peer operand after issuing K.
struct VCopyRecord {
    uint64_t source;
    uint16_t stride;
    uint16_t rows;
    uint16_t dstRow;
    uint16_t ndNum;
};
static_assert(sizeof(VCopyRecord) == 16U);

template <uint32_t recordsPerChunk>
struct VCopyPlanStorage {
    static constexpr uint32_t RECORDS_PER_CHUNK = recordsPerChunk;
    VCopyRecord records[recordsPerChunk * FullQuantLayout::PAGES_PER_TILE];
    uint32_t begin[FullQuantLayout::PAGES_PER_TILE];
    uint32_t end[FullQuantLayout::PAGES_PER_TILE];
};
using VCopyPlan = VCopyPlanStorage<FullQuantLayout::PAGE_TOKENS>;
using CompactVCopyPlan = VCopyPlanStorage<FullQuantLayout::PAGE_TOKENS / 4U>;
static_assert(sizeof(CompactVCopyPlan) == 2080U);

struct Tile {
    uint32_t alignedColumns = 0U;
    Page pages[FullQuantLayout::PAGES_PER_TILE];
};
// INT8 PV reduces K in 32-element units. Capacity stays 512; execution is compact.
__aicore__ inline uint32_t TileColumns(const Tile& tile)
{
    if (tile.alignedColumns != 0U)
        return tile.alignedColumns;
    uint32_t valid = 0;
    for (uint32_t i = 0; i < FullQuantLayout::PAGES_PER_TILE; ++i) {
        valid += tile.pages[i].validTokens;
    }
    return (valid + 31U) / 32U * 32U;
}
__aicore__ inline uint32_t HalfColumns(const Tile& tile, uint32_t half)
{
    const uint32_t columns = TileColumns(tile);
    const uint32_t begin = half * FullQuantLayout::L1_KV_ROWS;
    return columns <= begin ?
               0U :
               (columns - begin < FullQuantLayout::L1_KV_ROWS ? columns - begin : FullQuantLayout::L1_KV_ROWS);
}

struct SparseRun {
    uint64_t token = 0;
    uint32_t length = 0;
};

struct KvCopyWindow {
    uint32_t channels;
    uint32_t headOffset;
};

// The source window stays inside one token. Backward expansion uses complete
// C0s so this head stays aligned in L1; forward expansion can use partial C0s.
__aicore__ inline KvCopyWindow MakeKvCopyWindow(uint32_t dim, uint32_t heads, uint32_t head)
{
    // Keep narrow ND2NZ rows at up to two C0s; never widen D >= 64.
    const uint32_t capacity = dim < 64U ? 64U - dim : 0U;
    const uint32_t wanted = dim < capacity ? dim : capacity;
    const uint32_t left = head * dim / 32U;
    const uint32_t backward = (wanted / 32U < left ? wanted / 32U : left) * 32U;
    const uint32_t right = (heads - head - 1U) * dim;
    const uint32_t forward = wanted - backward < right ? wanted - backward : right;
    const uint32_t required = dim + backward;
    const uint32_t aligned = (required + forward) / 32U * 32U;
    // Avoid allocating an extra L1 C0 for surplus channels alone.
    return {required > aligned ? required : aligned, backward};
}

// Union widths are powers of two in [4, 128]. AIC keeps the cached shift for K/V copies.
struct UnionGeometry {
    uint32_t blockY;
    uint32_t blockShift;

    __aicore__ inline uint32_t BlockShift() const
    {
#ifdef __DAV_C220_VEC__
        // Derive the shift from the live width instead of carrying a second value through the AIV loop.
        if (blockY <= 8U) {
            return blockY == 4U ? 2U : 3U;
        }
        return blockY <= 32U ? (blockY == 16U ? 4U : 5U) : (blockY == 64U ? 6U : 7U);
#else
        return blockShift;
#endif
    }

    __aicore__ inline uint32_t Blocks(uint32_t tokens) const
    {
        return tokens >> BlockShift();
    }

    __aicore__ inline uint32_t TileCount(uint32_t blocks) const
    {
        static_assert((FullQuantLayout::KV_TILE & (FullQuantLayout::KV_TILE - 1U)) == 0U);
        constexpr uint32_t TILE_SHIFT = __builtin_ctz(FullQuantLayout::KV_TILE);
        const uint32_t shift = TILE_SHIFT - BlockShift();
        return ((blocks - 1U) >> shift) + 1U; // Empty selections never enter the pipeline.
    }
};

// Sparse block IDs are logical blockY units, never physical page IDs. Keep the
// same compact token order for K, V and Kscale. Only merge adjacent source spans;
// unlike FP16 pair-copy, reordering K/V alone would detach their token scales.
template <bool isPaged, bool hasResidualBlock, class IndexTensor, bool unionRows = false>
class SparseSource {
    static_assert(!unionRows || !hasResidualBlock);

    __aicore__ inline uint32_t BlockY() const
    {
        return blockY_;
    }

    __aicore__ inline uint32_t FullBlocks(uint32_t tokens) const
    {
        if constexpr (unionRows) {
            return UnionGeometry{blockY_, blockShift_}.Blocks(tokens);
        }
        return tokens / blockY_;
    }

public:
    __aicore__ inline SparseSource(IndexTensor indices, IndexTensor table, uint32_t blockY, uint32_t visibleEnd,
                                   uint32_t maxPages, uint32_t explicitCount = 0,
                                   uint32_t headDim = FullQuantLayout::HEAD_DIM, uint64_t tokenStride = 0,
                                   uint64_t headStride = 0, bool includeResidual = true, uint32_t blockShift = 0U)
        : indices_(indices),
          table_(table),
          blockShift_(blockShift),
          blockY_(blockY),
          visibleEnd_(visibleEnd),
          maxPages_(maxPages),
          explicitCount_(explicitCount),
          headDim_(headDim),
          tokenStride_(tokenStride),
          headStride_(headStride == 0U ? headDim : headStride)
    {
        if constexpr (hasResidualBlock) {
            residualBlockId_ = visibleEnd_ / blockY_;
            residualSize_ = includeResidual ? visibleEnd_ % blockY_ : 0U;
        }
    }

    __aicore__ inline bool ReadBlock(int32_t id, SparseRun& run) const
    {
        const uint64_t token = static_cast<uint64_t>(id) * BlockY();
        if (id < 0 || token >= visibleEnd_ || (isPaged && token / FullQuantLayout::PAGE_TOKENS >= maxPages_)) {
            return false;
        }
        const uint32_t remaining = visibleEnd_ - token;
        run.length = remaining < BlockY() ? remaining : BlockY();
        if constexpr (isPaged) {
            const uint32_t logicalPage = token / FullQuantLayout::PAGE_TOKENS;
            if (logicalPage != cachedLogicalPage_) {
                cachedLogicalPage_ = logicalPage;
                cachedPhysicalPage_ = table_.GetValue(logicalPage);
            }
            run.token = static_cast<uint64_t>(cachedPhysicalPage_) * FullQuantLayout::PAGE_TOKENS +
                        token % FullQuantLayout::PAGE_TOKENS;
        } else {
            run.token = token;
        }
        return true;
    }

    __aicore__ inline IndexTensor GetIndexTensor() const
    {
        return indices_;
    }
    __aicore__ inline uint32_t ExplicitCount() const
    {
        return explicitCount_;
    }
    __aicore__ inline uint32_t ResidualId() const
    {
        return residualBlockId_;
    }
    __aicore__ inline int32_t PhysicalPage(uint32_t logical) const
    {
        if constexpr (isPaged) {
            return table_.GetValue(logical);
        }
        return static_cast<int32_t>(logical);
    }

    __aicore__ inline uint32_t CountValid(uint32_t count) const
    {
        if constexpr (hasResidualBlock) {
            // Mode 1 lists only full visible blocks; the partial tail is virtual.
            return count + static_cast<uint32_t>(residualSize_ != 0U);
        }
        // Sparse indices are strictly increasing by contract. Like FP16, the
        // last index proves that the entire prefix is visible in the common case.
        if (count != 0U) {
            const int32_t last = indices_.GetValue(count - 1U);
            const uint64_t token = static_cast<uint64_t>(last) * blockY_;
            if (last >= 0 && token < visibleEnd_ && (!isPaged || token / FullQuantLayout::PAGE_TOKENS < maxPages_)) {
                return count;
            }
        }
        uint32_t valid = 0;
        for (uint32_t i = 0; i < count; ++i) {
            const int32_t id = indices_.GetValue(i);
            const uint64_t token = static_cast<uint64_t>(id) * blockY_;
            valid += id >= 0 && token < visibleEnd_ && (!isPaged || token / FullQuantLayout::PAGE_TOKENS < maxPages_);
        }
        return valid;
    }

    __aicore__ inline Tile PageTile(uint32_t& nextBlockListIndex, uint32_t selectedBlockEndPos) const
    {
        Tile tile{};
        for (auto& part : tile.pages) {
            if (nextBlockListIndex >= selectedBlockEndPos) {
                break;
            }
            const uint32_t blockListIndex = nextBlockListIndex++;
            int32_t logicalBlockId;
            if constexpr (hasResidualBlock) {
                logicalBlockId = blockListIndex == explicitCount_ ? static_cast<int32_t>(residualBlockId_) :
                                                                    indices_.GetValue(blockListIndex);
            } else {
                logicalBlockId = indices_.GetValue(blockListIndex);
            }
            SparseRun block;
            if (ReadBlock(logicalBlockId, block)) {
                part.sourceToken = block.token;
                part.validTokens = block.length;
                tile.alignedColumns += block.length;
            }
        }
        tile.alignedColumns = (tile.alignedColumns + 31U) / 32U * 32U;
        return tile;
    }

    // Tile positions are relative to the selection. Only the KV and scale addresses use startToken.
    __aicore__ inline Tile DescribeContiguousUnionTile(uint32_t step, uint32_t startToken, uint32_t tokenCount) const
    {
        static_assert(unionRows);
        constexpr uint32_t PAGE = FullQuantLayout::PAGE_TOKENS;
        const uint32_t offset = step * FullQuantLayout::KV_TILE;
        const uint32_t remaining = tokenCount - offset;
        uint32_t valid = remaining < FullQuantLayout::KV_TILE ? remaining : FullQuantLayout::KV_TILE;
        Tile tile{};
        tile.alignedColumns = (valid + 31U) / 32U * 32U;
        uint64_t logicalToken = static_cast<uint64_t>(startToken) + offset;
        for (auto& part : tile.pages) {
            if (valid == 0U) {
                break;
            }
            part.contiguous = true;
            if constexpr (isPaged) {
                const uint32_t page = static_cast<uint32_t>(logicalToken / PAGE);
                part.sourceToken = static_cast<uint64_t>(PhysicalPage(page)) * PAGE;
            } else {
                part.sourceToken = logicalToken;
            }
            part.validTokens = valid < PAGE ? valid : PAGE;
            valid -= part.validTokens;
            logicalToken += PAGE;
        }
        return tile;
    }

    // Cube only needs chunk bounds before issuing K. Do not walk the same
    // sparse list here and again when generating DMA descriptors.
    __aicore__ inline Tile DescribeTile(uint32_t& cursor, uint32_t count) const
    {
        if (!unionRows && BlockY() == FullQuantLayout::PAGE_TOKENS) {
            return PageTile(cursor, count);
        }
        Tile tile{};
        const uint32_t room = FullBlocks(FullQuantLayout::PAGE_TOKENS);
        for (auto& part : tile.pages) {
            part.firstIndex = cursor;
            const uint32_t blocks = count - cursor < room ? count - cursor : room;
            cursor += blocks;
            part.endIndex = cursor;
            part.validTokens = blocks * BlockY();
            if constexpr (hasResidualBlock) {
                if (part.firstIndex <= explicitCount_ && cursor > explicitCount_) {
                    part.validTokens -= BlockY() - residualSize_;
                }
            } else if constexpr (unionRows) {
                // Sparse chunks still need address resolution in ForEachKvRecord.
                part.contiguous = false;
                // Sorted, clipped IDs can only touch a partial KV block at the end of the list.
                const uint32_t tail = visibleEnd_ & (BlockY() - 1U);
                if (tail != 0U && blocks != 0U && cursor == count &&
                    static_cast<uint32_t>(indices_.GetValue(cursor - 1U)) == FullBlocks(visibleEnd_)) {
                    part.validTokens -= BlockY() - tail;
                }
            } else if (blocks != 0U) {
                const uint64_t last = static_cast<uint64_t>(indices_.GetValue(cursor - 1U)) * BlockY();
                const uint32_t tail = visibleEnd_ - last;
                if (tail < BlockY()) {
                    part.validTokens -= BlockY() - tail;
                }
            }
        }
        return tile;
    }

    // One pass resolves each selected block once, merges contiguous spans,
    // pairs forward sources, and immediately emits K plus the saved V record.
    // Preserve token order so the independently built Kscale plan stays aligned.
    template <bool sharedOffset, class Emit>
    __aicore__ inline void ForEachKvRecord(const Page& part, uint64_t kPageStride, uint64_t vPageStride, uint32_t heads,
                                           uint32_t head, uint64_t kvStart, Emit emit) const
    {
        if (unionRows ? part.contiguous : BlockY() == FullQuantLayout::PAGE_TOKENS) {
            if (part.validTokens != 0U) {
                KvCopyRecord copyRecord{};
                copyRecord.key = KvOffset(part.sourceToken, kPageStride, heads, head, kvStart);
                copyRecord.value =
                    sharedOffset ? copyRecord.key : KvOffset(part.sourceToken, vPageStride, heads, head, kvStart);
                copyRecord.rows = static_cast<uint16_t>(part.validTokens);
                // One ND matrix starts at row zero of the current L1 slot.
                copyRecord.ndNum = 1U;
                emit(copyRecord);
            }
            return;
        }
        if constexpr (isPaged) {
            if (WriteContiguousRecord<sharedOffset>(part, kPageStride, vPageStride, heads, head, kvStart, emit)) {
                return;
            }
        }
        KvCopyRecord pending{};
        uint64_t pendingSpan = 0;
        const uint64_t tokenStride = TokenStride(heads);
        const uint64_t headOffset = static_cast<uint64_t>(head) * headStride_;
        uint32_t dstRow = 0;
        uint32_t explicitEnd = part.endIndex;
        if constexpr (hasResidualBlock) {
            explicitEnd = explicitEnd < explicitCount_ ? explicitEnd : explicitCount_;
        }
        // DescribeTile has already clipped the sorted visible prefix. Like
        // FP16's loader, resolve full-block addresses without rechecking every
        // token bound or reconstructing and then decoding a physical token.
        const uint32_t fullByTokens = part.firstIndex + FullBlocks(part.validTokens);
        const uint32_t fullEnd = explicitEnd < fullByTokens ? explicitEnd : fullByTokens;
        if constexpr (unionRows && isPaged) {
            constexpr uint32_t PAGE_SHIFT = __builtin_ctz(FullQuantLayout::PAGE_TOKENS);
            const uint32_t pageBlockShift = PAGE_SHIFT - UnionGeometry{blockY_, blockShift_}.BlockShift();
            const uint32_t pageBlockMask = (1U << pageBlockShift) - 1U;
            const uint64_t blockStride = tokenStride * blockY_;
            // Bases include this head and both operand strides. Keep them local to this chunk.
            uint32_t basePage = UINT32_MAX;
            uint64_t keyBase = 0;
            uint64_t valueBase = 0;
            for (uint32_t i = part.firstIndex; i < fullEnd; ++i) {
                const uint32_t block = static_cast<uint32_t>(indices_.GetValue(i));
                const uint32_t page = block >> pageBlockShift;
                if (page != basePage) {
                    basePage = page;
                    if (page != cachedLogicalPage_) {
                        cachedLogicalPage_ = page;
                        cachedPhysicalPage_ = table_.GetValue(page);
                    }
                    const uint64_t physical = static_cast<uint64_t>(cachedPhysicalPage_);
                    keyBase = physical * kPageStride + headOffset;
                    if constexpr (!sharedOffset) {
                        valueBase = physical * vPageStride + headOffset;
                    }
                }
                const uint64_t offset = (block & pageBlockMask) * blockStride;
                const uint64_t key = keyBase + offset;
                const uint64_t value = sharedOffset ? key : valueBase + offset;
                AppendKvAddress<sharedOffset>(key, value, blockY_, pending, pendingSpan, dstRow, tokenStride, emit);
            }
        } else {
            for (uint32_t i = part.firstIndex; i < fullEnd; ++i) {
                const uint32_t token = static_cast<uint32_t>(indices_.GetValue(i)) * BlockY();
                uint64_t key, value;
                if constexpr (isPaged) {
                    const uint32_t logicalPage = token / FullQuantLayout::PAGE_TOKENS;
                    if (logicalPage != cachedLogicalPage_) {
                        cachedLogicalPage_ = logicalPage;
                        cachedPhysicalPage_ = table_.GetValue(logicalPage);
                    }
                    const uint64_t inner = (token % FullQuantLayout::PAGE_TOKENS) * tokenStride + headOffset;
                    key = static_cast<uint64_t>(cachedPhysicalPage_) * kPageStride + inner;
                    value = sharedOffset ? key : static_cast<uint64_t>(cachedPhysicalPage_) * vPageStride + inner;
                } else {
                    key = kvStart * heads * HeadDim() + token * tokenStride + headOffset;
                    value = key;
                }
                AppendKvAddress<sharedOffset>(key, value, BlockY(), pending, pendingSpan, dstRow, tokenStride, emit);
            }
        }
        for (uint32_t i = fullEnd; i < explicitEnd; ++i) {
            SparseRun run;
            if (ReadBlock(indices_.GetValue(i), run)) {
                AppendKv<sharedOffset>(run, pending, pendingSpan, dstRow, kPageStride, vPageStride, heads, head,
                                       kvStart, emit);
            }
        }
        if constexpr (hasResidualBlock) {
            if (part.firstIndex <= explicitCount_ && part.endIndex > explicitCount_) {
                SparseRun run;
                if (ReadBlock(static_cast<int32_t>(residualBlockId_), run)) {
                    AppendKv<sharedOffset>(run, pending, pendingSpan, dstRow, kPageStride, vPageStride, heads, head,
                                           kvStart, emit);
                }
            }
        }
        if (pending.rows != 0U) {
            pending.dstRow = dstRow;
            emit(pending);
        }
    }

    __aicore__ inline bool Adjacent(const SparseRun& left, const SparseRun& right) const
    {
        return left.token + left.length == right.token &&
               (!isPaged || left.token / FullQuantLayout::PAGE_TOKENS == right.token / FullQuantLayout::PAGE_TOKENS);
    }

private:
    template <class PlanType>
    struct ScalePlanEmitter {
        PlanType* plan;

        __aicore__ inline void operator()(uint32_t record, uint32_t, const Page&, const SparseRun& span)
        {
            plan->SetSpan(record, span.token, span.length);
        }
    };

public:
    template <class PlanType = CopyPlan>
    __aicore__ inline Tile NextTile(uint32_t& cursor, uint32_t count, PlanType* plan = nullptr) const
    {
        ScalePlanEmitter<PlanType> recordSpan{plan};
        return NextScaleTile(cursor, count, recordSpan, plan != nullptr);
    }

    template <class Emit>
    __aicore__ inline Tile NextScaleTile(uint32_t& cursor, uint32_t count, Emit& emit, bool emitSpans = true) const
    {
        if (!unionRows && BlockY() == FullQuantLayout::PAGE_TOKENS) {
            return PageTile(cursor, count);
        }
        const uint32_t blocksPerChunk = FullBlocks(FullQuantLayout::PAGE_TOKENS);
        Tile tile{};
        uint32_t record = 0;
        for (uint32_t chunk = 0; chunk < FullQuantLayout::PAGES_PER_TILE; ++chunk) {
            auto& part = tile.pages[chunk];
            part.firstIndex = cursor;
            part.planBegin = record;
            uint32_t blocks = 0;
            SparseRun pending{};
            part.contiguous = true;
            uint32_t explicitEnd = count;
            if constexpr (hasResidualBlock) {
                explicitEnd = explicitEnd < explicitCount_ ? explicitEnd : explicitCount_;
            }
            while (cursor < explicitEnd && blocks < blocksPerChunk) {
                SparseRun run;
                const int32_t id = indices_.GetValue(cursor++);
                if constexpr (hasResidualBlock) {
                    // Mode 1 explicitly lists only complete visible blocks.
                    // The separately appended residual still uses ReadBlock.
                    ReadFullBlock(id, run);
                } else {
                    if (!ReadBlock(id, run)) {
                        continue;
                    }
                }
                AppendScale(run, pending, part, emit, emitSpans, chunk, record, blocks);
            }
            if constexpr (hasResidualBlock) {
                if (cursor == explicitCount_ && cursor < count && blocks < blocksPerChunk) {
                    SparseRun run;
                    ++cursor;
                    if (ReadBlock(static_cast<int32_t>(residualBlockId_), run)) {
                        AppendScale(run, pending, part, emit, emitSpans, chunk, record, blocks);
                    }
                }
            }
            if (emitSpans && pending.length != 0) {
                emit(record++, chunk, part, pending);
            }
            part.endIndex = cursor;
            part.planEnd = record;
        }
        return tile;
    }

private:
    // Consecutive complete blocks within a PA page share one page-table entry.
    template <bool sharedOffset, class Emit>
    __aicore__ inline bool WriteContiguousRecord(const Page& part, uint64_t kPageStride, uint64_t vPageStride,
                                                 uint32_t heads, uint32_t head, uint64_t kvStart, Emit emit) const
    {
        const uint32_t blockCount = part.endIndex - part.firstIndex;
        if ((!unionRows && BlockY() != 4U) || blockCount == 0U || part.validTokens != blockCount * BlockY()) {
            return false;
        }
        if constexpr (hasResidualBlock) {
            if (part.endIndex > explicitCount_) {
                return false;
            }
        }
        const int32_t firstBlock = indices_.GetValue(part.firstIndex);
        const int32_t lastBlock = indices_.GetValue(part.endIndex - 1U);
        // Sparse block IDs are strictly increasing, so the endpoints prove contiguity.
        if (firstBlock < 0 || lastBlock < firstBlock ||
            static_cast<uint32_t>(lastBlock - firstBlock) + 1U != blockCount) {
            return false;
        }
        const uint64_t firstToken = static_cast<uint64_t>(firstBlock) * BlockY();
        const uint64_t lastToken = static_cast<uint64_t>(lastBlock) * BlockY();
        const uint64_t logicalPage = firstToken / FullQuantLayout::PAGE_TOKENS;
        if (logicalPage >= static_cast<uint64_t>(maxPages_) ||
            lastToken / FullQuantLayout::PAGE_TOKENS != logicalPage) {
            return false;
        }
        const uint64_t physicalPage = table_.GetValue(static_cast<uint32_t>(logicalPage));
        const uint64_t sourceToken =
            physicalPage * FullQuantLayout::PAGE_TOKENS + firstToken % FullQuantLayout::PAGE_TOKENS;
        KvCopyRecord record{};
        record.key = KvOffset(sourceToken, kPageStride, heads, head, kvStart);
        record.value = sharedOffset ? record.key : KvOffset(sourceToken, vPageStride, heads, head, kvStart);
        record.rows = static_cast<uint16_t>(part.validTokens);
        record.ndNum = 1U;
        emit(record);
        return true;
    }

    __aicore__ inline void ReadFullBlock(int32_t id, SparseRun& run) const
    {
        const uint64_t token = static_cast<uint64_t>(id) * blockY_;
        run.length = blockY_;
        if constexpr (isPaged) {
            const uint32_t logicalPage = token / FullQuantLayout::PAGE_TOKENS;
            if (logicalPage != cachedLogicalPage_) {
                cachedLogicalPage_ = logicalPage;
                cachedPhysicalPage_ = table_.GetValue(logicalPage);
            }
            run.token = static_cast<uint64_t>(cachedPhysicalPage_) * FullQuantLayout::PAGE_TOKENS +
                        token % FullQuantLayout::PAGE_TOKENS;
        } else {
            run.token = token;
        }
    }

    __aicore__ inline uint32_t HeadDim() const
    {
        return headDim_;
    }

    // Keep the tail in the same merge/pair stream as the explicit prefix.
    template <bool sharedOffset, class Emit>
    __aicore__ inline void AppendKv(const SparseRun& run, KvCopyRecord& pending, uint64_t& pendingSpan,
                                    uint32_t& dstRow, uint64_t kPageStride, uint64_t vPageStride, uint32_t heads,
                                    uint32_t head, uint64_t kvStart, Emit& emit) const
    {
        const uint64_t key = KvOffset(run.token, kPageStride, heads, head, kvStart);
        const uint64_t value = sharedOffset ? key : KvOffset(run.token, vPageStride, heads, head, kvStart);
        AppendKvAddress<sharedOffset>(key, value, run.length, pending, pendingSpan, dstRow, TokenStride(heads), emit);
    }

    __aicore__ inline bool CanPairOffsets(uint64_t next, uint64_t previous) const
    {
        return next > previous && next - previous < 65536U && ((next - previous) & 31U) == 0U;
    }

    template <bool sharedOffset, class Emit>
    __aicore__ inline void AppendKvAddress(uint64_t key, uint64_t value, uint32_t rows, KvCopyRecord& pending,
                                           uint64_t& pendingSpan, uint32_t& dstRow, uint64_t tokenStride,
                                           Emit& emit) const
    {
        if (pending.rows != 0U) {
            if (key == pending.key + pendingSpan && (sharedOffset || value == pending.value + pendingSpan)) {
                pending.rows += rows;
                pendingSpan += static_cast<uint64_t>(rows) * tokenStride;
                return;
            }
            if (pending.rows == rows && CanPairOffsets(key, pending.key) &&
                (sharedOffset || CanPairOffsets(value, pending.value))) {
                pending.keyStride = key - pending.key;
                pending.valueStride = sharedOffset ? pending.keyStride : value - pending.value;
                pending.ndNum = 2;
                pending.dstRow = dstRow;
                emit(pending);
                dstRow += pending.rows * 2U;
                pending.rows = 0;
                return;
            }
            pending.dstRow = dstRow;
            emit(pending);
            dstRow += pending.rows;
        }
        pending = {key, value, 0, 0, static_cast<uint16_t>(rows), 0, 1};
        pendingSpan = static_cast<uint64_t>(rows) * tokenStride;
    }

    template <class Emit>
    __aicore__ inline void AppendScale(const SparseRun& run, SparseRun& pending, Page& part, Emit& emit, bool emitSpans,
                                       uint32_t chunk, uint32_t& record, uint32_t& blocks) const
    {
        if (blocks == 0) {
            part.sourceToken = run.token;
        }
        if (pending.length == 0) {
            pending = run;
        } else if (Adjacent(pending, run)) {
            pending.length += run.length;
        } else {
            part.contiguous = false;
            if (emitSpans) {
                emit(record++, chunk, part, pending);
            }
            pending = run;
        }
        part.validTokens += run.length;
        ++blocks;
    }

    __aicore__ inline uint64_t KvOffset(uint64_t token, uint64_t pageStride, uint32_t heads, uint32_t head,
                                        uint64_t kvStart) const
    {
        if constexpr (isPaged) {
            return token / FullQuantLayout::PAGE_TOKENS * pageStride +
                   token % FullQuantLayout::PAGE_TOKENS * TokenStride(heads) + head * headStride_;
        }
        return kvStart * heads * HeadDim() + token * TokenStride(heads) + head * headStride_;
    }

    __aicore__ inline uint64_t TokenStride(uint32_t heads) const
    {
        return tokenStride_ == 0U ? static_cast<uint64_t>(heads) * HeadDim() : tokenStride_;
    }

    IndexTensor indices_, table_;
    uint32_t blockShift_;
    uint32_t blockY_, visibleEnd_, maxPages_, explicitCount_, headDim_;
    uint64_t tokenStride_, headStride_;
    uint32_t residualBlockId_ = 0, residualSize_ = 0;
    mutable uint32_t cachedLogicalPage_ = UINT32_MAX;
    mutable int32_t cachedPhysicalPage_ = 0;
};

#endif

} // namespace GbsaKernelArch22::Int8
#endif
