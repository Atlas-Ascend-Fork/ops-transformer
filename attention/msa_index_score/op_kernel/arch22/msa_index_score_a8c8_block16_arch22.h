/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MSA_INDEX_SCORE_A8C8_BLOCK16_ARCH22_H
#define MSA_INDEX_SCORE_A8C8_BLOCK16_ARCH22_H

#include "msa_block_mmad_arch22.h"
#include "msa_score_ops_arch22.h"
#include "../msa_index_score_task.h"
#include "../catlass/arch/msa_cross_core_sync.hpp"

namespace MsaIndexScoreNs {

template <uint32_t COMPRESS_FACTOR = 1U, bool FAST_SCORE = false>
class MsaA8c8Block16 {
    using Event = AscendC::HardEvent;
    using Bytes = AscendC::GlobalTensor<int8_t>;
    using Floats = AscendC::LocalTensor<float>;
    using Halves = AscendC::LocalTensor<half>;
    using Arch = Catlass::Arch::AtlasA2;
    using Resource = Catlass::Arch::Resource<Arch>;
    using RowMajor = Catlass::layout::RowMajor;
    using ColumnMajor = Catlass::layout::ColumnMajor;
    using Query = Catlass::Gemm::GemmType<int8_t, RowMajor>;
    using Key = Catlass::Gemm::GemmType<int8_t, ColumnMajor>;
    using Accum = Catlass::Gemm::GemmType<half, RowMajor>;
    using Mmad = MsaBlockMmad<Query, Key, Accum, 2U, true, true, true>;

    static constexpr uint32_t FP32_BLOCK = MSA_FP32_PER_BLOCK, FP32_REPEAT = MSA_FP32_PER_REPEAT;
    static constexpr uint32_t SLOT_COUNT = MSA_A8C8_BLOCK16_STAGES;
    static constexpr uint32_t TILE_ROWS = MSA_ROW_TILE_M, TILE_COLS = MSA_BLOCK_SIZE;
    static_assert(COMPRESS_FACTOR >= 1U && COMPRESS_FACTOR <= 16U && 16U % COMPRESS_FACTOR == 0U);
    static constexpr bool COMPRESSED = COMPRESS_FACTOR == 4U, GENERIC_POOL = COMPRESS_FACTOR != 1U && !COMPRESSED;
    static_assert(!FAST_SCORE || COMPRESSED);
    static constexpr uint32_t GROUP_SIZE = MSA_A8C8_C4_GROUP_SIZE, GROUP_STAGES = MSA_A8C8_C4_GROUP_STAGES;
    static constexpr uint32_t POOL = MSA_BLOCK16_SIZE / COMPRESS_FACTOR, BLOCKS_PER_TILE = TILE_COLS / POOL;
    static constexpr uint32_t STORE_TILES = COMPRESS_FACTOR == 1U ? 2U : 1U, STORE_COLS = STORE_TILES * BLOCKS_PER_TILE;
    static constexpr uint32_t TILE_ELEMS = TILE_ROWS * TILE_COLS, RAW_OFFSET = TILE_ELEMS * sizeof(int8_t);
    static constexpr uint32_t FLOAT_OFFSET = RAW_OFFSET + TILE_ELEMS * sizeof(half);
    static constexpr uint32_t KEY_SCALE_OFFSET = FLOAT_OFFSET + TILE_ELEMS * sizeof(float);
    static constexpr uint32_t PREFETCH_ROWS = TILE_ROWS / 2U, PREFETCH_RAW_ELEMS = PREFETCH_ROWS * TILE_COLS;
    static constexpr uint32_t Q_SCALE_OFFSET = KEY_SCALE_OFFSET + (COMPRESSED ? 2U : 1U) * TILE_COLS * sizeof(float);
    static constexpr uint32_t BROADCAST_OFFSET = Q_SCALE_OFFSET + TILE_ROWS * sizeof(float);
    static constexpr uint32_t REDUCED_OFFSET = BROADCAST_OFFSET + TILE_ROWS * FP32_BLOCK * sizeof(float);
    static constexpr uint32_t ROW_MAX_ELEMS =
        GENERIC_POOL ? 0U : (COMPRESSED ? PREFETCH_ROWS : TILE_ROWS) * BLOCKS_PER_TILE;
    static constexpr uint32_t MASKED_OFFSET = REDUCED_OFFSET + ROW_MAX_ELEMS * sizeof(float);
    static constexpr uint32_t PARTIAL_OFFSET = MASKED_OFFSET + (COMPRESSED ? 0U : ROW_MAX_ELEMS) * sizeof(float);
    static constexpr uint32_t GATHER_OFFSET =
        PARTIAL_OFFSET + (COMPRESSED || POOL == 1U ? 0U : BLOCKS_PER_TILE * FP32_BLOCK) * sizeof(float);
    static constexpr uint32_t STAGED_OFFSET =
        GATHER_OFFSET + (COMPRESSED || (GENERIC_POOL && POOL > 1U) ? BLOCKS_PER_TILE : 0U) * sizeof(uint32_t);
    static constexpr uint32_t STORE_ELEMS = (GENERIC_POOL ? PREFETCH_ROWS : TILE_ROWS) * STORE_COLS;
    static constexpr uint32_t STORE_OFFSET = STAGED_OFFSET + STORE_ELEMS * sizeof(float);
    static constexpr uint32_t PACKET_GROUPS = MSA_A8C8_C4_FAST_PACKET_GROUPS;
    static constexpr uint32_t NZ_C0 = MSA_DATABLOCK_BYTES / sizeof(half);
    static constexpr uint32_t WIDE_K_ROWS_PER_REPEAT = FP32_REPEAT / NZ_C0;
    static constexpr uint32_t WIDE_K_SCALE_ELEMS = TILE_COLS * WIDE_K_ROWS_PER_REPEAT;
    static constexpr uint32_t WIDE_K_SCALE_OFFSET = TILE_COLS + FP32_REPEAT;
    static constexpr uint32_t COMPACT_ELEMS = PREFETCH_ROWS * BLOCKS_PER_TILE;
    static constexpr uint32_t SCALE_SCRATCH_OFFSET =
        STORE_OFFSET + STORE_ELEMS * sizeof(float) + BLOCKS_PER_TILE * sizeof(uint32_t);
    static constexpr uint32_t SCALE_SCRATCH_END = SCALE_SCRATCH_OFFSET + COMPACT_ELEMS * sizeof(half);
    static constexpr uint32_t UB_BANK_GROUP_PERIOD = 512U;
    static constexpr uint32_t NZ_QUERY_OFFSET = MsaAlignUpPow2(SCALE_SCRATCH_END, UB_BANK_GROUP_PERIOD) +
                                                (REDUCED_OFFSET + UB_BANK_GROUP_PERIOD / 2U) % UB_BANK_GROUP_PERIOD +
                                                (COMPACT_ELEMS + BLOCKS_PER_TILE) * sizeof(float);
    static_assert(!FAST_SCORE || NZ_QUERY_OFFSET + 2U * COMPACT_ELEMS * sizeof(float) <= Arch::UB_SIZE);

    struct TaskRange {
        uint32_t assignment = 0U;
        uint64_t groupBase = 0U, groupBegin = 0U, groupEnd = 0U;
    };
    static_assert(STORE_OFFSET + STORE_ELEMS * sizeof(float) <= Arch::UB_SIZE);

public:
    __aicore__ inline void Init(GM_ADDR query, GM_ADDR key, GM_ADDR blockTable, GM_ADDR queryScale, GM_ADDR keyScale,
                                GM_ADDR actualSeqQlen, GM_ADDR actualSeqKlen, GM_ADDR startLoc, GM_ADDR score,
                                GM_ADDR workspace, const MsaIndexScoreTilingData* tiling)
    {
        tiling_ = tiling;
        query_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(query));
        key_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(key));
        blockTable_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(blockTable));
        queryScale_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(queryScale));
        keyScale_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(keyScale));
        score_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(score));
        acc_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(workspace));
        const auto ws = reinterpret_cast<__gm__ int8_t*>(workspace);
        keyScratch_.SetGlobalBuffer(ws + tiling_->kScratchOffsetBytes);
        queryScratch_.SetGlobalBuffer(ws + tiling_->qScratchOffsetBytes);
        AscendC::GlobalTensor<int32_t> qlen, klen, starts;
        qlen.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(actualSeqQlen));
        klen.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(actualSeqKlen));
        starts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(startLoc));
        const bool rotateChunks = COMPRESSED && tiling_->kvChunks == AscendC::GetBlockNum();
        scheduler_.Init(tiling_->batch, tiling_->numQHeads, tiling_->maxBlocksPerBatch, tiling_->scoreBlockStride,
                        tiling_->sparseMode, tiling_->initBlocks, tiling_->localBlocks, tiling_->keyLayout,
                        tiling_->kvChunks, qlen, klen, starts, rotateChunks, 0U, 0U, tiling_->tableWidth, 0U,
                        tiling_->pageSize, tiling_->totalQ, COMPRESS_FACTOR, tiling_->totalTasks);
        paged_ = MsaIsPaKeyLayout(tiling_->keyLayout);
        queryNeedsCopy_ = tiling_->paddedHeadDim != tiling_->headDim || !Aligned(reinterpret_cast<uint64_t>(query));
        const bool alignedKey = tiling_->paddedHeadDim == tiling_->headDim &&
                                Aligned(reinterpret_cast<uint64_t>(key)) && Aligned(tiling_->strideKvToken) &&
                                (!paged_ || Aligned(tiling_->strideKvBlock));
        directSmallPage_ =
            alignedKey && paged_ && (tiling_->pageSize == MSA_BLOCK16_SIZE || (COMPRESSED && tiling_->pageSize == 32U));
        keyNeedsCopy_ = !alignedKey || (paged_ && tiling_->pageSize != TILE_COLS && !directSmallPage_);
    }

    __aicore__ inline void Process()
    {
        if ASCEND_IS_AIC {
            RunCube();
        }
        if ASCEND_IS_AIV {
            RunVector();
        }
    }

private:
    __aicore__ inline static bool Aligned(uint64_t bytes)
    {
        return bytes % MSA_DATABLOCK_BYTES == 0U;
    }
    __aicore__ inline static void Wait(uint16_t flag)
    {
        AscendC::CrossCoreWaitFlag(flag);
    }
    template <Event E>
    __aicore__ inline static void Sync(int32_t id)
    {
        AscendC::SetFlag<E>(id);
        AscendC::WaitFlag<E>(id);
    }

    __aicore__ inline void Decode(uint32_t assignment, MsaTask& task)
    {
        scheduler_.Decode(assignment, task);
        // Remove scheduler overlap on the last M tile. MMAD pads the remaining rows.
        const uint32_t overlap = (TILE_ROWS - task.mStart % TILE_ROWS) % TILE_ROWS;
        task.mStart += overlap;
        task.mActual -= overlap;
        task.globalRowBase += overlap;
    }
    __aicore__ inline static uint32_t TaskGroupCount(const MsaTask& task)
    {
        // Even an empty-K M task must own its score padding.
        return MsaMaxU32(1U, MsaCeilDiv(task.sStileEnd - task.sStileBegin, GROUP_SIZE));
    }

    __aicore__ inline TaskRange GetTaskRange(uint32_t core, uint32_t cores)
    {
        if constexpr (!FAST_SCORE) {
            return {core};
        }
        uint64_t groups = 0U;
        MsaTask task;
        for (uint32_t i = 0U; i < scheduler_.TotalTasks(); ++i) {
            Decode(i, task);
            groups += TaskGroupCount(task);
        }
        if (scheduler_.TotalTasks() != 0U) {
            scheduler_.Reset();
        }
        return {0U, 0U, groups * core / cores, groups * (core + 1U) / cores};
    }
    __aicore__ inline bool NextTask(TaskRange& range, MsaTask& task, uint32_t cores)
    {
        if (FAST_SCORE && range.groupBegin == range.groupEnd) {
            return false;
        }
        while (range.assignment < scheduler_.TotalTasks() && (!FAST_SCORE || range.groupBase < range.groupEnd)) {
            Decode(range.assignment, task);
            range.assignment += FAST_SCORE ? 1U : cores;
            if constexpr (!FAST_SCORE) {
                return true;
            }
            const uint64_t base = range.groupBase;
            range.groupBase += TaskGroupCount(task);
            if (range.groupBase <= range.groupBegin) {
                continue;
            }
            const uint32_t first = range.groupBegin > base ? static_cast<uint32_t>(range.groupBegin - base) : 0U;
            const uint32_t end =
                static_cast<uint32_t>((range.groupEnd < range.groupBase ? range.groupEnd : range.groupBase) - base);
            const uint32_t startTile = task.sStileBegin;
            task.sStileBegin = MsaMinU32(task.sStileEnd, startTile + first * GROUP_SIZE);
            task.sStileEnd = MsaMinU32(task.sStileEnd, startTile + end * GROUP_SIZE);
            task.writeTailFill = task.writeTailFill && range.groupEnd >= range.groupBase;
            // Both lanes need complete 8-row broadcasts. A short final KV tile stays ND.
            const bool aligned = tiling_->numQHeads >= FP32_BLOCK || task.mActual % (2U * FP32_BLOCK) == 0U;
            const auto complete = MsaMinU32(task.fullEndBlk, task.visibleEndBlk) / BLOCKS_PER_TILE;
            const uint32_t kvTiles = static_cast<uint32_t>(task.kvLen) / TILE_COLS;
            nzEnd_ = aligned ? MsaMinU32(task.sStileEnd, MsaMinU32(complete, kvTiles)) : 0U;
            return true;
        }
        return false;
    }
    __aicore__ inline uint32_t TileKeyRows(const MsaTask& task, uint32_t tile) const
    {
        const uint32_t cap = MsaMinU32(static_cast<uint32_t>(task.kvLen), task.visibleEndBlk * POOL);
        return MsaMinU32(TILE_COLS, cap - tile * TILE_COLS);
    }
    __aicore__ inline bool CopyKeyTile(uint32_t validRows) const
    {
        // Packed TND has no physical page padding for a partial final tile.
        return keyNeedsCopy_ || (!paged_ && validRows != MsaAlignUpPow2(validRows, MSA_M_ALIGN));
    }
    __aicore__ inline uint32_t PhysicalPage(const MsaTask& task, uint32_t keyRow) const
    {
        const uint64_t index = static_cast<uint64_t>(task.batchIdx) * tiling_->tableWidth + keyRow / tiling_->pageSize;
        return static_cast<uint32_t>(blockTable_.GetValue(index));
    }
    struct KeyRun {
        uint64_t offset;
        uint32_t rows;
    };

    template <bool SCALE = false, bool PAGE_ALIGNED = false>
    __aicore__ inline KeyRun DescribeKeyRun(const MsaTask& task, uint32_t keyRow, uint32_t remaining,
                                            bool contiguousPages = false) const
    {
        const uint32_t rowStride = SCALE ? 1U : tiling_->strideKvToken;
        if (!PAGE_ALIGNED && !paged_) {
            return {(static_cast<uint64_t>(task.cuKStart) + keyRow) * rowStride, remaining};
        }
        const uint32_t firstPage = PhysicalPage(task, keyRow);
        const uint32_t pageRows = PAGE_ALIGNED && !COMPRESSED ? MSA_BLOCK16_SIZE : tiling_->pageSize;
        const uint32_t inPage = PAGE_ALIGNED ? 0U : keyRow % pageRows;
        const uint32_t pageStride = SCALE ? tiling_->strideScalePage : tiling_->strideKvBlock;
        uint32_t run = MsaMinU32(remaining, pageRows - inPage);
        for (uint32_t nextPage = firstPage + 1U;
             contiguousPages && run < remaining && PhysicalPage(task, keyRow + run) == nextPage; ++nextPage) {
            run += MsaMinU32(remaining - run, pageRows);
        }
        return {static_cast<uint64_t>(firstPage) * pageStride + static_cast<uint64_t>(inPage) * rowStride, run};
    }
    __aicore__ inline uint64_t AccOffset(uint32_t core, uint32_t sequence) const
    {
        return (static_cast<uint64_t>(core) * SLOT_COUNT + sequence % SLOT_COUNT) * TILE_ELEMS;
    }
    __aicore__ inline uint64_t GroupAccOffset(uint32_t core, uint32_t group, uint32_t tileInGroup) const
    {
        constexpr uint32_t ring = GROUP_STAGES * PACKET_GROUPS;
        return ((static_cast<uint64_t>(core) * ring + group % ring) * GROUP_SIZE + tileInGroup) * TILE_ELEMS;
    }
    __aicore__ inline uint64_t ScratchOffset(uint32_t core, uint32_t sequence) const
    {
        return (static_cast<uint64_t>(core) * SLOT_COUNT + sequence % SLOT_COUNT) * TILE_COLS * tiling_->paddedHeadDim;
    }

    __aicore__ inline void IssueSmallPages(Mmad& mm, const MsaTask& task, uint32_t tile, uint32_t columns)
    {
        const uint32_t pageRows = COMPRESSED ? tiling_->pageSize : MSA_BLOCK16_SIZE;
        const bool contiguous = tiling_->strideKvBlock == pageRows * tiling_->strideKvToken;
        for (uint32_t column = 0U; column < columns;) {
            const auto run = DescribeKeyRun<false, true>(task, tile * TILE_COLS + column, columns - column, contiguous);
            const ColumnMajor segment(tiling_->paddedHeadDim, run.rows, tiling_->strideKvToken);
            // A short final tile can read within the last allocated page. AIV masks excess lanes.
            mm.AppendKSegment(key_[run.offset], segment, column, column + run.rows == columns);
            column += run.rows;
        }
    }
    __aicore__ inline static uint16_t StreamScoreReadyFlag(uint32_t relative)
    {
        return static_cast<uint16_t>(MSA_FLAG_FIRST_S_READY + (relative / GROUP_SIZE) % 4U);
    }
    struct FastKTile {
        uint32_t columns;
        bool keepNz;
    };
    __aicore__ inline void ConsumeGroupTile(Mmad& mm, const MsaTask& task, uint32_t core, uint32_t group,
                                            uint32_t member, FastKTile tile)
    {
        const uint32_t columns = tile.columns;
        const Catlass::GemmCoord shape(task.mActual, columns, tiling_->paddedHeadDim);
        mm.ConsumeK(acc_[GroupAccOffset(core, group, member)], RowMajor(task.mActual, columns, columns), shape,
                    tile.keepNz);
    }
    __aicore__ inline FastKTile IssueFastKTile(Mmad& mm, const MsaTask& task, uint32_t tile,
                                               const AscendC::Nd2NzParams& copy)
    {
        if (tile >= nzEnd_) {
            const uint32_t columns = MsaAlignUpPow2(TileKeyRows(task, tile), MSA_M_ALIGN);
            IssueSmallPages(mm, task, tile, columns);
            return {columns, false};
        }
        // A full C4 tile spans one P128 or four P32 pages. Read each page ID only once.
        const uint64_t stride = tiling_->strideKvBlock;
        const uint32_t pages = tiling_->pageSize == TILE_COLS ? 1U : 4U;
        const uint64_t base = static_cast<uint64_t>(task.batchIdx) * tiling_->tableWidth + tile * pages;
        const uint64_t p0 = blockTable_.GetValue(base);
        if (pages == 1U) {
            mm.IssuePreparedResidueKTile(key_[p0 * stride], copy);
        } else {
            const uint64_t p1 = blockTable_.GetValue(base + 1U), p2 = blockTable_.GetValue(base + 2U);
            const uint64_t p3 = blockTable_.GetValue(base + 3U);
            if (stride == tiling_->pageSize * tiling_->strideKvToken && p1 == p0 + 1 && p2 == p0 + 2 && p3 == p0 + 3) {
                mm.IssuePreparedResidueKTile(key_[p0 * stride], copy);
            } else {
                mm.AppendResiduePage(key_[p0 * stride], copy, 0U, 4U);
                mm.AppendResiduePage(key_[p1 * stride], copy, 1U, 4U);
                mm.AppendResiduePage(key_[p2 * stride], copy, 2U, 4U);
                mm.AppendResiduePage(key_[p3 * stride], copy, 3U, 4U);
            }
        }
        return {TILE_COLS, true};
    }

    __aicore__ inline void RunFastCubeTask(Mmad& mm, const MsaTask& task, uint32_t core, uint32_t& group)
    {
        static_assert(GROUP_SIZE == 2U);
        const auto copy = Mmad::PrepareResidueKTileCopy(tiling_->paddedHeadDim, tiling_->strideKvToken, POOL);
        FastKTile leading = IssueFastKTile(mm, task, task.sStileBegin, copy);
        for (uint32_t first = task.sStileBegin; first < task.sStileEnd; first += GROUP_SIZE, ++group) {
            const uint32_t count = MsaMinU32(task.sStileEnd - first, GROUP_SIZE);
            const FastKTile trailing = count == GROUP_SIZE ? IssueFastKTile(mm, task, first + 1U, copy) : FastKTile{};
            if (group % PACKET_GROUPS == 0U && group >= PACKET_GROUPS * GROUP_STAGES) {
                Wait(MSA_FLAG_S_READY_REVERSE);
            }
            ConsumeGroupTile(mm, task, core, group, 0U, leading);
            // Refill L1B before the second MMAD. Packet credit still protects the score slot.
            if (first + GROUP_SIZE < task.sStileEnd) {
                leading = IssueFastKTile(mm, task, first + GROUP_SIZE, copy);
            }
            if (count == GROUP_SIZE) {
                ConsumeGroupTile(mm, task, core, group, 1U, trailing);
            }
            AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(StreamScoreReadyFlag(first - task.sStileBegin));
        }
    }

    __aicore__ inline void RunCube()
    {
        Resource resource;
        Mmad mm(resource);
        const uint32_t core = AscendC::GetBlockIdx(), cores = AscendC::GetBlockNum();
        const uint32_t dim = tiling_->paddedHeadDim;
        uint32_t sequence = 0U, group = 0U;
        MsaTask task;
        auto tasks = GetTaskRange(core, cores);
        while (NextTask(tasks, task, cores)) {
            if (task.sStileBegin == task.sStileEnd) {
                continue;
            }
            const RowMajor qLayout(task.mActual, dim, dim);
            const Catlass::GemmCoord qShape(task.mActual, TILE_COLS, dim);
            if (!FAST_SCORE && queryNeedsCopy_) {
                Wait(MSA_FLAG_K_READY_2);
                mm.LoadQ(queryScratch_[static_cast<uint64_t>(core) * tiling_->qScratchBytesPerCore], qLayout, qShape);
            } else {
                mm.LoadQ(query_[static_cast<uint64_t>(task.globalRowBase) * dim], qLayout, qShape);
            }
            if constexpr (FAST_SCORE) {
                RunFastCubeTask(mm, task, core, group);
                group = MsaAlignUpPow2(group, PACKET_GROUPS);
                continue;
            }
            for (uint32_t tile = task.sStileBegin; tile < task.sStileEnd; ++tile, ++sequence) {
                const uint32_t validRows = TileKeyRows(task, tile);
                const uint32_t columns = MsaAlignUpPow2(validRows, MSA_M_ALIGN);
                const Catlass::GemmCoord shape(task.mActual, columns, dim);
                if (CopyKeyTile(validRows)) {
                    Wait(MSA_FLAG_K_READY);
                    mm.IssueK(keyScratch_[ScratchOffset(core, sequence)], ColumnMajor(dim, columns, dim), shape);
                } else if (directSmallPage_) {
                    IssueSmallPages(mm, task, tile, columns);
                } else {
                    const auto run = DescribeKeyRun(task, tile * TILE_COLS, 1U);
                    mm.IssueK(key_[run.offset], ColumnMajor(dim, columns, tiling_->strideKvToken), shape);
                }
                // Both vector lanes release the slot after issuing their own GM reads.
                if (sequence >= SLOT_COUNT) {
                    Wait(MSA_FLAG_S_READY_REVERSE);
                }
                mm.ConsumeK(acc_[AccOffset(core, sequence)], RowMajor(task.mActual, columns, columns), shape);
                AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(MSA_FLAG_S_READY);
            }
        }
        uint32_t pending = MsaMinU32(sequence, SLOT_COUNT);
        if constexpr (FAST_SCORE) {
            pending = MsaMinU32(group / PACKET_GROUPS, GROUP_STAGES);
        }
        for (uint32_t i = 0U; i < pending; ++i) {
            Wait(MSA_FLAG_S_READY_REVERSE);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void CopyRows(const Bytes& dst, const Bytes& src, uint32_t validRows, uint32_t totalRows,
                                    uint32_t srcStride)
    {
        const uint32_t dim = tiling_->headDim, padded = tiling_->paddedHeadDim;
        const AscendC::DataCopyExtParams copy{static_cast<uint16_t>(validRows), dim, srcStride - dim, 0U, 0U};
        const AscendC::DataCopyPadExtParams<int8_t> pad{true, 0U, static_cast<uint8_t>(padded - dim), 0};
        AscendC::DataCopyPad(copy_, src, copy, pad);
        Sync<Event::MTE2_MTE3>(EVENT_ID2);
        if (validRows < totalRows) {
            auto words = copy_[validRows * padded].template ReinterpretCast<int16_t>();
            AscendC::Duplicate(words, static_cast<int16_t>(0), (totalRows - validRows) * padded / sizeof(int16_t));
            Sync<Event::V_MTE3>(EVENT_ID2);
        }
        AscendC::DataCopy(dst, copy_, totalRows * padded);
        Sync<Event::MTE3_MTE2>(EVENT_ID2);
        Sync<Event::MTE3_V>(EVENT_ID2);
    }

    __aicore__ inline void PrefetchKey(const MsaTask& task, uint32_t tile, uint32_t sequence, uint32_t core,
                                       uint32_t sub)
    {
        const uint32_t validRows = TileKeyRows(task, tile);
        if (!CopyKeyTile(validRows)) {
            return;
        }
        constexpr uint32_t halfTile = TILE_COLS / 2U;
        const uint32_t begin = sub * halfTile;
        const uint32_t end = MsaMinU32(begin + halfTile, validRows);
        const uint32_t roundedEnd = MsaMinU32(begin + halfTile, MsaAlignUpPow2(validRows, MSA_M_ALIGN));
        const uint64_t dst = ScratchOffset(core, sequence);
        const bool contiguous = tiling_->strideKvBlock == tiling_->pageSize * tiling_->strideKvToken;
        for (uint32_t row = begin; row < end;) {
            const auto run = DescribeKeyRun(task, tile * TILE_COLS + row, end - row, contiguous);
            const uint32_t copyRows = row + run.rows == end ? roundedEnd - row : run.rows;
            CopyRows(keyScratch_[dst + row * tiling_->paddedHeadDim], key_[run.offset], run.rows, copyRows,
                     tiling_->strideKvToken);
            row += run.rows;
        }
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(MSA_FLAG_K_READY);
    }

    __aicore__ inline void LoadKeyScale(const MsaTask& task, uint32_t tile, uint32_t validRows, const Floats& scale)
    {
        const uint32_t firstPadding = MsaAlignUpPow2(validRows, FP32_BLOCK);
        if (firstPadding < MsaAlignUpPow2(validRows, MSA_M_ALIGN)) {
            AscendC::Duplicate(scale[firstPadding], 0.0F, MsaAlignUpPow2(validRows, MSA_M_ALIGN) - firstPadding);
            Sync<Event::V_MTE2>(EVENT_ID0);
        }
        for (uint32_t row = 0; row < validRows;) {
            const auto run = DescribeKeyRun<true>(task, tile * TILE_COLS + row, validRows - row,
                                                  tiling_->strideScalePage == tiling_->pageSize);
            MsaCopyScoreScales<true>(scale[row], keyScale_[run.offset], run.rows);
            row += run.rows;
        }
    }

    __aicore__ inline void PrepareQueryScale(const MsaTask& task, uint32_t rowOffset, uint32_t rows)
    {
        MsaCopyScoreScales<true>(queryScaleUb_, queryScale_[static_cast<uint64_t>(task.globalRowBase) + rowOffset],
                                 rows);
        Sync<Event::MTE2_V>(EVENT_ID0);
        AscendC::Brcb(queryBroadcast_, queryScaleUb_, MsaCeilDiv(rows, FP32_BLOCK), {1, 8});
        if constexpr (FAST_SCORE) {
            constexpr uint32_t blocksPerRow = NZ_C0 / FP32_BLOCK;
            if (rows % FP32_BLOCK != 0U) {
                return; // ND tail only. Do not let padded NZ broadcasts overlap.
            }
            const uint32_t headsPerSlice = rows / FP32_BLOCK;
            for (uint32_t part = 0U; part < blocksPerRow; ++part) {
                AscendC::Brcb(nzQuery_[part * FP32_BLOCK], queryScaleUb_, headsPerSlice, {blocksPerRow, NZ_C0});
                AscendC::Brcb(nzQuery_[rows * NZ_C0 + part * FP32_BLOCK], queryScaleUb_, headsPerSlice,
                              {blocksPerRow, NZ_C0});
            }
        }
    }

    __aicore__ inline void ApplyScales(uint32_t rows, uint32_t columns, const Halves& raw, const Floats& scale)
    {
        MsaCastScore<PREFETCH_RAW_ELEMS>(float_, raw, rows * columns);
        AscendC::PipeBarrier<PIPE_V>();
        MsaMultiplyScore<PREFETCH_RAW_ELEMS>(float_, MsaNativeHalfCopy::RESTORE_SCALE, rows * columns);
        AscendC::PipeBarrier<PIPE_V>();
        const uint8_t stride = static_cast<uint8_t>(columns / FP32_BLOCK);
        const AscendC::BinaryRepeatParams queryBroadcast(1, 1, 0, stride, stride, 1);
        MsaMultiplyScoreColumns(float_, scale, rows, columns, columns);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t col = 0U; col < columns; col += FP32_REPEAT) {
            const uint32_t lanes = MsaMinU32(FP32_REPEAT, columns - col);
            AscendC::Mul(float_[col], float_[col], queryBroadcast_, lanes, static_cast<uint8_t>(rows), queryBroadcast);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void PoolFullTile(uint32_t rows)
    {
        constexpr uint32_t repeatsPerPass = (255U / BLOCKS_PER_TILE) * BLOCKS_PER_TILE;
        const uint32_t repeats = rows * BLOCKS_PER_TILE;
        for (uint32_t offset = 0U; offset < repeats; offset += repeatsPerPass) {
            AscendC::WholeReduceMax(reduced_[offset], float_[offset * POOL], POOL,
                                    MsaMinU32(repeatsPerPass, repeats - offset), 1, 1, POOL / FP32_BLOCK,
                                    AscendC::ReduceOrder::ORDER_ONLY_VALUE);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void PoolMaskedToken(const Floats& dst, uint32_t firstRow, uint32_t columns, uint32_t visible)
    {
        const uint32_t heads = tiling_->numQHeads;
        const uint32_t blocks = MsaCeilDiv(visible, POOL);
        constexpr auto order = AscendC::ReduceOrder::ORDER_ONLY_VALUE;
        for (uint32_t block = 0U; block < blocks; ++block) {
            const uint32_t first = block * POOL;
            const uint32_t mask = MsaMinU32(POOL, visible - first);
            AscendC::WholeReduceMax(masked_[block * TILE_ROWS], float_[firstRow * columns + first], mask, heads, 1, 1,
                                    columns / FP32_BLOCK, order);
        }
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t block = 0U; block < blocks; ++block) {
            auto result = partial_[block * FP32_BLOCK];
            auto values = masked_[block * TILE_ROWS];
            AscendC::WholeReduceMax(result, values, MsaMinU32(heads, FP32_REPEAT), heads > FP32_REPEAT ? 2U : 1U, 1, 1,
                                    FP32_REPEAT / FP32_BLOCK, order);
        }
        Sync<Event::V_S>(EVENT_ID0);
        for (uint32_t block = 0U; block < blocks; ++block) {
            const uint32_t offset = block * FP32_BLOCK;
            float value = partial_.GetValue(offset);
            if (heads > FP32_REPEAT) {
                const float other = partial_.GetValue(offset + 1U);
                value = value > other ? value : other;
            }
            dst.SetValue(block, value * Normalization());
        }
        Sync<Event::S_V>(EVENT_ID0);
    }

    __aicore__ inline float Normalization() const
    {
        // log2(e) / sqrt(D) for supported logical head dimensions.
        switch (tiling_->headDim) {
            case 16U:
                return 0.36067376F;
            case 32U:
                return 0.25503486F;
            case 48U:
                return 0.20823510F;
            case 64U:
                return 0.18033688F;
            case 80U:
                return 0.16129822F;
            case 96U:
                return 0.14724445F;
            case 112U:
                return 0.13632187F;
            default:
                return 0.12751743F;
        }
    }

    __aicore__ inline void ReduceCompressedGroups(const Floats& result, const Floats& headMax)
    {
        constexpr uint32_t groups = TILE_COLS / FP32_BLOCK;
        constexpr uint32_t blocksPerRepeat = FP32_REPEAT / FP32_BLOCK;
        constexpr uint32_t repeats = TILE_COLS / FP32_REPEAT;
        // Each 32B FP32 data block holds two four-row pools. Reduce the two
        // halves independently across all eight data blocks of each repeat.
        uint64_t lowRows[2] = {0x0f0f0f0f0f0f0f0fULL, 0U};
        uint64_t highRows[2] = {0xf0f0f0f0f0f0f0f0ULL, 0U};
        AscendC::BlockReduceMax(result, headMax, repeats, lowRows, 1, 1, blocksPerRepeat);
        AscendC::BlockReduceMax(result[groups], headMax, repeats, highRows, 1, 1, blocksPerRepeat);
    }
    template <bool NZ = false>
    __aicore__ inline static void ReduceHeads(const Floats& input, uint32_t columns, uint32_t heads,
                                              uint32_t tokens = 1U)
    {
        const uint32_t tokenStride = heads * columns;
        const auto stride = static_cast<uint8_t>(tokenStride / FP32_BLOCK);
        const AscendC::BinaryRepeatParams batch(1U, 1U, 1U, stride, stride, stride);
        for (uint32_t count = heads / 2U; count != 0U; count /= 2U) {
            const uint32_t elements = count * columns;
            if constexpr (NZ) {
                for (uint32_t col = 0U; col < elements; col += FP32_REPEAT) {
                    const uint32_t lanes = MsaMinU32(FP32_REPEAT, elements - col);
                    AscendC::Max(input[col], input[col], input[elements + col], static_cast<uint64_t>(lanes),
                                 static_cast<uint8_t>(tokens), batch);
                }
            } else {
                for (uint32_t token = 0U; token < tokens; ++token) {
                    auto values = input[token * tokenStride];
                    AscendC::Max(values, values, values[elements], elements);
                }
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void PoolCompressedScores(const Floats& headData, const Floats& dst, uint32_t tokens,
                                                uint32_t heads, float norm)
    {
        ReduceHeads(headData, TILE_COLS, heads, tokens);
        for (uint32_t token = 0U; token < tokens; ++token) {
            ReduceCompressedGroups(reduced_[token * BLOCKS_PER_TILE], headData[token * heads * TILE_COLS]);
        }
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t token = 0U; token < tokens; ++token) {
            AscendC::Gather(dst[token * STORE_COLS], reduced_[token * BLOCKS_PER_TILE], gatherOffsets_, 0U,
                            BLOCKS_PER_TILE);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(dst, dst, norm, tokens * STORE_COLS);
    }

    __aicore__ inline void ProcessNdScores(const MsaTask& task, uint32_t tile, uint32_t rowOffset, uint32_t rows,
                                           uint32_t columns)
    {
        const uint32_t heads = tiling_->numQHeads, tokens = rows / heads;
        const bool complete = task.fullEndBlk >= (tile + 1U) * BLOCKS_PER_TILE;
        if ((!COMPRESSED || !complete) && tile % STORE_TILES == 0U) {
            AscendC::Duplicate(staged_, -__builtin_inff(), tokens * STORE_COLS);
            AscendC::PipeBarrier<PIPE_V>();
        }
        const uint32_t tokenBase = (task.mStart + rowOffset) / heads;
        const uint32_t tileBegin = tile * TILE_COLS, tileEnd = tileBegin + TILE_COLS;
        const float norm = Normalization();
        const bool allFull = columns == TILE_COLS && complete;
        if (COMPRESSED && allFull) {
            return PoolCompressedScores(float_, staged_, tokens, heads, norm);
        }
        if constexpr (COMPRESS_FACTOR == 1U) {
            if (columns == TILE_COLS && (allFull || scheduler_.VisibleKeyEndOf(tokenBase + tokens - 1U) >= tileEnd)) {
                PoolFullTile(rows);
            }
        }
        for (uint32_t token = 0U; token < tokens; ++token) {
            const uint32_t visible =
                allFull ? tileEnd : static_cast<uint32_t>(scheduler_.VisibleKeyEndOf(tokenBase + token));
            if (visible <= tileBegin) {
                continue;
            }
            auto dst = staged_[token * STORE_COLS + (tile % STORE_TILES) * BLOCKS_PER_TILE];
            const bool full = columns == TILE_COLS && visible >= tileEnd;
            const uint32_t valid = MsaMinU32(columns, visible - tileBegin);
            if constexpr (COMPRESS_FACTOR != 1U) {
                auto headData = float_[token * heads * columns];
                if constexpr (GENERIC_POOL) {
                    PoolGenericScores(headData, dst, heads, columns, valid, norm);
                } else if (full) {
                    PoolCompressedScores(headData, dst, 1U, heads, norm);
                } else {
                    PoolCompressedTail(headData, dst, heads, columns, valid, norm);
                }
            } else if (full) {
                auto values = reduced_[token * heads * BLOCKS_PER_TILE];
                ReduceHeads(values, BLOCKS_PER_TILE, heads);
                AscendC::Muls(dst, values, norm, BLOCKS_PER_TILE);
            } else {
                PoolMaskedToken(dst, token * heads, columns, valid);
            }
        }
    }

    __aicore__ inline void PoolGenericScores(const Floats& headData, const Floats& dst, uint32_t heads,
                                             uint32_t columns, uint32_t valid, float norm)
    {
        ReduceHeads(headData, columns, heads);
        if constexpr (POOL == 1U) {
            AscendC::Muls(dst, headData, norm, valid);
            return;
        }
        for (uint32_t first = 0U; first < valid; first += POOL) {
            const uint32_t lanes = MsaMinU32(POOL, valid - first);
            const uint32_t inBlock = first % FP32_BLOCK;
            uint64_t mask[2] = {((1ULL << lanes) - 1ULL) << inBlock, 0ULL};
            AscendC::WholeReduceMax(partial_[(first / POOL) * FP32_BLOCK], headData[first - inBlock], mask, 1U, 1U, 1U,
                                    0U, AscendC::ReduceOrder::ORDER_ONLY_VALUE);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Gather(dst, partial_, gatherOffsets_, 0U, MsaCeilDiv(valid, POOL));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(dst, dst, norm, MsaCeilDiv(valid, POOL));
    }

    __aicore__ inline void PoolCompressedTail(const Floats& headData, const Floats& dst, uint32_t heads,
                                              uint32_t columns, uint32_t valid, float norm)
    {
        ReduceHeads(headData, columns, heads);
        Sync<Event::V_S>(EVENT_ID0);
        for (uint32_t first = 0U; first < valid; first += POOL) {
            float maxScore = headData.GetValue(first);
            for (uint32_t row = first + 1U; row < MsaMinU32(first + POOL, valid); ++row) {
                const float score = headData.GetValue(row);
                maxScore = score > maxScore ? score : maxScore;
            }
            dst.SetValue(first / POOL, maxScore * norm);
        }
        Sync<Event::S_V>(EVENT_ID0);
    }

    __aicore__ inline void WaitScoreStore()
    {
        if (COMPRESSED && scoreStorePending_) {
            AscendC::WaitFlag<Event::MTE3_V>(EVENT_ID1);
            scoreStorePending_ = false;
        }
    }

    __aicore__ inline void WriteScores(uint32_t token, uint32_t tokens, uint32_t column)
    {
        const uint32_t stride = tiling_->scoreBlockStride;
        const uint32_t writeCols = COMPRESS_FACTOR != 1U ? MsaMinU32(STORE_COLS, stride - column) : STORE_COLS;
        WaitScoreStore();
        // Rotate the FP32 slots only after MTE3 releases the previous one.
        auto ready = staged_;
        staged_ = store_;
        store_ = ready;
        Sync<Event::V_MTE3>(EVENT_ID1);
        const uint32_t sourceGap = (STORE_COLS - writeCols) * sizeof(float) / MSA_DATABLOCK_BYTES;
        const AscendC::DataCopyExtParams copy{static_cast<uint16_t>(tokens),
                                              writeCols * static_cast<uint32_t>(sizeof(float)), sourceGap,
                                              (stride - writeCols) * static_cast<uint32_t>(sizeof(float)), 0U};
        AscendC::DataCopyPad(score_[static_cast<uint64_t>(token) * stride + column], store_, copy);
        AscendC::SetFlag<Event::MTE3_V>(EVENT_ID1);
        scoreStorePending_ = COMPRESSED;
        if constexpr (!COMPRESSED) {
            AscendC::WaitFlag<Event::MTE3_V>(EVENT_ID1);
        }
    }

    __aicore__ inline void FillTail(uint32_t token, uint32_t tokens, uint32_t column)
    {
        const uint32_t stride = tiling_->scoreBlockStride;
        if (column >= stride || tokens == 0U) {
            return;
        }
        WaitScoreStore();
        AscendC::Duplicate(store_, -__builtin_inff(), STORE_ELEMS);
        Sync<Event::V_MTE3>(EVENT_ID1);
        for (uint32_t row = 0U; row < tokens; ++row) {
            const uint64_t base = static_cast<uint64_t>(token + row) * stride;
            for (uint32_t col = column; col < stride; col += STORE_ELEMS) {
                AscendC::DataCopy(score_[base + col], store_, MsaMinU32(STORE_ELEMS, stride - col));
            }
        }
        Sync<Event::MTE3_V>(EVENT_ID1);
    }
    // Direct C4 prefetches into alternate UB slots. Scratch reuse waits for S_READY.
    template <bool PREFETCH>
    __aicore__ inline uint32_t ReadNdScores(const MsaTask& task, uint32_t tile, uint32_t sequence, uint32_t core,
                                            uint32_t rowOffset, uint32_t rows)
    {
        const uint32_t slot = PREFETCH ? sequence % 2U : 0U;
        const uint32_t valid = TileKeyRows(task, tile);
        const uint32_t columns = MsaAlignUpPow2(valid, MSA_M_ALIGN);
        if (rows != 0U) {
            LoadKeyScale(task, tile, valid, keyScaleUb_[slot * TILE_COLS]);
        }
        if constexpr (PREFETCH) {
            AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(MSA_FLAG_S_READY);
        } else {
            Wait(MSA_FLAG_S_READY);
        }
        if (rows != 0U) {
            const auto offset = AccOffset(core, sequence) + rowOffset * columns;
            AscendC::DataCopy(raw_[slot * PREFETCH_RAW_ELEMS], acc_[offset], rows * columns);
        }
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(MSA_FLAG_S_READY_REVERSE);
        if constexpr (PREFETCH) {
            AscendC::SetFlag<Event::MTE2_V>(slot == 0U ? EVENT_ID2 : EVENT_ID3);
        }
        return columns;
    }
    template <bool PREFETCH>
    __aicore__ inline void RunNdTask(const MsaTask& task, uint32_t& sequence, uint32_t core, uint32_t sub,
                                     uint32_t rowOffset, uint32_t rows, uint32_t outToken, uint32_t tokens)
    {
        uint32_t next = 0U;
        if constexpr (PREFETCH) {
            next = ReadNdScores<true>(task, task.sStileBegin, sequence, core, rowOffset, rows);
        } else {
            for (uint32_t i = 0U; i < SLOT_COUNT && task.sStileBegin + i < task.sStileEnd; ++i) {
                PrefetchKey(task, task.sStileBegin + i, sequence + i, core, sub);
            }
        }
        for (uint32_t tile = task.sStileBegin; tile < task.sStileEnd; ++tile, ++sequence) {
            const uint32_t slot = PREFETCH ? sequence % 2U : 0U;
            const auto event = slot == 0U ? EVENT_ID2 : EVENT_ID3;
            uint32_t columns = next;
            if constexpr (PREFETCH) {
                AscendC::WaitFlag<Event::MTE2_V>(event);
                if (tile + 1U < task.sStileEnd) {
                    next = ReadNdScores<true>(task, tile + 1U, sequence + 1U, core, rowOffset, rows);
                }
            } else {
                columns = ReadNdScores<false>(task, tile, sequence, core, rowOffset, rows);
                if (tile + SLOT_COUNT < task.sStileEnd) {
                    PrefetchKey(task, tile + SLOT_COUNT, sequence + SLOT_COUNT, core, sub);
                }
                if (rows == 0U) {
                    continue;
                }
                Sync<Event::MTE2_V>(EVENT_ID0);
            }
            ApplyScales(rows, columns, raw_[slot * PREFETCH_RAW_ELEMS], keyScaleUb_[slot * TILE_COLS]);
            if constexpr (PREFETCH) {
                Sync<Event::V_MTE2>(event);
            }
            ProcessNdScores(task, tile, rowOffset, rows, columns);
            if ((tile + 1U) % STORE_TILES == 0U || tile + 1U == task.sStileEnd) {
                WriteScores(outToken, tokens, tile / STORE_TILES * STORE_COLS);
            }
            if constexpr (!PREFETCH) {
                Sync<Event::V_MTE2>(EVENT_ID0);
            }
        }
    }
    __aicore__ inline bool CanDelayQScale(uint32_t rows)
    {
        // Check full repeats in parallel. For short slices multiply Q before the four-way max.
        if (rows % FP32_REPEAT != 0U) {
            return false;
        }
        auto mask = reduced_.template ReinterpretCast<uint8_t>();
        AscendC::CompareScalar(mask, queryScaleUb_, 0x1p-20F, AscendC::CMPMODE::GE, rows);
        AscendC::CompareScalar(mask[MSA_DATABLOCK_BYTES], queryScaleUb_, 0x1p6F, AscendC::CMPMODE::LE, rows);
        Sync<Event::V_S>(EVENT_ID0);
        auto bits = mask.template ReinterpretCast<uint64_t>();
        constexpr uint32_t hi = MSA_DATABLOCK_BYTES / sizeof(uint64_t);
        return (bits.GetValue(0) & bits.GetValue(hi)) == UINT64_MAX &&
               (rows == FP32_REPEAT || (bits.GetValue(1) & bits.GetValue(hi + 1)) == UINT64_MAX);
    }
    __aicore__ inline Floats ExponentMask()
    {
        constexpr uint32_t maskOffset = WIDE_K_SCALE_OFFSET + WIDE_K_SCALE_ELEMS;
        static_assert((maskOffset + TILE_COLS) * sizeof(float) <= COMPACT_ELEMS * sizeof(half));
        return scaleScratch_.template ReinterpretCast<float>()[maskOffset];
    }
    __aicore__ inline bool CastAndCheckKScale(const Floats& scales, const Halves& raw, uint32_t rows)
    {
        static_assert(TILE_COLS == 128U);
        auto accepted = reduced_.template ReinterpretCast<uint8_t>();
        auto exponentBits = reduced_[FP32_BLOCK];
        // FP32 exponent prefix 01 selects 2^-63 <= |x| < 2, excluding NaN and Inf.
        AscendC::And(exponentBits.template ReinterpretCast<uint16_t>(), scales.template ReinterpretCast<uint16_t>(),
                     ExponentMask().template ReinterpretCast<uint16_t>(), 2U * TILE_COLS);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::CompareScalar(accepted, exponentBits, 0x1p-63F, AscendC::CMPMODE::EQ, TILE_COLS);
        AscendC::SetFlag<Event::V_S>(EVENT_ID0);
        // Cast overlaps the scalar check of both packed mask words.
        MsaCastScore<PREFETCH_RAW_ELEMS>(float_, raw, rows * TILE_COLS);
        AscendC::WaitFlag<Event::V_S>(EVENT_ID0);
        auto words = accepted.template ReinterpretCast<uint64_t>();
        return words.GetValue(0U) == UINT64_MAX && words.GetValue(1U) == UINT64_MAX;
    }

    __aicore__ inline void InitNzOffsets()
    {
        // Each panel repeats the same C0 columns for four rows of Q.
        auto offsets = copy_.template ReinterpretCast<int32_t>();
        auto lanes = offsets[WIDE_K_SCALE_ELEMS];
        AscendC::CreateVecIndex(lanes, 0, NZ_C0);
        AscendC::PipeBarrier<PIPE_V>();
        auto bits = lanes.template ReinterpretCast<uint32_t>();
        AscendC::ShiftLeft(bits, bits, 4U, NZ_C0); // C4 FP32 scales are 16 bytes apart.
        AscendC::PipeBarrier<PIPE_V>();
        constexpr uint32_t panels = BLOCKS_PER_TILE / NZ_C0;
        const AscendC::UnaryRepeatParams broadcast(1U, 1U, NZ_C0 / FP32_BLOCK, 0U);
        for (uint32_t panel = 0; panel < TILE_COLS / NZ_C0; ++panel) {
            const uint32_t first = (panel % panels) * NZ_C0 * POOL + panel / panels;
            AscendC::Adds(offsets[panel * FP32_REPEAT], lanes, static_cast<int32_t>(first * sizeof(float)),
                          static_cast<uint64_t>(NZ_C0), WIDE_K_ROWS_PER_REPEAT, broadcast);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline static void ReleasePacket(uint32_t relative, uint32_t count)
    {
        const uint32_t end = relative + GROUP_SIZE;
        if (end >= count || end % (PACKET_GROUPS * GROUP_SIZE) == 0U) {
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(MSA_FLAG_S_READY_REVERSE);
        }
    }
    struct PacketRead {
        const MsaTask& task;
        uint32_t relative, core, member, firstGroup;
    };

    // A full pair is split by tile. For a single tile each lane reads its own row slice.
    template <bool FULL>
    __aicore__ inline void ReadPacket(const PacketRead& read, uint32_t rows = TILE_ROWS, uint32_t rowOffset = 0U,
                                      bool last = true)
    {
        const auto& task = read.task;
        const uint32_t tile = task.sStileBegin + read.relative + read.member;
        const uint32_t valid = FULL ? TILE_COLS : TileKeyRows(task, tile);
        LoadKeyScale(task, tile, valid, keyScaleUb_);
        if (FULL || read.member == 0U) {
            AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(StreamScoreReadyFlag(read.relative));
        }
        const auto offset = GroupAccOffset(read.core, read.firstGroup + read.relative / GROUP_SIZE, read.member);
        if constexpr (FULL) {
            AscendC::DataCopy(raw_, acc_[offset], TILE_ELEMS);
        } else if (tile < nzEnd_) {
            const AscendC::DataCopyParams copy(TILE_COLS / NZ_C0, static_cast<uint16_t>(rows),
                                               static_cast<uint16_t>(task.mActual - rows), 0U);
            AscendC::DataCopy(raw_, acc_[offset + rowOffset * NZ_C0], copy);
        } else {
            const uint32_t columns = MsaAlignUpPow2(valid, MSA_M_ALIGN);
            AscendC::DataCopy(raw_, acc_[offset + rowOffset * columns], rows * columns);
        }
        if (last) {
            ReleasePacket(read.relative, task.sStileEnd - task.sStileBegin);
        }
        AscendC::SetFlag<Event::MTE2_V>(EVENT_ID2);
    }

    __aicore__ inline void ApplyNzKScale(const Floats& scaleInput, const Floats& wideScale, uint32_t rows,
                                         const PacketRead* next = nullptr)
    {
        static_assert((WIDE_K_SCALE_OFFSET + WIDE_K_SCALE_ELEMS) * sizeof(float) <= COMPACT_ELEMS * sizeof(half));
        // Gather compact K scales in the same phase-major order as the Cube output.
        AscendC::Gather(wideScale, scaleInput, copy_.template ReinterpretCast<uint32_t>(), 0U, WIDE_K_SCALE_ELEMS);
        AscendC::PipeBarrier<PIPE_V>();
        if (next != nullptr) {
            // Raw and compact K scale are dead. The current tile continues on float_ and wideScale.
            Sync<Event::V_MTE2>(EVENT_ID2);
            ReadPacket<true>(*next);
        }
        constexpr uint32_t repeatBlocks = FP32_REPEAT / FP32_BLOCK;
        const AscendC::BinaryRepeatParams keyBroadcast(1U, 1U, 1U, repeatBlocks, repeatBlocks, 0U);
        const auto repeats = static_cast<uint8_t>(rows / WIDE_K_ROWS_PER_REPEAT);
        for (uint32_t panel = 0U; panel < TILE_COLS / NZ_C0; ++panel) {
            const uint32_t offset = panel * rows * NZ_C0;
            AscendC::Mul(float_[offset], float_[offset], wideScale[panel * FP32_REPEAT],
                         static_cast<uint64_t>(FP32_REPEAT), repeats, keyBroadcast);
        }
    }

    __aicore__ inline void ProcessNzScores(uint32_t rows, uint32_t tokens, bool positiveQuery, const PacketRead* next)
    {
        auto phaseScale = scaleScratch_.template ReinterpretCast<float>();
        auto scaleInput = keyScaleUb_;
        AscendC::PipeBarrier<PIPE_V>();
        const bool foldedRestore = CastAndCheckKScale(scaleInput, raw_, rows);
        const bool lateQuery = foldedRestore && positiveQuery;
        if (foldedRestore) {
            AscendC::Muls(phaseScale, scaleInput, MsaNativeHalfCopy::RESTORE_SCALE, TILE_COLS);
            scaleInput = phaseScale;
        }
        AscendC::PipeBarrier<PIPE_V>();
        if (!foldedRestore) {
            MsaMultiplyScore<PREFETCH_RAW_ELEMS>(float_, MsaNativeHalfCopy::RESTORE_SCALE, rows * TILE_COLS);
            AscendC::PipeBarrier<PIPE_V>();
        }
        const uint32_t planeElements = rows * BLOCKS_PER_TILE;
        ApplyNzKScale(scaleInput, phaseScale[WIDE_K_SCALE_OFFSET], rows, next);
        AscendC::PipeBarrier<PIPE_V>();
        // Only bounded positive Q preserves K4 max ordering and signed-zero ties.
        if (!lateQuery) {
            for (uint32_t phase = 0U; phase < POOL; ++phase) {
                auto plane = float_[phase * planeElements];
                AscendC::Mul(plane, plane, nzQuery_, planeElements);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
        // Retire phase 0 in place so the full-row pooled result fits in UB.
        auto pooled = rows == TILE_ROWS ? float_ : reduced_;
        AscendC::Max(pooled, float_, float_[planeElements], planeElements);
        AscendC::Max(float_[2U * planeElements], float_[2U * planeElements], float_[3U * planeElements], planeElements);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Max(pooled, pooled, float_[2U * planeElements], planeElements);
        AscendC::PipeBarrier<PIPE_V>();

        constexpr uint32_t c0PerResidue = BLOCKS_PER_TILE / NZ_C0;
        const uint32_t planesStride = rows * NZ_C0;
        if (lateQuery) {
            AscendC::Mul(pooled, pooled, nzQuery_, planeElements);
            AscendC::PipeBarrier<PIPE_V>();
        }
        const uint32_t heads = tiling_->numQHeads;
        ReduceHeads<true>(pooled, NZ_C0, heads, c0PerResidue * tokens);
        const AscendC::UnaryRepeatParams strides(1U, 1U, STORE_COLS / FP32_BLOCK, heads * NZ_C0 / FP32_BLOCK);
        const float norm = Normalization();
        for (uint32_t c0 = 0U; c0 < c0PerResidue; ++c0) {
            AscendC::Muls<float>(staged_[c0 * NZ_C0], pooled[c0 * planesStride], norm, static_cast<uint64_t>(NZ_C0),
                                 static_cast<uint8_t>(tokens), strides);
        }
    }

    __aicore__ inline void RunFastVectorTask(const MsaTask& task, uint32_t core, uint32_t sub, uint32_t firstGroup,
                                             uint32_t laneTokens, uint32_t laneRowOffset)
    {
        const uint32_t count = task.sStileEnd - task.sStileBegin;
        bool positiveQuery = false, prefetched = false;
        uint32_t preparedRows = 0U;
        for (uint32_t relative = 0U; relative < count; relative += GROUP_SIZE) {
            if (laneTokens == 0U) {
                AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(StreamScoreReadyFlag(relative));
                ReleasePacket(relative, count);
                continue;
            }
            const uint32_t firstTile = task.sStileBegin + relative;
            const bool splitPair = prefetched || (task.mActual == TILE_ROWS && firstTile + 1U < nzEnd_);
            const uint32_t tokens = splitPair ? TILE_ROWS / tiling_->numQHeads : laneTokens;
            const uint32_t rows = tokens * tiling_->numQHeads;
            const uint32_t rowOffset = splitPair ? 0U : laneRowOffset;
            const uint32_t outToken = (task.globalRowBase + rowOffset) / tiling_->numQHeads;
            if (preparedRows != rows) {
                PrepareQueryScale(task, rowOffset, rows);
                positiveQuery = CanDelayQScale(rows);
                preparedRows = rows;
            }
            const uint32_t beginMember = splitPair ? sub : 0U;
            const uint32_t endMember = splitPair ? sub + 1U : MsaMinU32(GROUP_SIZE, count - relative);
            for (uint32_t member = beginMember; member < endMember; ++member) {
                const uint32_t tile = firstTile + member;
                const PacketRead read{task, relative, core, member, firstGroup};
                if (!prefetched && splitPair) {
                    ReadPacket<true>(read);
                } else if (!prefetched) {
                    ReadPacket<false>(read, rows, rowOffset, member + 1U == endMember);
                }
                AscendC::WaitFlag<Event::MTE2_V>(EVENT_ID2);
                prefetched = splitPair && firstTile + GROUP_SIZE + 1U < nzEnd_;
                const PacketRead next{task, relative + GROUP_SIZE, core, sub, firstGroup};
                if (splitPair || tile < nzEnd_) {
                    ProcessNzScores(rows, tokens, positiveQuery, prefetched ? &next : nullptr);
                } else {
                    const auto columns = MsaAlignUpPow2(TileKeyRows(task, tile), MSA_M_ALIGN);
                    ApplyScales(rows, columns, raw_, keyScaleUb_);
                    ProcessNdScores(task, tile, rowOffset, rows, columns);
                }
                WriteScores(outToken, tokens, tile * STORE_COLS);
                if (!prefetched) {
                    Sync<Event::V_MTE2>(EVENT_ID2);
                }
            }
        }
    }

    __aicore__ inline void RunVector()
    {
        Resource resource;
        copy_ = resource.ubBuf.template GetBufferByByte<int8_t>(0U);
        if constexpr (FAST_SCORE) {
            InitNzOffsets();
            scaleScratch_ = resource.ubBuf.template GetBufferByByte<half>(SCALE_SCRATCH_OFFSET);
            nzQuery_ = resource.ubBuf.template GetBufferByByte<float>(NZ_QUERY_OFFSET);
            AscendC::Duplicate(ExponentMask(), 0x1p65F, TILE_COLS);
        }
        raw_ = resource.ubBuf.template GetBufferByByte<half>(RAW_OFFSET);
        float_ = resource.ubBuf.template GetBufferByByte<float>(FLOAT_OFFSET);
        keyScaleUb_ = resource.ubBuf.template GetBufferByByte<float>(KEY_SCALE_OFFSET);
        queryScaleUb_ = resource.ubBuf.template GetBufferByByte<float>(Q_SCALE_OFFSET);
        queryBroadcast_ = resource.ubBuf.template GetBufferByByte<float>(BROADCAST_OFFSET);
        reduced_ = resource.ubBuf.template GetBufferByByte<float>(REDUCED_OFFSET);
        masked_ = resource.ubBuf.template GetBufferByByte<float>(MASKED_OFFSET);
        partial_ = resource.ubBuf.template GetBufferByByte<float>(PARTIAL_OFFSET);
        if constexpr (COMPRESSED || (GENERIC_POOL && POOL > 1U)) {
            gatherOffsets_ = resource.ubBuf.template GetBufferByByte<uint32_t>(GATHER_OFFSET);
            constexpr uint32_t groups = TILE_COLS / FP32_BLOCK;
            for (uint32_t block = 0U; block < BLOCKS_PER_TILE; ++block) {
                const uint32_t offset = COMPRESSED ? block / 2U + (block % 2U) * groups : block * FP32_BLOCK;
                gatherOffsets_.SetValue(block, offset * sizeof(float));
            }
            Sync<Event::S_V>(EVENT_ID0);
        }
        staged_ = resource.ubBuf.template GetBufferByByte<float>(STAGED_OFFSET);
        store_ = resource.ubBuf.template GetBufferByByte<float>(STORE_OFFSET);

        const uint32_t sub = AscendC::GetSubBlockIdx();
        const uint32_t core = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
        const uint32_t cores = AscendC::GetBlockNum(), heads = tiling_->numQHeads;
        uint32_t sequence = 0U, group = 0U;
        MsaTask task;
        auto tasks = GetTaskRange(core, cores);
        while (NextTask(tasks, task, cores)) {
            const uint32_t tokens = task.mActual / heads;
            const uint32_t firstSub = MsaCeilDiv(tokens, 2U);
            const uint32_t subTokens = sub == 0U ? firstSub : tokens - firstSub;
            const uint32_t rowOffset = sub * firstSub * heads;
            const uint32_t rows = subTokens * heads;
            const uint32_t outToken = (task.globalRowBase + rowOffset) / heads;
            if constexpr (FAST_SCORE) {
                RunFastVectorTask(task, core, sub, group, subTokens, rowOffset);
                const uint32_t groups = MsaCeilDiv(task.sStileEnd - task.sStileBegin, GROUP_SIZE);
                group += MsaAlignUpPow2(groups, PACKET_GROUPS);
            } else {
                if (task.sStileBegin != task.sStileEnd && queryNeedsCopy_) {
                    if (rows != 0U) {
                        const uint64_t qSrc = static_cast<uint64_t>(task.globalRowBase + rowOffset) * tiling_->headDim;
                        const uint64_t qDst = static_cast<uint64_t>(core) * tiling_->qScratchBytesPerCore +
                                              rowOffset * tiling_->paddedHeadDim;
                        CopyRows(queryScratch_[qDst], query_[qSrc], rows, rows, tiling_->headDim);
                    }
                    AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(MSA_FLAG_K_READY_2);
                }
                if (rows != 0U && task.sStileBegin != task.sStileEnd) {
                    PrepareQueryScale(task, rowOffset, rows);
                }
                // K scratch reuse needs an MTE3 dependency in the direct path.
                const bool canPrefetch = COMPRESSED && rows != 0U && rows <= PREFETCH_ROWS &&
                                         task.sStileEnd - task.sStileBegin >= 2U && !CopyKeyTile(TILE_COLS) &&
                                         !CopyKeyTile(TileKeyRows(task, task.sStileEnd - 1U));
                if (canPrefetch) {
                    RunNdTask<true>(task, sequence, core, sub, rowOffset, rows, outToken, subTokens);
                } else {
                    RunNdTask<false>(task, sequence, core, sub, rowOffset, rows, outToken, subTokens);
                }
            }
            if (task.writeTailFill) {
                FillTail(outToken, subTokens, MsaCeilDiv(task.sStileEnd, STORE_TILES) * STORE_COLS);
            }
        }
        WaitScoreStore();
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    const MsaIndexScoreTilingData* tiling_ = nullptr;
    uint32_t nzEnd_ = 0U;
    bool paged_ = false, queryNeedsCopy_ = false, keyNeedsCopy_ = false, directSmallPage_ = false;
    bool scoreStorePending_ = false;
    MsaTaskScheduler<MSA_BLOCK16_SIZE> scheduler_;
    Bytes query_, key_, keyScratch_, queryScratch_;
    AscendC::GlobalTensor<int32_t> blockTable_;
    AscendC::GlobalTensor<half> acc_;
    AscendC::GlobalTensor<float> queryScale_, keyScale_, score_;
    AscendC::LocalTensor<int8_t> copy_;
    Halves raw_, scaleScratch_;
    Floats float_, nzQuery_, keyScaleUb_, queryScaleUb_, queryBroadcast_, reduced_, masked_, partial_, staged_, store_;
    AscendC::LocalTensor<uint32_t> gatherOffsets_;
};

} // namespace MsaIndexScoreNs

#endif // MSA_INDEX_SCORE_A8C8_BLOCK16_ARCH22_H
