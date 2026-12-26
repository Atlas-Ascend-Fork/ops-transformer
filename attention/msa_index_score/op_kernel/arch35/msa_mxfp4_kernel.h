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
 * \file msa_mxfp4_kernel.h
 * \brief Packed MXFP4 E2M1 x E2M1 with E8M0 group-32 scales on Ascend 950.
 */
#ifndef MSA_MXFP4_KERNEL_H
#define MSA_MXFP4_KERNEL_H

#include "msa_index_score_kernel_arch35.h"

namespace MsaIndexScoreNs {

#if !defined(__DAV_C310_CUBE__) && !defined(__DAV_310R6_CUBE__)
// The gather path reads every page ID. An unsigned maximum rejects both
// negative and out-of-pool IDs with one scalar bound check per request.
__simd_vf__ inline void MaxPrefillPageId(__ubuf__ uint32_t* row, __ubuf__ uint32_t* result, uint32_t valid)
{
    namespace R = AscendC::Reg;
    constexpr uint32_t lanes = MSA_FP32_PER_REPEAT;
    static_assert(MSA_TOPK_TRUNK >= lanes && lanes % MSA_FP32_PER_BLOCK == 0U);
    auto full = R::CreateMask<uint32_t, R::MaskPattern::ALL>();
    R::RegTensor<uint32_t> high;
    R::Duplicate(high, 0U);
    for (uint16_t i = 0U; i < valid / lanes; ++i) {
        R::RegTensor<uint32_t> pages;
        R::LoadAlign(pages, row + i * lanes);
        R::Max(high, high, pages, full);
    }
    // At least one full vector is guaranteed by the prefill history check.
    // Repeating the last vector for aligned lengths leaves the maximum unchanged.
    {
        // The last aligned load may overlap the previous vector.
        const uint32_t align = MSA_FP32_PER_BLOCK;
        const uint32_t start = ((valid + align - 1U) / align) * align - lanes;
        uint32_t count = valid - start;
        auto live = R::UpdateMask<uint32_t>(count);
        R::RegTensor<uint32_t> tail;
        R::LoadAlign(tail, row + start);
        R::Select(tail, tail, high, live);
        R::Max(high, high, tail, full);
    }
    R::RegTensor<uint32_t> reduced;
    R::ReduceMax(reduced, high, full);
    R::StoreAlign(result, reduced, full);
}

__simd_vf__ inline void CheckPrefillPageRun(__ubuf__ int32_t* row, __ubuf__ uint32_t* result, uint32_t valid)
{
    namespace R = AscendC::Reg;
    constexpr uint32_t lanes = MSA_FP32_PER_REPEAT;
    auto full = R::CreateMask<uint32_t, R::MaskPattern::ALL>();
    R::RegTensor<int32_t> first;
    R::RegTensor<uint32_t> mismatch;
    R::RegTensor<uint32_t> one;
    R::LoadAlign<int32_t, R::LoadDist::DIST_BRC_B32>(first, row);
    R::Duplicate(mismatch, 0U);
    R::Duplicate(one, 1U);
    const uint32_t columns = valid;
    for (uint32_t offset = 0U; offset < columns; offset += lanes) {
        auto live = R::UpdateMask<uint32_t>(valid);
        R::RegTensor<int32_t> pages;
        R::RegTensor<int32_t> expected;
        R::MaskReg differs;
        R::LoadAlign(pages, row + offset);
        R::Arange(expected, static_cast<int32_t>(offset));
        R::Add(expected, expected, first, full);
        R::Compare<int32_t, AscendC::CMPMODE::NE>(differs, pages, expected, live);
        R::Select(mismatch, one, mismatch, differs);
    }
    R::RegTensor<uint32_t> reduced;
    R::ReduceMax(reduced, mismatch, full);
    R::StoreAlign(result, reduced, full);
}
#endif

template <bool ENABLE_TOPK = false>
class MsaMxFp4Kernel {
public:
    __aicore__ inline void Init(GM_ADDR query, GM_ADDR key, GM_ADDR blockTable, GM_ADDR queryScale, GM_ADDR keyScale,
                                GM_ADDR actualSeqQlen, GM_ADDR actualSeqKlen, GM_ADDR startLoc, GM_ADDR score,
                                GM_ADDR workspace, const MsaIndexScoreTilingData* __restrict tiling,
                                GM_ADDR sparseIndices = nullptr, GM_ADDR sparseValues = nullptr,
                                GM_ADDR sparseCount = nullptr)
    {
        query_ = query;
        key_ = key;
        blockTable_ = blockTable;
        queryScale_ = queryScale;
        keyScale_ = keyScale;
        actualSeqQlen_ = actualSeqQlen;
        actualSeqKlen_ = actualSeqKlen;
        startLoc_ = startLoc;
        score_ = score;
        workspace_ = workspace;
        tiling_ = tiling;
        sparseIndices_ = sparseIndices;
        sparseValues_ = sparseValues;
        sparseCount_ = sparseCount;
    }

    // Separate block16/block128 tiling keys select the corresponding template instances.
    __aicore__ inline void ProcessFp4()
    {
        if constexpr (ENABLE_TOPK && MSA_A5_USE_C2UB) {
            // Reuse the prefill row-max staging path for large paged workloads with at most one local page.
            if (tiling_->queryLayout == MSA_QUERY_LAYOUT_TND && tiling_->keyLayout == MSA_KEY_LAYOUT_BBND &&
                tiling_->returnChoice == MSA_RETURN_INDICES && tiling_->topk == MSA_TOPK_DEFAULT &&
                tiling_->sparseMode == MSA_SPARSE_MODE_RIGHT_DOWN && tiling_->headDim == MSA_K_TILE &&
                tiling_->pageSize == MSA_BLOCK_SIZE && tiling_->compressFactor == 1U && tiling_->numQHeads == 1U &&
                tiling_->numKvHeads == 1U && tiling_->kvChunks == 1U && tiling_->initBlocks == 0U &&
                (tiling_->localBlocks == 0U || (MSA_PACKED_PREFILL && tiling_->localBlocks == 1U)) &&
                tiling_->totalQ >= static_cast<uint64_t>(tiling_->batch) * MSA_BLOCK_SIZE &&
                tiling_->mxFp4WideN == 0U) {
                if (CanUseWidePrefill()) {
                    Run<false, true, true, false, false, MSA_ROW_TILE_M / 2U>();
                } else {
                    Run<false, false>();
                }
                return;
            }
        }
        if (tiling_->mxFp4WideN != 0U) {
            if constexpr (ENABLE_TOPK && MSA_A5_USE_C2UB) {
                // Retain the original wide score path beyond the encoded column range.
                if ((tiling_->strideOutToken > MSA_MXFP4_RANK_PAGES && CanUseMultiHeadWindow()) ||
                    CanRankCausalDecode()) {
                    Run<false, true, false, false, false, 2U * MSA_M_ALIGN>();
                    return;
                }
            }
            Run<false, true>();
        } else {
            Run<false, false>();
        }
    }

    __aicore__ inline void ProcessWindowTopk()
    {
        if (HasWindowSlots()) {
            Run<false, true, false, false, false, 2U * MSA_M_ALIGN, true>();
            return;
        }
        Run<false, true>();
    }

    __aicore__ inline void ProcessGroupedTopk()
    {
        if (HasGroupedDecodeLengths()) {
            Run<false, true, false, false, true>();
            return;
        }
        Run<false, true>();
    }

    // A single short TND page has no grouping opportunity. Keep its Cube hot path compact.
    __aicore__ inline void ProcessLatency()
    {
        if (tiling_->mxFp4WideN != 0U) {
            Run<false, true, false, true>();
        } else {
            Run<false, false, false, true>();
        }
    }

    __aicore__ inline void ProcessPrefill()
    {
        if (tiling_->mxFp4WideN != 0U) {
            Run<false, true, true>();
        } else {
            Run<false, false, true>();
        }
    }

    __aicore__ inline void ProcessBlock16()
    {
        Run<true, false>();
    }

private:
#if !defined(__DAV_C310_CUBE__) && !defined(__DAV_310R6_CUBE__)
    // Run checks read a rounded vector but only accept pages within the physical pool.
    __aicore__ inline bool QueuePageRun(const AscendC::LocalTensor<int32_t>& table,
                                        const AscendC::LocalTensor<uint32_t>& output,
                                        const AscendC::GlobalTensor<int32_t>& lengths, uint32_t b, uint32_t width)
    {
        constexpr uint32_t lanes = MSA_FP32_PER_REPEAT;
        const int32_t k = lengths.GetValue(b);
        const uint32_t used = k > 0 ? MsaCeilDiv(static_cast<uint32_t>(k), MSA_BLOCK_SIZE) : 0U;
        const int32_t begin = table.GetValue(b * width);
        if (used == 0U || MsaAlignUpPow2(used, lanes) > width || begin < 0 ||
            static_cast<uint64_t>(begin) + used > tiling_->numPages) {
            return false;
        }
        CheckPrefillPageRun(reinterpret_cast<__ubuf__ int32_t*>(table.GetPhyAddr()) + b * width,
                            reinterpret_cast<__ubuf__ uint32_t*>(output.GetPhyAddr()) + b * lanes, used);
        return true;
    }

    __aicore__ inline bool HasCausalStarts(const AscendC::GlobalTensor<int32_t>& prefix,
                                           const AscendC::GlobalTensor<int32_t>& lengths)
    {
        if (startLoc_ == nullptr) {
            return false;
        }
        AscendC::GlobalTensor<int32_t> starts;
        starts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(startLoc_));
        for (uint32_t b = 0U; b < tiling_->batch; ++b) {
            const int64_t queryLength = static_cast<int64_t>(prefix.GetValue(b + 1U)) - prefix.GetValue(b);
            const int64_t history = lengths.GetValue(b) - queryLength;
            if (history < 0 || starts.GetValue(b) != history / MSA_BLOCK_SIZE) {
                return false;
            }
        }
        return true;
    }

    __aicore__ inline bool CheckPackedPages(const AscendC::LocalTensor<int32_t>& table,
                                            const AscendC::LocalTensor<uint32_t>& output,
                                            const AscendC::GlobalTensor<int32_t>& lengths)
    {
        constexpr uint32_t lanes = MSA_FP32_PER_REPEAT;
        const uint32_t width = tiling_->tableWidth;
        AscendC::GlobalTensor<int32_t> prefix;
        prefix.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(actualSeqQlen_));
        const bool gather =
            tiling_->numPages <= static_cast<uint32_t>(INT32_MAX) && MsaCanRankPrefill(tiling_, prefix, lengths);
        // Only the streaming ranker can defer the current-page boost until after row max.
        if (tiling_->localBlocks != 0U && (!gather || !HasCausalStarts(prefix, lengths))) {
            return false;
        }
        bool supported = true;
        for (uint32_t b = 0U; b < tiling_->batch; ++b) {
            auto result = reinterpret_cast<__ubuf__ uint32_t*>(output.GetPhyAddr()) + b * lanes;
            if (gather) {
                const uint32_t used = MsaCeilDiv(static_cast<uint32_t>(lengths.GetValue(b)), MSA_BLOCK_SIZE);
                MaxPrefillPageId(reinterpret_cast<__ubuf__ uint32_t*>(table.GetPhyAddr()) + b * width, result, used);
                continue;
            }
            if (!QueuePageRun(table, output, lengths, b, width)) {
                supported = false;
                break;
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        // Gather reports the maximum unsigned page ID. Run checks report zero on success.
        const uint32_t limit = gather ? static_cast<uint32_t>(tiling_->numPages) : 1U;
        for (uint32_t b = 0U; supported && b < tiling_->batch; ++b) {
            supported = output.GetValue(b * lanes) < limit;
        }
        return supported;
    }

    // Only the gather ranker may validate the page table in multiple slices.
    __aicore__ inline bool CheckGatherSlices(const AscendC::LocalTensor<int32_t>& table,
                                             const AscendC::LocalTensor<uint32_t>& output,
                                             const AscendC::GlobalTensor<int32_t>& lengths,
                                             const AscendC::GlobalTensor<int32_t>& pages, uint32_t capacity)
    {
        AscendC::GlobalTensor<int32_t> prefix;
        prefix.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(actualSeqQlen_));
        if (tiling_->numPages > static_cast<uint32_t>(INT32_MAX) || !MsaCanRankPrefill(tiling_, prefix, lengths) ||
            (tiling_->localBlocks != 0U && !HasCausalStarts(prefix, lengths))) {
            return false;
        }
        constexpr uint32_t lanes = MSA_FP32_PER_REPEAT;
        constexpr AscendC::MutexID sliceMutex = 0;
        const uint32_t width = tiling_->tableWidth;
        for (uint32_t base = 0U; base < tiling_->batch;) {
            const uint32_t count = MsaMinU32(capacity, tiling_->batch - base);
            const uint32_t bytes = count * width * static_cast<uint32_t>(sizeof(int32_t));
            const AscendC::DataCopyExtParams copy{1U, bytes, 0U, 0U, 0U};
            AscendC::Mutex::Lock<PIPE_MTE2>(sliceMutex);
            AscendC::DataCopyPad(table, pages[static_cast<uint64_t>(base) * width], copy,
                                 AscendC::DataCopyPadExtParams<int32_t>{});
            AscendC::Mutex::Unlock<PIPE_MTE2>(sliceMutex);
            AscendC::Mutex::Lock<PIPE_V>(sliceMutex);
            for (uint32_t r = 0U; r < count; ++r) {
                const uint32_t used = MsaCeilDiv(static_cast<uint32_t>(lengths.GetValue(base + r)), MSA_BLOCK_SIZE);
                MaxPrefillPageId(reinterpret_cast<__ubuf__ uint32_t*>(table.GetPhyAddr()) + r * width,
                                 reinterpret_cast<__ubuf__ uint32_t*>(output.GetPhyAddr()) + r * lanes, used);
            }
            AscendC::Mutex::Unlock<PIPE_V>(sliceMutex);
            AscendC::Mutex::Lock<PIPE_S>(sliceMutex);
            bool valid = true;
            for (uint32_t r = 0U; valid && r < count; ++r) {
                valid = output.GetValue(r * lanes) < tiling_->numPages;
            }
            AscendC::Mutex::Unlock<PIPE_S>(sliceMutex);
            if (!valid) {
                return false;
            }
            base += count;
        }
        return true;
    }

    // Preserve the contiguous-page gate for recipes without the packed prefill path.
    __aicore__ inline bool PrefillPagesSupported(const AscendC::LocalTensor<int32_t>& table,
                                                 const AscendC::LocalTensor<uint32_t>& output,
                                                 const AscendC::GlobalTensor<int32_t>& lengths, uint32_t batch,
                                                 uint32_t width)
    {
        constexpr uint32_t lanes = MSA_FP32_PER_REPEAT;
        if constexpr (MSA_PACKED_PREFILL) {
            return CheckPackedPages(table, output, lengths);
        }
        bool contiguous = true;
        for (uint32_t b = 0U; b < batch; ++b) {
            if (!QueuePageRun(table, output, lengths, b, width)) {
                contiguous = false;
                break;
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        if (contiguous) {
            for (uint32_t b = 0U; b < batch; ++b) {
                if (output.GetValue(b * lanes) != 0U) {
                    contiguous = false;
                    break;
                }
            }
        }
        return contiguous;
    }
#endif

    __aicore__ inline bool CanUseWidePrefill()
    {
        // The first 32 bytes are scratch until score execution starts. All cores
        // capture the decision before any kernel can reuse that memory.
        constexpr uint32_t scratchAlign = MSA_FP32_PER_REPEAT;
        constexpr uint32_t scratchWords = MSA_TOPK_LEN_FLOAT_OFF;
        const uint32_t width = tiling_->tableWidth;
        const uint32_t batch = tiling_->batch;
        // Reserve one vector for alignment and one for the shared vote.
        constexpr uint32_t reservedWords = 2U * scratchAlign;
        constexpr uint32_t usableWords = scratchWords - reservedWords;
        if (width == 0U || width % MSA_FP32_PER_BLOCK != 0U || width > usableWords - scratchAlign) {
            return false;
        }
        const uint32_t rowWords = width + scratchAlign;
        const bool sliced = static_cast<uint64_t>(rowWords) * batch > usableWords;
        if (sliced && !MSA_PACKED_PREFILL) {
            return false;
        }
        AscendC::GlobalTensor<int32_t> vote;
        vote.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace_));
#if !defined(__DAV_C310_CUBE__) && !defined(__DAV_310R6_CUBE__)
        if (AscendC::GetBlockIdx() == 0U) {
            Catlass::Arch::Resource<Catlass::Arch::AtlasA5> resource;
            auto table = resource.ubBuf.template GetBufferByByte<int32_t>(0);
            const uint32_t capacity = sliced ? usableWords / rowWords : batch;
            const uint32_t tableWords = capacity * width;
            const uint32_t outputBase = MsaAlignUpPow2(tableWords, scratchAlign);
            auto output = table[outputBase].template ReinterpretCast<uint32_t>();
            auto localVote = table[outputBase + capacity * scratchAlign];
            AscendC::GlobalTensor<int32_t> pages;
            pages.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(blockTable_));
            AscendC::GlobalTensor<int32_t> lengths;
            lengths.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(actualSeqKlen_));
            if (sliced) {
                localVote.SetValue(0U, CheckGatherSlices(table, output, lengths, pages, capacity) ? 1 : 0);
            } else {
                const AscendC::DataCopyExtParams tableCopy{1U, static_cast<uint32_t>(tableWords * sizeof(int32_t)), 0U,
                                                           0U, 0U};
                AscendC::DataCopyPad(table, pages, tableCopy, AscendC::DataCopyPadExtParams<int32_t>{});
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                localVote.SetValue(0U, PrefillPagesSupported(table, output, lengths, batch, width) ? 1 : 0);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::DataCopyPad(vote, localVote, {1, sizeof(int32_t), 0, 0});
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        }
#endif
        AscendC::SyncAll<false>();
        AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                          AscendC::DcciDst::CACHELINE_OUT>(vote);
        const bool supported = vote.GetValue(0U) == 1;
        AscendC::SyncAll<false>();
        return supported;
    }

    // Each request has eight consecutive queries, possibly spanning two pages.
    __aicore__ inline bool HasCausalDecodeShape() const
    {
        constexpr uint32_t rows = 2U * MSA_M_ALIGN;
        constexpr uint32_t tokens = MSA_MXFP4_GROUPED_Q_LEN;
        return tiling_->numQHeads == rows / tokens && tiling_->numKvHeads == 1U && tiling_->headDim == MSA_K_TILE &&
               tiling_->returnChoice == MSA_RETURN_INDICES && tiling_->topk == MSA_TOPK_DEFAULT &&
               tiling_->queryLayout == MSA_QUERY_LAYOUT_TND && tiling_->keyLayout == MSA_KEY_LAYOUT_BBND;
    }

    __aicore__ inline bool CanRankCausalDecode() const
    {
        constexpr uint32_t tokens = MSA_MXFP4_GROUPED_Q_LEN;
        constexpr uint32_t minTablePages = 128U;
        if (tiling_->localBlocks > 1U || !HasCausalDecodeShape() || tiling_->sparseMode != MSA_SPARSE_MODE_RIGHT_DOWN ||
            tiling_->pageSize != MSA_BLOCK_SIZE || tiling_->poolBlockSize != MSA_BLOCK_SIZE ||
            tiling_->totalQ != static_cast<uint64_t>(tiling_->batch) * tokens || tiling_->compressFactor != 1U ||
            tiling_->initBlocks != 0U || tiling_->kvChunks == 0U || tiling_->qMaxSeq != 0U ||
            tiling_->chunkBudget != 0U || tiling_->tableWidth < minTablePages || actualSeqQlen_ == nullptr ||
            actualSeqKlen_ == nullptr || startLoc_ == nullptr) {
            return false;
        }
        return HasValidDecodeWindows();
    }

    __aicore__ inline bool HasValidDecodeWindows() const
    {
        constexpr uint32_t tokens = MSA_MXFP4_GROUPED_Q_LEN;
        if (tiling_->batch >= 2U &&
            static_cast<uint64_t>(tiling_->batch) * tiling_->kvChunks <= AscendC::GetBlockNum()) {
            if (reinterpret_cast<uint64_t>(actualSeqKlen_) % alignof(uint64_t) == 0U) {
                dc_preload(reinterpret_cast<__gm__ uint64_t*>(actualSeqKlen_), 0);
            }
            if (tiling_->localBlocks != 0U && reinterpret_cast<uint64_t>(startLoc_) % alignof(uint64_t) == 0U) {
                dc_preload(reinterpret_cast<__gm__ uint64_t*>(startLoc_), 0);
            }
        }
        AscendC::GlobalTensor<int32_t> prefix;
        AscendC::GlobalTensor<int32_t> lengths;
        AscendC::GlobalTensor<int32_t> starts;
        prefix.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(actualSeqQlen_));
        lengths.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(actualSeqKlen_));
        starts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(startLoc_));
        if (prefix.GetValue(0U) != 0) {
            return false;
        }
        // The first query must see at least TopK pages. The last query must fit both buffers.
        constexpr uint32_t minKv = (MSA_TOPK_DEFAULT - 1U) * MSA_BLOCK_SIZE + tokens;
        // The ranking buffer only stores the active columns of a page-table row.
        const uint32_t cols = MsaMinU32(tiling_->tableWidth, tiling_->strideOutToken);
        const uint32_t maxKv = MsaMinU32(cols, MSA_PREFILL_RANK_COLS) * MSA_BLOCK_SIZE;
        const bool reserveCurrent = tiling_->localBlocks != 0U;
        for (uint32_t b = 0U; b < tiling_->batch; ++b) {
            const uint32_t kv = static_cast<uint32_t>(lengths.GetValue(b));
            const uint32_t end = static_cast<uint32_t>(prefix.GetValue(b + 1U));
            if (end != (b + 1U) * tokens || kv < minKv || kv > maxKv) {
                return false;
            }
            if (reserveCurrent && static_cast<uint32_t>(starts.GetValue(b)) != (kv - tokens) / MSA_BLOCK_SIZE) {
                return false;
            }
        }
        return true;
    }

    // Host handles static dimensions. Device lengths still decide whether each
    // request fits a single query tile. Fallback consumes exactly the same workspace.
    __aicore__ inline bool CanUseMultiHeadWindow() const
    {
        constexpr uint32_t maxRows = 2U * MSA_M_ALIGN;
        const uint32_t heads = tiling_->numQHeads;
        if (heads <= 1U || heads > maxRows / MSA_MXFP4_GROUPED_Q_LEN || tiling_->numKvHeads != 1U ||
            tiling_->headDim != MSA_K_TILE || tiling_->returnChoice != MSA_RETURN_INDICES_VALUES ||
            tiling_->topk != MSA_TOPK_DEFAULT || tiling_->queryLayout != MSA_QUERY_LAYOUT_TND ||
            tiling_->keyLayout != MSA_KEY_LAYOUT_BBND || tiling_->sparseMode != MSA_SPARSE_MODE_DEFAULT ||
            tiling_->pageSize != MSA_BLOCK_SIZE || tiling_->poolBlockSize != MSA_BLOCK_SIZE ||
            tiling_->totalQ != tiling_->batch * MSA_MXFP4_GROUPED_Q_LEN || tiling_->compressFactor != 1U ||
            tiling_->initBlocks != 0U || tiling_->localBlocks != 0U || tiling_->kvChunks != 1U ||
            tiling_->tableWidth < MSA_BLOCK_SIZE || actualSeqQlen_ == nullptr) {
            return false;
        }
        AscendC::GlobalTensor<int32_t> prefix;
        prefix.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(actualSeqQlen_));
        return ValidQueryPrefix(prefix);
    }

    __aicore__ inline bool ValidQueryPrefix(const AscendC::GlobalTensor<int32_t>& prefix) const
    {
        uint32_t begin = static_cast<uint32_t>(prefix.GetValue(0U));
        if (begin != 0U) {
            return false;
        }
        for (uint32_t i = 0; i < tiling_->batch; ++i) {
            const uint32_t end = static_cast<uint32_t>(prefix.GetValue(i + 1U));
            if (end < begin || end - begin > MSA_MXFP4_GROUPED_Q_LEN || end > tiling_->totalQ) {
                return false;
            }
            begin = end;
        }
        return true;
    }

#if defined(__DAV_C310_CUBE__) || defined(__DAV_310R6_CUBE__)
    __aicore__ inline void PrefetchWindowPages() const
    {
        constexpr uint32_t preloadBytes = 256U;
        constexpr uint32_t preloadEntries = preloadBytes / sizeof(int32_t);
        // Bring each first candidate's page ids into the scalar cache while the prefix is validated.
        const uint32_t core = AscendC::GetBlockIdx();
        if (core < tiling_->batch && blockTable_ != nullptr && tiling_->tableWidth >= preloadEntries) {
            const uint32_t cores = AscendC::GetBlockNum();
            const uint32_t rest = tiling_->batch > cores ? tiling_->batch - cores : 0U;
            uint32_t rowId = core;
            uint32_t start = 0U;
            if (rest > 0U && rest <= cores / 2U && tiling_->kvChunks == 1U &&
                tiling_->strideOutToken <= MSA_TOPK_TRUNK / 2U) {
                const auto slice = MsaDivideWindow(core, cores, rest);
                const uint64_t next = static_cast<uint64_t>(core) * tiling_->tableWidth;
                auto* origin = reinterpret_cast<__gm__ int32_t*>(blockTable_) + next;
                if (reinterpret_cast<uint64_t>(origin) % alignof(uint64_t) == 0U) {
                    dc_preload(reinterpret_cast<__gm__ uint64_t*>(origin), 0);
                }
                rowId = cores + slice.request;
                const uint32_t windows = tiling_->tableWidth / MSA_BLOCKS_PER_STILE;
                start = MsaMinU32(slice.part * windows / slice.count * MSA_BLOCKS_PER_STILE,
                                  tiling_->tableWidth - preloadEntries);
            }
            const uint64_t first = static_cast<uint64_t>(rowId) * tiling_->tableWidth + start;
            auto* row = reinterpret_cast<__gm__ int32_t*>(blockTable_) + first;
            if (reinterpret_cast<uint64_t>(row) % alignof(uint64_t) == 0U) {
                dc_preload(reinterpret_cast<__gm__ uint64_t*>(row), 0);
            }
        }
    }
#endif

    __aicore__ inline bool HasWindowSlots() const
    {
        if (tiling_->maxBlocksPerBatch > tiling_->strideOutToken || tiling_->strideOutToken > MSA_MXFP4_RANK_PAGES) {
            return false;
        }
        if (actualSeqQlen_ == nullptr) {
            return false;
        }
        if (tiling_->batch >= 2U && actualSeqKlen_ != nullptr &&
            reinterpret_cast<uint64_t>(actualSeqKlen_) % alignof(uint64_t) == 0U) {
            dc_preload(reinterpret_cast<__gm__ uint64_t*>(actualSeqKlen_), 0);
        }
#if defined(__DAV_C310_CUBE__) || defined(__DAV_310R6_CUBE__)
        PrefetchWindowPages();
#endif
        AscendC::GlobalTensor<int32_t> prefix;
        prefix.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(actualSeqQlen_));
        // Two prefix entries per load when the complete slots are aligned.
        // Partial or nonuniform slots still need the full monotonicity check below.
        if (reinterpret_cast<uint64_t>(actualSeqQlen_) % alignof(uint64_t) == 0U) {
            const auto pair = prefix.ReinterpretCast<uint64_t>();
            constexpr uint32_t step = MSA_MXFP4_GROUPED_Q_LEN;
            constexpr uint32_t bits = 32U;
            const uint32_t batch = tiling_->batch;
            uint64_t diff = 0U;
            for (uint32_t i = 0U; i < batch; i += 2U) {
                const uint64_t low = i * step;
                diff |= pair.GetValue(i / 2U) ^ (low | ((low + step) << bits));
            }
            if (batch % 2U == 0U) {
                diff |= static_cast<uint32_t>(prefix.GetValue(batch)) ^ tiling_->totalQ;
            }
            if (diff == 0U) {
                return true;
            }
        }
        return ValidQueryPrefix(prefix);
    }

    __aicore__ inline bool HasGroupedDecodeLengths() const
    {
        AscendC::GlobalTensor<int32_t> qPrefix;
        AscendC::GlobalTensor<int32_t> kLengths;
        qPrefix.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(actualSeqQlen_));
        kLengths.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(actualSeqKlen_));
        if (qPrefix.GetValue(0U) != 0) {
            return false;
        }
        for (uint32_t b = 0U; b < tiling_->batch; ++b) {
            const int32_t expectedPrefix = static_cast<int32_t>((b + 1U) * MSA_MXFP4_GROUPED_Q_LEN);
            if (qPrefix.GetValue(b + 1U) != expectedPrefix || kLengths.GetValue(b) < MSA_MXFP4_GROUPED_MIN_KV_LEN) {
                return false;
            }
        }
        return true;
    }

    template <bool BLOCK16, bool WIDE_N, bool FUSED = false, bool LATENCY_TND = false, bool GROUPED_PAGES = false,
              uint32_t TILE_ROWS = MSA_ROW_TILE_M, bool WINDOW_RANK = false>
    __aicore__ inline void Run()
    {
        MsaIndexScoreKernel<fp8_e4m3fn_t, false, BLOCK16, (MSA_A5_USE_C2UB != 0), true, WIDE_N, ENABLE_TOPK, FUSED,
                            LATENCY_TND, false, false, GROUPED_PAGES, false, TILE_ROWS, WINDOW_RANK>
            op;
        op.InitMx(query_, key_, queryScale_, keyScale_, blockTable_, actualSeqQlen_, actualSeqKlen_, startLoc_, score_,
                  workspace_, tiling_, sparseIndices_, sparseValues_, sparseCount_);
        op.Process();
    }

    const MsaIndexScoreTilingData* __restrict tiling_ = nullptr;
    GM_ADDR query_ = nullptr;
    GM_ADDR key_ = nullptr;
    GM_ADDR blockTable_ = nullptr;
    GM_ADDR queryScale_ = nullptr;
    GM_ADDR keyScale_ = nullptr;
    GM_ADDR actualSeqQlen_ = nullptr;
    GM_ADDR actualSeqKlen_ = nullptr;
    GM_ADDR startLoc_ = nullptr;
    GM_ADDR score_ = nullptr;
    GM_ADDR workspace_ = nullptr;
    GM_ADDR sparseIndices_ = nullptr;
    GM_ADDR sparseValues_ = nullptr;
    GM_ADDR sparseCount_ = nullptr;
};

} // namespace MsaIndexScoreNs
#endif // MSA_MXFP4_KERNEL_H
