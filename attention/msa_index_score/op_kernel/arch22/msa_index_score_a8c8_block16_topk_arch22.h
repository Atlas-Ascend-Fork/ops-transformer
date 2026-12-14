/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MSA_INDEX_SCORE_A8C8_BLOCK16_TOPK_ARCH22_H
#define MSA_INDEX_SCORE_A8C8_BLOCK16_TOPK_ARCH22_H

#include "../catlass/arch/msa_resource.hpp"
#include "../msa_index_score_common.h"
#include "msa_topk_compact_arch22.h"

namespace MsaIndexScoreNs {

class MsaA8c8Block16Topk {
    static constexpr uint32_t MAX_K = MSA_BLOCK16_TOPK;
    static constexpr uint32_t SORT_WINDOW = MSA_TOPK_SORT_CHUNK;
    using Arch = Catlass::Arch::AtlasA2;
    static constexpr uint32_t SELECT_RESERVE = 8U * 1024U;
    static constexpr uint32_t FIXED_BYTES = (11U * MAX_K + 5U * SORT_WINDOW) * sizeof(float) + 256U + SORT_WINDOW / 8U;
    // Four FP32 arrays grow together. Round down to whole K-sized groups so
    // every chunk can be padded to MAX_K without touching the next UB allocation.
    static constexpr uint32_t WINDOW =
        (Arch::UB_SIZE - SELECT_RESERVE - FIXED_BYTES) / (4U * sizeof(float) * MAX_K) * MAX_K;
    static constexpr uint32_t MERGE_OUT = 2U * MAX_K;
    static constexpr float PADDING_KEY = MSA_FILL_VALUE;
    static constexpr float FORCED_KEY = -MSA_FILL_VALUE;
    static constexpr uint32_t ABS_MASK = 0x7fffffffU;
    static constexpr uint32_t SIGN_MASK = 0x80000000U;
    static constexpr uint32_t INF_BITS = 0x7f800000U;
    static constexpr uint32_t MIN_NORMAL_BITS = 0x00800000U;
    using Resource = Catlass::Arch::Resource<Arch>;

public:
    __aicore__ inline void Run(const MsaIndexScoreTilingData* tiling, GM_ADDR score, GM_ADDR sparseIndices,
                               GM_ADDR sparseValues, GM_ADDR sparseCount, GM_ADDR actualSeqQlen, GM_ADDR actualSeqKlen)
    {
        if (tiling->totalQ == 0U) {
            return;
        }
        Resource resource;
        InitBuffers(resource);
        k_ = tiling->topk;
        kSpan_ = MsaAlignUpPow2(k_, MSA_FP32_PER_REPEAT);
        seedSpan_ = MsaAlignUpPow2(k_, MSA_TOPK_SORT32_LEN);

        const bool paged = MsaIsPaKeyLayout(tiling->keyLayout);
        const uint32_t stride = tiling->scoreBlockStride;
        uint32_t cap = MsaMinU32(tiling->maxBlocksPerBatch, stride);
        if (paged) {
            const uint64_t pagedCap = static_cast<uint64_t>(tiling->tableWidth) *
                                      (tiling->pageSize / (MSA_BLOCK16_SIZE / tiling->compressFactor));
            cap = pagedCap < cap ? static_cast<uint32_t>(pagedCap) : cap;
        }
        if (score == nullptr) {
            cap = MsaMinU32(cap, k_);
        } else {
            gScore_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(score));
        }
        writeValues_ = tiling->returnChoice == MSA_RETURN_INDICES_VALUES && score != nullptr;
        if (writeValues_) {
            gValues_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sparseValues));
        }
        gIds_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sparseIndices));
        gCount_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sparseCount));
        if (cap > k_) {
            AscendC::CreateVecIndex(iota_, 0, MsaAlignUpPow2(MsaMinU32(cap, WINDOW), MSA_FP32_PER_REPEAT));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(lanes_, iota_, AscendC::RoundMode::CAST_RINT, kSpan_);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::GlobalTensor<int32_t> qLengths, kLengths;
        qLengths.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(actualSeqQlen));
        kLengths.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(actualSeqKlen));

        const uint32_t workers = AscendC::GetBlockNum() * MSA_AIV_PER_AIC;
        const uint32_t worker = AscendC::GetBlockIdx();
        int64_t qBegin = 0;
        int64_t qEnd = 0;
        int64_t kv = 0;
        uint32_t batch = 0;
        for (uint64_t row = worker; row < tiling->totalQ; row += workers) {
            const uint32_t previousBatch = batch;
            while (batch < tiling->batch && static_cast<int64_t>(row) >= qEnd) {
                qBegin = batch == 0U ? qLengths.GetValue(0U) : qEnd;
                qEnd = qLengths.GetValue(batch + 1U);
                ++batch;
            }
            uint32_t visible = 0U;
            if (static_cast<int64_t>(row) >= qBegin && static_cast<int64_t>(row) < qEnd) {
                if (batch != previousBatch) {
                    kv = kLengths.GetValue(batch - 1U);
                    if (!paged) {
                        kv = static_cast<int64_t>(kLengths.GetValue(batch)) - kv;
                    }
                }
                int64_t visibleTokens = kv;
                if (tiling->sparseMode == MSA_SPARSE_MODE_RIGHT_DOWN) {
                    visibleTokens = kv - (qEnd - static_cast<int64_t>(row)) + 1;
                }
                if (visibleTokens > 0) {
                    const uint32_t blocks =
                        static_cast<uint32_t>((visibleTokens + MSA_BLOCK16_SIZE - 1) / MSA_BLOCK16_SIZE);
                    visible = MsaMinU32(blocks, cap);
                }
            }
            ProcessRow(row, stride, visible, tiling->initBlocks, tiling->localBlocks);
        }
    }

private:
    template <typename T>
    __aicore__ inline static AscendC::LocalTensor<T> Reserve(Resource& resource, uint32_t& byte, uint32_t elements)
    {
        auto tensor = resource.ubBuf.template GetBufferByByte<T>(byte);
        byte += elements * sizeof(T);
        return tensor;
    }

    __aicore__ inline void InitBuffers(Resource& resource)
    {
        // DAV_2201 Select reserves the final 8 KiB of UB. Allocation bases are 256-byte aligned.
        static_assert(4U * WINDOW * sizeof(float) + FIXED_BYTES <= Arch::UB_SIZE - SELECT_RESERVE);
        static_assert(WINDOW >= SORT_WINDOW && WINDOW / MSA_FP32_PER_REPEAT <= 255U);
        static_assert(WINDOW / 8U <= 2U * SORT_WINDOW * sizeof(float));
        uint32_t byte = 0U;
        scores_ = Reserve<float>(resource, byte, WINDOW);
        windowKeys_ = Reserve<float>(resource, byte, WINDOW);
        iota_ = Reserve<int32_t>(resource, byte, WINDOW);
        wideMatches_ = Reserve<uint32_t>(resource, byte, WINDOW + MAX_K);
        ids_ = Reserve<int32_t>(resource, byte, MERGE_OUT + MAX_K);
        keys_ = Reserve<float>(resource, byte, MERGE_OUT + MAX_K);
        values_ = Reserve<float>(resource, byte, MERGE_OUT + MAX_K);
        lanes_ = Reserve<float>(resource, byte, MAX_K);
        count_ = Reserve<int32_t>(resource, byte, 256U / sizeof(int32_t));
        sortKeys_ = Reserve<float>(resource, byte, SORT_WINDOW);
        sortOutput_ = Reserve<float>(resource, byte, 2U * SORT_WINDOW);
        sortScratch_ = Reserve<float>(resource, byte, 2U * SORT_WINDOW);
        compareMask_ = Reserve<uint8_t>(resource, byte, SORT_WINDOW / 8U);
    }

    template <typename T>
    __aicore__ inline void FillTail(const AscendC::LocalTensor<T>& dst, T value, uint32_t used, uint32_t aligned)
    {
        const uint32_t tail = used % MSA_FP32_PER_REPEAT;
        if (tail != 0U) {
            uint64_t mask[MSA_VEC_MASK_WORDS]{UINT64_MAX << tail, 0U};
            AscendC::Duplicate(dst[used - tail], value, mask, 1U, 1U, 0U);
            used += MSA_FP32_PER_REPEAT - tail;
        }
        if (used < aligned) {
            AscendC::Duplicate(dst[used], value, aligned - used);
        }
    }

    __aicore__ inline void ForceRange(uint32_t begin, uint32_t end)
    {
        while (begin < end) {
            const uint32_t base = begin / MSA_FP32_PER_REPEAT * MSA_FP32_PER_REPEAT;
            const uint32_t first = begin - base;
            const uint32_t last = MsaMinU32(end - base, MSA_FP32_PER_REPEAT);
            // last is in [1, 64], so neither mask shift can reach 64.
            uint64_t mask[MSA_VEC_MASK_WORDS]{(UINT64_MAX << first) & (UINT64_MAX >> (MSA_FP32_PER_REPEAT - last)), 0U};
            AscendC::Duplicate(windowKeys_[base], FORCED_KEY, mask, 1U, 1U, 0U);
            begin = base + last;
        }
    }

    __aicore__ inline void PrepareWindowKeys(uint32_t start, uint32_t count, uint32_t initEnd, uint32_t localBegin)
    {
        const uint32_t aligned = MsaAlignUpPow2(count, MSA_FP32_PER_REPEAT);
        MsaTopkFence<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        FillTail(scores_, PADDING_KEY, count, aligned);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t off = 0U; off < aligned; off += SORT_WINDOW) {
            const uint32_t n = MsaMinU32(aligned - off, SORT_WINDOW);
            auto src = scores_[off];
            auto dst = windowKeys_[off];
            AscendC::CompareScalar(compareMask_, src, PADDING_KEY, AscendC::CMPMODE::GE, n);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Select(dst, compareMask_, src, PADDING_KEY, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, n);
            AscendC::PipeBarrier<PIPE_V>();
        }
        // The lower-bound Select has replaced NaNs. Clamp +inf in one pass over the window.
        AscendC::Mins(windowKeys_, windowKeys_, FORCED_KEY, aligned);
        AscendC::PipeBarrier<PIPE_V>();
        if (start < initEnd) {
            ForceRange(0U, MsaMinU32(count, initEnd - start));
        }
        ForceRange(localBegin > start ? localBegin - start : 0U, count);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline float Threshold(const AscendC::LocalTensor<float>& keys, uint32_t aligned)
    {
        MsaTopkSort(sortOutput_, keys, iota_.template ReinterpretCast<uint32_t>(), sortScratch_, aligned);
        MsaTopkFence<AscendC::HardEvent::V_S>(EVENT_ID1);
        const float threshold = sortOutput_.GetValue(2U * (k_ - 1U));
        MsaTopkFence<AscendC::HardEvent::S_V>(EVENT_ID1);
        return threshold;
    }

    __aicore__ inline void ExtractSeeds(const AscendC::LocalTensor<float>& dst)
    {
        AscendC::Extract(dst, sortScratch_.template ReinterpretCast<uint32_t>(), sortOutput_,
                         seedSpan_ / MSA_TOPK_SORT32_LEN);
    }

    __aicore__ inline float FindWindowThreshold(uint32_t count)
    {
        const uint32_t headAligned = MsaAlignUpPow2(MsaMinU32(count, SORT_WINDOW), MSA_FP32_PER_REPEAT);
        const float head = Threshold(windowKeys_, headAligned);
        if (count <= SORT_WINDOW) {
            return head;
        }
        auto seeds = wideMatches_.template ReinterpretCast<float>();
        auto tail = windowKeys_[SORT_WINDOW];
        const uint32_t tailAligned = MsaAlignUpPow2(count - SORT_WINDOW, MSA_FP32_PER_REPEAT);
        const uint32_t above =
            MsaTopkCompact(seeds[seedSpan_], tail, tail, sortScratch_.template ReinterpretCast<uint8_t>(), tailAligned,
                           head, AscendC::CMPMODE::GT);
        if (above == 0U) {
            return head;
        }
        ExtractSeeds(seeds);
        uint32_t used = seedSpan_ + above;
        if (used > SORT_WINDOW) {
            // Keep at most a rounded K candidates from each chunk when the combined tail does not fit Sort32.
            AscendC::PipeBarrier<PIPE_V>();
            used = seedSpan_;
            for (uint32_t off = SORT_WINDOW; off < count; off += SORT_WINDOW) {
                const uint32_t aligned = MsaAlignUpPow2(MsaMinU32(count - off, SORT_WINDOW), MSA_FP32_PER_REPEAT);
                const uint32_t sortCount = aligned < kSpan_ ? kSpan_ : aligned;
                if (sortCount > aligned) {
                    AscendC::Duplicate(windowKeys_[off + aligned], PADDING_KEY, sortCount - aligned);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                Threshold(windowKeys_[off], sortCount);
                ExtractSeeds(seeds[used]);
                AscendC::PipeBarrier<PIPE_V>();
                used += seedSpan_;
            }
        }
        const uint32_t aligned = MsaAlignUpPow2(used, MSA_FP32_PER_REPEAT);
        FillTail(seeds, PADDING_KEY, used, aligned);
        AscendC::PipeBarrier<PIPE_V>();
        return Threshold(seeds, aligned);
    }

    __aicore__ inline bool GatherPositions(const AscendC::LocalTensor<uint32_t>& dst,
                                           const AscendC::LocalTensor<float>& keys, uint32_t count, float threshold)
    {
        const uint32_t aligned = MsaAlignUpPow2(count, MSA_FP32_PER_REPEAT);
        auto indexes = iota_.template ReinterpretCast<uint32_t>();
        auto mask = sortScratch_.template ReinterpretCast<uint8_t>();
        const uint32_t greater =
            MsaTopkCompact(wideMatches_, indexes, keys, mask, aligned, threshold, AscendC::CMPMODE::GT);
        if (greater >= k_) {
            return false;
        }
        const uint32_t equal =
            MsaTopkCompact(wideMatches_[MAX_K], indexes, keys, mask, aligned, threshold, AscendC::CMPMODE::EQ);
        if (equal < k_ - greater) {
            return false;
        }
        greaterCount_ = greater;
        const auto gt = static_cast<int32_t>(greater);
        AscendC::CompareScalar(compareMask_, lanes_, static_cast<float>(gt), AscendC::CMPMODE::LT, kSpan_);
        AscendC::Adds(sortScratch_, lanes_, static_cast<float>(static_cast<int32_t>(MAX_K) - gt), kSpan_);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Select(sortOutput_, compareMask_, lanes_, sortScratch_, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
                        kSpan_);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(sortScratch_.template ReinterpretCast<int32_t>(), sortOutput_, AscendC::RoundMode::CAST_RINT,
                      kSpan_);
        AscendC::PipeBarrier<PIPE_V>();
        auto offsets = sortKeys_.template ReinterpretCast<uint32_t>();
        AscendC::ShiftLeft(offsets, sortScratch_.template ReinterpretCast<uint32_t>(), 2U, kSpan_);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Gather(dst, wideMatches_, offsets, 0U, k_);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ShiftLeft(offsets, dst, 2U, k_);
        AscendC::PipeBarrier<PIPE_V>();
        return true;
    }

    __aicore__ inline bool RequiresExactCutoff()
    {
        const uint32_t bits = sortOutput_.template ReinterpretCast<uint32_t>().GetValue(2U * (k_ - 1U)) & ABS_MASK;
        return bits < MIN_NORMAL_BITS || bits >= INF_BITS - 1U;
    }

    __aicore__ inline uint32_t ExactRank(uint32_t bits, uint32_t id, uint32_t initEnd, uint32_t localBegin)
    {
        if (id < initEnd || id >= localBegin) {
            return UINT32_MAX;
        }
        // Equal zeros share a rank. Keep the original bits for sparse values.
        if ((bits & ABS_MASK) == 0U) {
            return SIGN_MASK;
        }
        if ((bits & ABS_MASK) > INF_BITS) {
            bits = SIGN_MASK | INF_BITS;
        }
        return bits ^ ((bits & SIGN_MASK) != 0U ? UINT32_MAX : SIGN_MASK);
    }

    template <bool Merged>
    __aicore__ inline uint32_t RankAt(uint32_t i, uint32_t start, uint32_t initEnd, uint32_t localBegin)
    {
        const uint32_t src = Merged && i >= k_ ? i + kSpan_ - k_ : i;
        const uint32_t id = Merged ? static_cast<uint32_t>(ids_.GetValue(src)) : start + src;
        const auto raw = (Merged ? values_ : scores_).template ReinterpretCast<uint32_t>();
        return ExactRank(raw.GetValue(src), id, initEnd, localBegin);
    }

    template <bool Merged>
    __aicore__ inline void CollectExact(uint32_t start, uint32_t count, uint32_t dst, uint32_t initEnd,
                                        uint32_t localBegin)
    {
        // Use exact ranking for zero, subnormal and sentinel cutoffs. Preserve the priority of
        // forced IDs and break ties in block order.
        MsaTopkFence<AscendC::HardEvent::V_S>(EVENT_ID1);
        auto histogram = sortScratch_.template ReinterpretCast<uint32_t>();
        uint32_t prefix = 0U;
        uint32_t mask = 0U;
        uint32_t wanted = k_;
        for (int32_t shift = 24; shift >= 0; shift -= 8) {
            for (uint32_t bucket = 0U; bucket < 256U; ++bucket) {
                histogram.SetValue(bucket, 0U);
            }
            for (uint32_t i = 0U; i < count; ++i) {
                const uint32_t rank = RankAt<Merged>(i, start, initEnd, localBegin);
                if ((rank & mask) == prefix) {
                    const uint32_t bucket = (rank >> shift) & 0xffU;
                    histogram.SetValue(bucket, histogram.GetValue(bucket) + 1U);
                }
            }
            uint32_t bucket = 255U;
            while (histogram.GetValue(bucket) < wanted) {
                wanted -= histogram.GetValue(bucket);
                --bucket;
            }
            prefix |= bucket << shift;
            mask |= 0xffU << shift;
        }
        auto out = values_.template ReinterpretCast<uint32_t>();
        auto raw = (Merged ? values_ : scores_).template ReinterpretCast<uint32_t>();
        uint32_t kept = 0U;
        for (uint32_t equal = 0U; equal < 2U; ++equal) {
            if (equal != 0U) {
                greaterCount_ = kept;
            }
            for (uint32_t i = 0U; i < count && kept < k_; ++i) {
                const uint32_t rank = RankAt<Merged>(i, start, initEnd, localBegin);
                if ((equal == 0U && rank > prefix) || (equal != 0U && rank == prefix)) {
                    const uint32_t src = Merged && i >= k_ ? i + kSpan_ - k_ : i;
                    ids_.SetValue(dst + kept, Merged ? ids_.GetValue(src) : static_cast<int32_t>(start + src));
                    keys_.SetValue(dst + kept, Merged ? keys_.GetValue(src) : windowKeys_.GetValue(src));
                    out.SetValue(dst + kept, raw.GetValue(src));
                    ++kept;
                }
            }
        }
        MsaTopkFence<AscendC::HardEvent::S_V>(EVENT_ID1);
    }

    __aicore__ inline uint32_t SelectWindow(uint64_t row, uint32_t start, uint32_t count, uint32_t dst,
                                            uint32_t initEnd, uint32_t localBegin, bool retainKeys)
    {
        // The final aligned read stays inside the padded score row.
        AscendC::DataCopy(scores_, gScore_[row + start], MsaAlignUpPow2(count, MSA_FP32_PER_BLOCK));
        PrepareWindowKeys(start, count, initEnd, localBegin);
        if (count <= k_) {
            AscendC::Adds(ids_[dst], iota_, static_cast<int32_t>(start), count);
            AscendC::DataCopy(keys_[dst], windowKeys_, MsaAlignUpPow2(count, MSA_FP32_PER_BLOCK));
            AscendC::DataCopy(values_[dst], scores_, MsaAlignUpPow2(count, MSA_FP32_PER_BLOCK));
            return count;
        }
        const float threshold = FindWindowThreshold(count);
        if (RequiresExactCutoff() ||
            !GatherPositions(ids_[dst].template ReinterpretCast<uint32_t>(), windowKeys_, count, threshold)) {
            CollectExact<false>(start, count, dst, initEnd, localBegin);
            return k_;
        }
        auto offsets = sortKeys_.template ReinterpretCast<uint32_t>();
        if (retainKeys) {
            AscendC::Gather(keys_[dst], windowKeys_, offsets, 0U, k_);
        }
        if (retainKeys || writeValues_) {
            AscendC::Gather(values_[dst], scores_, offsets, 0U, k_);
        }
        if (start != 0U) {
            AscendC::Adds(ids_[dst], ids_[dst], static_cast<int32_t>(start), k_);
        }
        return k_;
    }

    __aicore__ inline void Merge(uint32_t rightCount, uint32_t initEnd, uint32_t localBegin, bool lastWindow)
    {
        const uint32_t count = kSpan_ + rightCount;
        const uint32_t aligned = MsaAlignUpPow2(count, MSA_FP32_PER_REPEAT);
        // The short right window may have copied aligned lanes into the padding.
        AscendC::PipeBarrier<PIPE_V>();
        FillTail(keys_, PADDING_KEY, k_, kSpan_);
        FillTail(keys_, PADDING_KEY, count, aligned);
        AscendC::PipeBarrier<PIPE_V>();
        const float threshold = Threshold(keys_, aligned);
        if (RequiresExactCutoff() ||
            !GatherPositions(windowKeys_.template ReinterpretCast<uint32_t>(), keys_, count, threshold)) {
            CollectExact<true>(0U, k_ + rightCount, MERGE_OUT, initEnd, localBegin);
        } else {
            auto offsets = sortKeys_.template ReinterpretCast<uint32_t>();
            AscendC::Gather(ids_[MERGE_OUT], ids_, offsets, 0U, k_);
            if (!lastWindow) {
                AscendC::Gather(keys_[MERGE_OUT], keys_, offsets, 0U, k_);
            }
            if (!lastWindow || writeValues_) {
                AscendC::Gather(values_[MERGE_OUT], values_, offsets, 0U, k_);
            }
        }
        // Only intermediate merges feed another window. Write the final result directly from MERGE_OUT.
        if (lastWindow) {
            return;
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::DataCopy(ids_, ids_[MERGE_OUT], kSpan_);
        AscendC::DataCopy(keys_, keys_[MERGE_OUT], kSpan_);
        AscendC::DataCopy(values_, values_[MERGE_OUT], kSpan_);
    }

    __aicore__ inline void MoveMaxIdToLast(uint32_t offset)
    {
        MsaTopkFence<AscendC::HardEvent::V_S>(EVENT_ID1);
        // Stable GT and EQ compaction preserves ascending IDs within each partition.
        // A merge can only raise the cutoff, so an old EQ never enters the new GT.
        const uint32_t last = offset + k_ - 1U;
        if (greaterCount_ == 0U) {
            return;
        }
        const uint32_t maxPos = offset + greaterCount_ - 1U;
        const int32_t maxId = ids_.GetValue(maxPos);
        if (maxId > ids_.GetValue(last)) {
            ids_.SetValue(maxPos, ids_.GetValue(last));
            ids_.SetValue(last, maxId);
            if (writeValues_) {
                const auto bits = values_.template ReinterpretCast<uint32_t>();
                const uint32_t value = bits.GetValue(maxPos);
                bits.SetValue(maxPos, bits.GetValue(last));
                bits.SetValue(last, value);
            }
        }
    }

    __aicore__ inline void ProcessRow(uint64_t row, uint32_t stride, uint32_t visible, uint32_t initBlocks,
                                      uint32_t localBlocks)
    {
        const uint64_t scoreRow = row * stride;
        const uint32_t selected = MsaMinU32(visible, k_);
        const uint32_t output = visible > WINDOW ? MERGE_OUT : 0U;
        if (visible <= k_) {
            if (visible != 0U) {
                // The partial CreateVecIndex form misses lanes around the 64-element boundary.
                AscendC::CreateVecIndex(ids_, 0, kSpan_);
                AscendC::PipeBarrier<PIPE_V>();
            }
            FillTail(ids_, -1, visible, kSpan_);
            if (writeValues_) {
                if (visible != 0U) {
                    AscendC::DataCopy(values_, gScore_[scoreRow], MsaAlignUpPow2(visible, MSA_FP32_PER_BLOCK));
                    MsaTopkFence<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                }
                FillTail(values_, -__builtin_inff(), visible, kSpan_);
            }
        } else {
            const uint32_t localBegin = visible - MsaMinU32(localBlocks, visible);
            const uint32_t initEnd = MsaMinU32(initBlocks, localBegin);
            SelectWindow(scoreRow, 0U, MsaMinU32(visible, WINDOW), 0U, initEnd, localBegin, visible > WINDOW);
            for (uint32_t start = WINDOW; start < visible; start += WINDOW) {
                const uint32_t count = MsaMinU32(visible - start, WINDOW);
                // Finish reading scores_ before the next window overwrites it.
                MsaTopkFence<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                const uint32_t rightCount = SelectWindow(scoreRow, start, count, kSpan_, initEnd, localBegin, true);
                Merge(rightCount, initEnd, localBegin, start + count == visible);
            }
            MoveMaxIdToLast(output);
        }
        count_.SetValue(0, static_cast<int32_t>(selected));
        MsaTopkFence<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        MsaTopkFence<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        const AscendC::DataCopyExtParams copy{1U, k_ * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
        AscendC::DataCopyPad(gIds_[row * k_], ids_[output], copy);
        if (writeValues_) {
            AscendC::DataCopyPad(gValues_[row * k_], values_[output], copy);
        }
        const AscendC::DataCopyExtParams countCopy{1U, sizeof(int32_t), 0U, 0U, 0U};
        AscendC::DataCopyPad(gCount_[row], count_, countCopy);
        // The next row reuses the same IDs, values and count buffers.
        MsaTopkFence<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    }

    uint32_t k_ = 0U;
    uint32_t greaterCount_ = 0U;
    uint32_t kSpan_ = 0U;
    uint32_t seedSpan_ = 0U;
    bool writeValues_ = false;
    AscendC::GlobalTensor<float> gScore_, gValues_;
    AscendC::GlobalTensor<int32_t> gIds_, gCount_;
    AscendC::LocalTensor<int32_t> ids_, count_, iota_;
    AscendC::LocalTensor<float> scores_, keys_, values_, sortKeys_, sortOutput_, sortScratch_, windowKeys_, lanes_;
    AscendC::LocalTensor<uint8_t> compareMask_;
    AscendC::LocalTensor<uint32_t> wideMatches_;
};

} // namespace MsaIndexScoreNs

#endif // MSA_INDEX_SCORE_A8C8_BLOCK16_TOPK_ARCH22_H
