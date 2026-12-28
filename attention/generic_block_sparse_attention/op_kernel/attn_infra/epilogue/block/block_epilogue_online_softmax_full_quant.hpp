/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef BLOCK_EPILOGUE_ONLINE_SOFTMAX_FULL_QUANT_HPP
#define BLOCK_EPILOGUE_ONLINE_SOFTMAX_FULL_QUANT_HPP

#include "block_epilogue_full_quant.hpp"

namespace GbsaKernelArch22::Int8 {

template <class ElementO, bool singleRowTile, bool compactUb, bool fullPage>
struct GbsaFullQuantVectorArch22<ElementO, singleRowTile, compactUb, fullPage>::EpilogueOnlineSoftmax {
    static constexpr uint32_t ROW_ELEMENTS = BATCH_ROWS * FullQuantLayout::KV_TILE;
    static constexpr uint32_t Q_BROADCAST = BufferLayout::END;
    static_assert(Q_BROADCAST + FullQuantLayout::MAX_VECTOR_ROWS * 32U <= 192U * FullQuantLayout::KIB);

    GbsaFullQuantVectorArch22& state;

    static constexpr uint32_t K_CACHE_BASE = 64U * FullQuantLayout::KIB;
    static constexpr uint32_t K_CACHE_ELEMENTS = 128U * FullQuantLayout::KIB / sizeof(float);
    static constexpr uint32_t CACHE_REPEAT_MAP = CompactUbLayout::END + FullQuantLayout::VECTOR_ROWS * 32U;
    static constexpr uint32_t CACHE_INNER_OFFSETS = CACHE_REPEAT_MAP + FullQuantLayout::KV_TILE * sizeof(uint32_t);
    static constexpr uint32_t CACHE_INPUT_INDICES = CACHE_INNER_OFFSETS + 128U * sizeof(uint32_t);
    static constexpr uint32_t CACHE_GATHER_OFFSETS = CACHE_INPUT_INDICES + 128U * sizeof(uint32_t);
    static_assert(CACHE_GATHER_OFFSETS + FullQuantLayout::KV_TILE * sizeof(uint32_t) <= K_CACHE_BASE);

    template <bool isPaged, class Source>
    __aicore__ inline bool PrepareHeadKScaleCache(AscendC::GlobalTensor<float> scales, const Source& source,
                                                  uint32_t batch, uint64_t pageStride, uint32_t head, uint32_t kvLength,
                                                  uint64_t kvStart, uint64_t totalKvTokens, uint32_t blockY,
                                                  bool willReuse)
    {
        if constexpr (!compactUb) {
            return false;
        } else {
            // Exact spans already fill a 32-byte DMA block at Y>=8; keep their original direct scale path.
            if (blockY * sizeof(float) >= 32U || !willReuse || state.totalRows_ == 0U || kvLength == 0U ||
                kvLength > K_CACHE_ELEMENTS) {
                return false;
            }
            if (!state.cacheMapsReady_) {
                auto repeat = state.template Ub<uint32_t>(CACHE_REPEAT_MAP);
                auto inner = state.template Ub<uint32_t>(CACHE_INNER_OFFSETS);
                for (uint32_t i = 0; i < FullQuantLayout::KV_TILE; ++i) {
                    repeat.SetValue(i, (i / blockY) * sizeof(uint32_t));
                }
                for (uint32_t i = 0; i < FullQuantLayout::PAGE_TOKENS; ++i) {
                    inner.SetValue(i, (i % blockY) * sizeof(float));
                }
                state.template Sync<AscendC::HardEvent::S_V>();
                state.cacheMapsReady_ = true;
            }
            if (state.cachedKBatch_ == batch && state.cachedKHead_ == head && state.cachedKLength_ == kvLength) {
                return true;
            }
            auto cache = state.template Ub<float>(K_CACHE_BASE);
            state.template Sync<AscendC::HardEvent::V_MTE2>();
            AscendC::DataCopyPadExtParams<float> padding{false, 0, 0, 0};
            if constexpr (isPaged) {
                for (uint32_t page = 0; page * FullQuantLayout::PAGE_TOKENS < kvLength; ++page) {
                    const uint32_t remain = kvLength - page * FullQuantLayout::PAGE_TOKENS;
                    const uint32_t length =
                        remain < FullQuantLayout::PAGE_TOKENS ? remain : FullQuantLayout::PAGE_TOKENS;
                    const uint64_t src = static_cast<uint64_t>(source.PhysicalPage(page)) * pageStride +
                                         static_cast<uint64_t>(head) * FullQuantLayout::PAGE_TOKENS;
                    AscendC::DataCopyExtParams copy{1, length * uint32_t{sizeof(float)}, 0, 0, 0};
                    AscendC::DataCopyPad(cache[page * FullQuantLayout::PAGE_TOKENS], scales[src], copy, padding);
                }
            } else {
                const uint64_t src = static_cast<uint64_t>(head) * totalKvTokens + kvStart;
                AscendC::DataCopyExtParams copy{1, kvLength * uint32_t{sizeof(float)}, 0, 0, 0};
                AscendC::DataCopyPad(cache, scales[src], copy, padding);
            }
            state.template Sync<AscendC::HardEvent::MTE2_V>();
            state.cachedKBatch_ = batch;
            state.cachedKHead_ = head;
            state.cachedKLength_ = kvLength;
            return true;
        }
    }

    template <class Source>
    __aicore__ inline Tile PrefetchCachedKScale(const Source& source, uint32_t& cursor, uint32_t count, uint32_t round,
                                                uint32_t blockY)
    {
        Tile tile = source.DescribeTile(cursor, count);
        auto dst = state.template Ub<float>(BufferLayout::K_SCALE + (round % FullQuantLayout::DOUBLE_BUFFER) *
                                                                        FullQuantLayout::KV_TILE * sizeof(float));
        auto indices = state.template Ub<int32_t>(CACHE_INPUT_INDICES);
        auto offsets = state.template Ub<uint32_t>(CACHE_GATHER_OFFSETS);
        const uint32_t begin = tile.pages[0].firstIndex;
        const uint32_t end = tile.pages[FullQuantLayout::PAGES_PER_TILE - 1U].endIndex;
        const uint32_t explicitEnd = end < source.ExplicitCount() ? end : source.ExplicitCount();
        const uint32_t explicitBegin = begin < explicitEnd ? begin : explicitEnd;
        const uint32_t numIndices = explicitEnd - explicitBegin;
        AscendC::Duplicate(dst, 0.0f, FullQuantLayout::KV_TILE);
        state.template Sync<AscendC::HardEvent::V_MTE2>();
        if (numIndices != 0U) {
            AscendC::DataCopyExtParams copy{1, numIndices * uint32_t{sizeof(int32_t)}, 0, 0, 0};
            AscendC::DataCopyPadExtParams<int32_t> padding{false, 0, 0, 0};
            AscendC::DataCopyPad(indices, source.GetIndexTensor()[explicitBegin], copy, padding);
        }
        if (end > source.ExplicitCount()) {
            // The virtual residual has no explicit input index; append its logical block after DMA padding completes.
            state.template Sync<AscendC::HardEvent::MTE2_S>();
            indices.SetValue(numIndices, static_cast<int32_t>(source.ResidualId()));
            state.template Sync<AscendC::HardEvent::S_V>();
        } else {
            state.template Sync<AscendC::HardEvent::MTE2_V>();
        }
        const uint32_t offsetShift = static_cast<uint32_t>(__builtin_ctz(blockY)) + 2U;
        const bool fullTile =
            tile.pages[FullQuantLayout::PAGES_PER_TILE - 1U].validTokens == FullQuantLayout::PAGE_TOKENS;
        if (fullTile) {
            AscendC::Gather(offsets, indices.template ReinterpretCast<uint32_t>(),
                            state.template Ub<uint32_t>(CACHE_REPEAT_MAP), uint32_t{0}, FullQuantLayout::KV_TILE);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ShiftLeft(offsets, offsets, offsetShift, FullQuantLayout::KV_TILE);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t chunk = 0; chunk < FullQuantLayout::PAGES_PER_TILE; ++chunk) {
                auto part = offsets[chunk * FullQuantLayout::PAGE_TOKENS].template ReinterpretCast<int32_t>();
                AscendC::Add(part, part, state.template Ub<int32_t>(CACHE_INNER_OFFSETS), FullQuantLayout::PAGE_TOKENS);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Gather(dst, state.template Ub<float>(K_CACHE_BASE), offsets, uint32_t{0},
                            FullQuantLayout::KV_TILE);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            for (uint32_t chunk = 0; chunk < FullQuantLayout::PAGES_PER_TILE; ++chunk) {
                const auto& part = tile.pages[chunk];
                if (part.validTokens == 0U) {
                    continue;
                }
                const uint32_t countTokens = part.validTokens;
                auto chunkOffsets = offsets[chunk * FullQuantLayout::PAGE_TOKENS];
                AscendC::Gather(chunkOffsets, indices[part.firstIndex - begin].template ReinterpretCast<uint32_t>(),
                                state.template Ub<uint32_t>(CACHE_REPEAT_MAP), uint32_t{0}, countTokens);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ShiftLeft(chunkOffsets, chunkOffsets, offsetShift, countTokens);
                AscendC::PipeBarrier<PIPE_V>();
                auto signedOffsets = chunkOffsets.template ReinterpretCast<int32_t>();
                AscendC::Add(signedOffsets, signedOffsets, state.template Ub<int32_t>(CACHE_INNER_OFFSETS),
                             countTokens);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Gather(dst[chunk * FullQuantLayout::PAGE_TOKENS], state.template Ub<float>(K_CACHE_BASE),
                                chunkOffsets, uint32_t{0}, countTokens);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
        return tile;
    }

    template <bool isPaged>
    __aicore__ inline void PrefetchPageKScale(AscendC::GlobalTensor<float> scales, const Tile& tile,
                                              uint64_t pageStride, uint32_t head, uint32_t round, uint64_t kvStart,
                                              uint64_t total)
    {
        auto dst = state.template Ub<float>(BufferLayout::K_SCALE + (round % FullQuantLayout::DOUBLE_BUFFER) *
                                                                        FullQuantLayout::KV_TILE * sizeof(float));
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(round % FullQuantLayout::DOUBLE_BUFFER);
        for (uint32_t page = 0; page < FullQuantLayout::PAGES_PER_TILE; ++page) {
            const auto& part = tile.pages[page];
            if (part.validTokens != 0U) {
                auto offset = ScaleOffset<isPaged>(part.sourceToken, pageStride, head, kvStart, total);
                CopyScaleSpan(dst[page * FullQuantLayout::PAGE_TOKENS], scales[offset], part.validTokens);
                if (part.validTokens % 32U != 0U) {
                    const uint32_t afterDma = (part.validTokens + 7U) / 8U * 8U;
                    const uint32_t end = (part.validTokens + 31U) / 32U * 32U;
                    if (afterDma < end) {
                        AscendC::Duplicate(dst[page * FullQuantLayout::PAGE_TOKENS + afterDma], 0.0f, end - afterDma);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                }
            }
        }
    }

    template <bool isPaged, class PlanType>
    __aicore__ inline void PrefetchKScale(AscendC::GlobalTensor<float> scales, const Tile& tile, uint64_t pageStride,
                                          uint32_t head, uint32_t round, uint64_t kvStart, uint64_t totalKvTokens,
                                          uint32_t blockY, const PlanType& plan)
    {
        if (state.totalRows_ == 0U) {
            return;
        }
        if (blockY >= 4U) {
            PrefetchExactKScale<isPaged>(scales, tile, pageStride, head, round, kvStart, totalKvTokens, blockY, plan);
            return;
        }
        const uint32_t slot = round % FullQuantLayout::DOUBLE_BUFFER;
        auto dst = state.template Ub<float>(BufferLayout::K_SCALE + slot * FullQuantLayout::KV_TILE * sizeof(float));
        constexpr uint32_t scratchFloats = BufferLayout::K_SCALE_CHUNK_BYTES / sizeof(float);
        // At most PAGE_TOKENS/blockY sparse blocks occur in one chunk. Give
        // each possible source window its share of scratch, bounded by a page
        // so a PA copy never crosses from this head into another head.
        const uint32_t perWindow = blockY * (scratchFloats / FullQuantLayout::PAGE_TOKENS);
        const uint32_t windowTokens =
            perWindow < FullQuantLayout::PAGE_TOKENS ? perWindow : FullQuantLayout::PAGE_TOKENS;
        const uint64_t windowMask = windowTokens - 1U;
        AscendC::Duplicate(dst, 0.0f, FullQuantLayout::KV_TILE);
        AscendC::Duplicate(state.template Ub<uint32_t>(BufferLayout::K_SCALE_OFFSETS), uint32_t{0},
                           FullQuantLayout::KV_TILE);
        state.template Sync<AscendC::HardEvent::V_MTE2>();
        state.template Sync<AscendC::HardEvent::V_S>();
        bool needsGather = false;
        for (uint32_t chunk = 0; chunk < FullQuantLayout::PAGES_PER_TILE; ++chunk) {
            const Page& part = tile.pages[chunk];
            if (part.validTokens == 0) {
                continue;
            }
            if (part.contiguous) {
                const uint64_t offset =
                    ScaleOffset<isPaged>(part.sourceToken, pageStride, head, kvStart, totalKvTokens);
                AscendC::DataCopyExtParams copy{1, part.validTokens * uint32_t{sizeof(float)}, 0, 0, 0};
                AscendC::DataCopyPadExtParams<float> padding{false, 0, 0, 0};
                AscendC::DataCopyPad(dst[chunk * FullQuantLayout::PAGE_TOKENS], scales[offset], copy, padding);
                continue;
            }
            needsGather = true;
            auto scratch =
                state.template Ub<float>(BufferLayout::K_SCALE_GATHER + chunk * BufferLayout::K_SCALE_CHUNK_BYTES);
            auto offsets = state.template Ub<uint32_t>(BufferLayout::K_SCALE_OFFSETS +
                                                       chunk * FullQuantLayout::PAGE_TOKENS * sizeof(uint32_t));
            auto offsetsPtr = reinterpret_cast<__ubuf__ uint32_t*>(offsets.GetPhyAddr());
            uint64_t cachedWindow = UINT64_MAX;
            uint32_t windowSlot = 0;
            uint32_t windows = 0;
            uint32_t packed = 0;
            for (uint32_t ri = part.planBegin; ri < part.planEnd; ++ri) {
                const auto run = plan.GetSpan(ri);
                for (uint32_t i = 0; i < run.length;) {
                    const uint64_t token = run.token + i;
                    const uint64_t window = token & ~windowMask;
                    const uint32_t inner = token & windowMask;
                    if (window != cachedWindow) {
                        cachedWindow = window;
                        windowSlot = windows++ * windowTokens;
                        const uint64_t offset = ScaleOffset<isPaged>(window, pageStride, head, kvStart, totalKvTokens);
                        uint32_t length = windowTokens;
                        if constexpr (!isPaged) {
                            const uint64_t available = totalKvTokens - kvStart - window;
                            length = available < length ? available : length;
                        }
                        AscendC::DataCopyExtParams copy{1, length * uint32_t{sizeof(float)}, 0, 0, 0};
                        AscendC::DataCopyPadExtParams<float> padding{false, 0, 0, 0};
                        AscendC::DataCopyPad(scratch[windowSlot], scales[offset], copy, padding);
                    }
                    const uint32_t remain = run.length - i;
                    const uint32_t take = remain < windowTokens - inner ? remain : windowTokens - inner;
                    for (uint32_t j = 0; j < take; ++j) {
                        offsetsPtr[packed++] = (windowSlot + inner + j) * sizeof(float);
                    }
                    i += take;
                }
            }
        }
        if (!needsGather) {
            return;
        }
        state.template Sync<AscendC::HardEvent::S_V>();
        state.template Sync<AscendC::HardEvent::MTE2_V>();
        for (uint32_t chunk = 0; chunk < FullQuantLayout::PAGES_PER_TILE; ++chunk) {
            const auto& part = tile.pages[chunk];
            if (part.validTokens != 0U && !part.contiguous) {
                auto scratch =
                    state.template Ub<float>(BufferLayout::K_SCALE_GATHER + chunk * BufferLayout::K_SCALE_CHUNK_BYTES);
                auto offsets = state.template Ub<uint32_t>(BufferLayout::K_SCALE_OFFSETS +
                                                           chunk * FullQuantLayout::PAGE_TOKENS * sizeof(uint32_t));
                AscendC::Gather(dst[chunk * FullQuantLayout::PAGE_TOKENS], scratch, offsets, uint32_t{0},
                                FullQuantLayout::PAGE_TOKENS);
            }
        }
        state.template Sync<AscendC::HardEvent::V_MTE2>();
    }

    __aicore__ inline void PrepareQScale(float attentionScale)
    {
        if (state.totalRows_ == 0U) {
            return;
        }
        if (!state.qScaleReady_) {
            auto q = state.template Ub<float>(BufferLayout::Q_SCALE);
            AscendC::Muls(q, q, attentionScale, state.totalRows_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Brcb(state.template Ub<uint32_t>(Q_BROADCAST), q.template ReinterpretCast<uint32_t>(),
                          (state.totalRows_ + 7U) / 8U, AscendC::BrcbRepeatParams(1, 8));
            AscendC::PipeBarrier<PIPE_V>();
            state.qScaleReady_ = true;
        }
    }

    // Once the token predicates are prepared, reuse the raw-word buffer for row predicates.
    static constexpr uint32_t UNION_MASK_WORDS = 182U * FullQuantLayout::KIB;
    static constexpr uint32_t TOKEN_BIT_BYTES = 32U;
    static constexpr uint32_t UNION_TOKEN_BITS = UNION_MASK_WORDS - MAX_UNION_QUERY_TOKENS * TOKEN_BIT_BYTES;
    static constexpr uint32_t UNION_MASK_DECODE = UNION_MASK_WORDS + FullQuantLayout::KV_TILE * sizeof(uint32_t);
    static constexpr uint32_t UNION_MASK_BITS = UNION_MASK_DECODE + FullQuantLayout::KV_TILE * sizeof(int32_t);
    static constexpr uint32_t UNION_MASK_LANES = 64U;
    static constexpr float UNION_MASKED_SCORE = -3.402823466e38f;
    static constexpr uint32_t UNION_MASK_SLOT_BYTES = FullQuantLayout::KV_TILE / 8U;
    static constexpr uint32_t UNION_MASK_SLOT_WORDS = UNION_MASK_SLOT_BYTES / sizeof(uint32_t);
    static constexpr uint32_t UNION_MASK_BATCH_BYTES = BATCH_ROWS * UNION_MASK_SLOT_BYTES;
    // Reserve one predicate slot per possible token, including the upper eight mask bits.
    static constexpr uint32_t UNION_MASK_END = UNION_MASK_BITS + MAX_UNION_QUERY_TOKENS * UNION_MASK_SLOT_BYTES;

    static_assert(WideUbLayout::END + FullQuantLayout::MAX_VECTOR_ROWS * STAT_STRIDE * sizeof(float) <=
                  UNION_TOKEN_BITS);
    static_assert(UNION_MASK_WORDS + 2U * UNION_MASK_BATCH_BYTES <= UNION_MASK_DECODE);
    static_assert(UNION_MASK_SLOT_WORDS == 16U && UNION_MASK_BITS % 32U == 0U);
    static_assert(WideUbLayout::REDUCE_MAX + UNION_MASK_LANES * sizeof(float) <= WideUbLayout::REDUCE_SUM);

    static constexpr uint32_t UNION_K_SCALE_REPEAT_MAP = UNION_MASK_END;
    static constexpr uint32_t UNION_K_SCALE_INNER_OFFSETS =
        UNION_K_SCALE_REPEAT_MAP + FullQuantLayout::KV_TILE * sizeof(uint32_t);
    static_assert(UNION_K_SCALE_REPEAT_MAP % 32U == 0U && UNION_K_SCALE_INNER_OFFSETS % 32U == 0U);
    static_assert(UNION_K_SCALE_INNER_OFFSETS + FullQuantLayout::KV_TILE * sizeof(int32_t) <=
                  192U * FullQuantLayout::KIB);

    // Size the shared index and spill buffers for Y=4, the largest block count per tile.
    static constexpr uint32_t UNION_SCALE_BLOCK_Y = 4U;
    static constexpr uint32_t UNION_SCALE_WINDOW_PAGES = 96U;
    static constexpr uint32_t UNION_SCALE_WINDOW_TOKENS = UNION_SCALE_WINDOW_PAGES * FullQuantLayout::PAGE_TOKENS;
    static constexpr uint32_t UNION_SCALE_SPILL_TOKENS = 32U / sizeof(float);

    static constexpr uint32_t UNION_SCALE_BLOCKS_PER_TILE = FullQuantLayout::KV_TILE / UNION_SCALE_BLOCK_Y;
    static_assert(UNION_SCALE_WINDOW_PAGES <= UNION_SCALE_BLOCKS_PER_TILE);
    static_assert(UNION_SCALE_SPILL_TOKENS % UNION_SCALE_BLOCK_Y == 0U);

    // Each resident page consumes at least one selected block before the first spill.
    static constexpr uint32_t UNION_SCALE_MAX_SPILL_TOKENS =
        (UNION_SCALE_BLOCKS_PER_TILE - UNION_SCALE_WINDOW_PAGES) * UNION_SCALE_SPILL_TOKENS;
    static constexpr uint32_t UNION_SCALE_INPUT_INDICES =
        WideUbLayout::K_SCALE_GATHER + (UNION_SCALE_WINDOW_TOKENS + UNION_SCALE_MAX_SPILL_TOKENS) * sizeof(float);
    static constexpr uint32_t UNION_SCALE_GATHER_OFFSETS =
        UNION_SCALE_INPUT_INDICES + UNION_SCALE_BLOCKS_PER_TILE * sizeof(int32_t);
    static_assert(UNION_SCALE_GATHER_OFFSETS + FullQuantLayout::KV_TILE * sizeof(uint32_t) <= WideUbLayout::P_INT32);

    template <uint32_t BLOCK_Y, class Source>
    __aicore__ inline void CopyCompactScalePages(AscendC::GlobalTensor<float> scales, const Source& source,
                                                 AscendC::LocalTensor<float> window,
                                                 AscendC::LocalTensor<int32_t> indices, uint32_t blockCount,
                                                 uint64_t pageStride, uint32_t head)
    {
        constexpr uint32_t BLOCKS_PER_PAGE = FullQuantLayout::PAGE_TOKENS / BLOCK_Y;
        const uint64_t headOffset = static_cast<uint64_t>(head) * FullQuantLayout::PAGE_TOKENS;
        uint32_t pageCount = 0U;
        uint32_t pageEndBlock = 0U;
        uint32_t blockOffset = 0U;
        uint32_t spillToken = UNION_SCALE_WINDOW_TOKENS;
        for (uint32_t i = 0U; i < blockCount; ++i) {
            const uint32_t block = static_cast<uint32_t>(indices.GetValue(i));
            // Sorted IDs stay in the current page until its exclusive upper bound.
            if (block >= pageEndBlock) {
                const uint32_t page = block / BLOCKS_PER_PAGE;
                const uint64_t scaleOffset = static_cast<uint64_t>(source.PhysicalPage(page)) * pageStride + headOffset;
                if constexpr (FullQuantLayout::KV_TILE / BLOCK_Y > UNION_SCALE_WINDOW_PAGES) {
                    if (pageCount == UNION_SCALE_WINDOW_PAGES) {
                        // Each remaining block gets a padded 32-byte slot in the same Gather window.
                        const uint32_t inner = (block % BLOCKS_PER_PAGE) * BLOCK_Y;
                        CopyScaleSpan(window[spillToken], scales[scaleOffset + inner], BLOCK_Y);
                        indices.SetValue(i, static_cast<int32_t>(spillToken / BLOCK_Y));
                        spillToken += UNION_SCALE_SPILL_TOKENS;
                        continue;
                    }
                }
                CopyScaleSpan(window[pageCount * FullQuantLayout::PAGE_TOKENS], scales[scaleOffset],
                              FullQuantLayout::PAGE_TOKENS);
                pageEndBlock = (page + 1U) * BLOCKS_PER_PAGE;
                blockOffset = (page - pageCount) * BLOCKS_PER_PAGE;
                ++pageCount;
            }
            indices.SetValue(i, static_cast<int32_t>(block - blockOffset));
        }
        state.template Sync<AscendC::HardEvent::S_V>();
    }

    __aicore__ inline uint32_t FindNextScalePageIndex(AscendC::LocalTensor<int32_t> indices, uint32_t index,
                                                      uint32_t blockCount, uint32_t blockId, uint32_t pageEndBlock)
    {
        // Strictly increasing IDs bound the number of remaining blocks on this page.
        uint32_t first = index + 1U;
        uint32_t end = index + (pageEndBlock - blockId);
        end = end < blockCount ? end : blockCount;
        while (first < end) {
            const uint32_t mid = first + (end - first) / 2U;
            if (static_cast<uint32_t>(indices.GetValue(mid)) < pageEndBlock) {
                first = mid + 1U;
            } else {
                end = mid;
            }
        }
        return first;
    }

    template <bool binarySearch, uint32_t BLOCK_Y, class Source>
    __aicore__ inline void CopyScalePages(AscendC::GlobalTensor<float> scales, const Source& source,
                                          AscendC::LocalTensor<float> window, AscendC::LocalTensor<int32_t> indices,
                                          uint32_t blockCount, uint64_t pageStride, uint32_t head, uint32_t firstPage)
    {
        constexpr uint32_t BLOCKS_PER_PAGE = FullQuantLayout::PAGE_TOKENS / BLOCK_Y;
        uint32_t pageEndBlock = 0U;
        for (uint32_t i = 0U; i < blockCount;) {
            const uint32_t blockId = static_cast<uint32_t>(indices.GetValue(i));
            if constexpr (!binarySearch) {
                if (blockId < pageEndBlock) {
                    ++i;
                    continue;
                }
            }
            const uint32_t page = blockId / BLOCKS_PER_PAGE;
            pageEndBlock = (page + 1U) * BLOCKS_PER_PAGE;
            const uint64_t scaleOffset = static_cast<uint64_t>(source.PhysicalPage(page)) * pageStride +
                                         static_cast<uint64_t>(head) * FullQuantLayout::PAGE_TOKENS;
            CopyScaleSpan(window[(page - firstPage) * FullQuantLayout::PAGE_TOKENS], scales[scaleOffset],
                          FullQuantLayout::PAGE_TOKENS);
            if constexpr (binarySearch) {
                i = FindNextScalePageIndex(indices, i, blockCount, blockId, pageEndBlock);
            } else {
                ++i;
            }
        }
    }

    template <uint32_t BLOCK_Y, class Source>
    __aicore__ inline void CopyContiguousUnionKScale(AscendC::GlobalTensor<float> scales, const Source& source,
                                                     AscendC::LocalTensor<float> dst, uint32_t firstBlock,
                                                     uint64_t pageStride, uint32_t head)
    {
        constexpr uint32_t PAGE = FullQuantLayout::PAGE_TOKENS;
        constexpr uint32_t BLOCKS_PER_PAGE = PAGE / BLOCK_Y;
        uint32_t page = firstBlock / BLOCKS_PER_PAGE;
        uint32_t offset = (firstBlock % BLOCKS_PER_PAGE) * BLOCK_Y;
        // Consecutive logical pages can map to unrelated physical pages.
        for (uint32_t copied = 0U; copied < FullQuantLayout::KV_TILE; ++page) {
            const uint32_t remaining = FullQuantLayout::KV_TILE - copied;
            const uint32_t count = remaining < PAGE - offset ? remaining : PAGE - offset;
            const uint64_t base =
                static_cast<uint64_t>(source.PhysicalPage(page)) * pageStride + static_cast<uint64_t>(head) * PAGE;
            CopyScaleSpan(dst[copied], scales[base + offset], count);
            copied += count;
            offset = 0U;
        }
        state.template Sync<AscendC::HardEvent::MTE2_V>();
    }

    template <bool isPaged>
    __aicore__ inline void PrefetchContiguousUnionInputs(AscendC::GlobalTensor<float> scales,
                                                         AscendC::GlobalTensor<uint32_t> mask, const Tile& tile,
                                                         uint64_t pageStride, uint32_t head, uint32_t round,
                                                         uint64_t kvStart, uint64_t totalKvTokens)
    {
        auto dst = state.template Ub<float>(BufferLayout::K_SCALE + (round % FullQuantLayout::DOUBLE_BUFFER) *
                                                                        FullQuantLayout::KV_TILE * sizeof(float));
        // Clear unused lanes before the V_MTE2 fence shared with the exact mask copy.
        if (tile.pages[FullQuantLayout::PAGES_PER_TILE - 1U].validTokens != FullQuantLayout::PAGE_TOKENS) {
            AscendC::Duplicate(dst, 0.0f, FullQuantLayout::KV_TILE);
        }
        StartUnionMaskCopy(mask, tile);
        if constexpr (isPaged) {
            for (uint32_t chunk = 0U; chunk < FullQuantLayout::PAGES_PER_TILE; ++chunk) {
                const auto& part = tile.pages[chunk];
                if (part.validTokens == 0U) {
                    break;
                }
                const uint64_t offset = ScaleOffset<true>(part.sourceToken, pageStride, head, kvStart, totalKvTokens);
                CopyScaleSpan(dst[chunk * FullQuantLayout::PAGE_TOKENS], scales[offset], part.validTokens);
            }
        } else {
            // Dense scales are contiguous within one KV head, including across chunk boundaries.
            uint32_t valid = 0U;
            for (const auto& part : tile.pages) {
                valid += part.validTokens;
            }
            const uint64_t offset =
                ScaleOffset<false>(tile.pages[0].sourceToken, pageStride, head, kvStart, totalKvTokens);
            CopyScaleSpan(dst, scales[offset], valid);
        }
        state.template Sync<AscendC::HardEvent::MTE2_V>();
    }

    template <uint32_t BLOCK_Y, class Source>
    __aicore__ inline void PrefetchUnionPagedInputs(AscendC::GlobalTensor<float> scales,
                                                    AscendC::GlobalTensor<uint32_t> mask, const Source& source,
                                                    uint32_t& cursor, uint32_t selected, uint64_t pageStride,
                                                    uint32_t head, uint32_t round, Tile& tile)
    {
        constexpr uint32_t BLOCKS_PER_PAGE = FullQuantLayout::PAGE_TOKENS / BLOCK_Y;
        constexpr uint32_t BLOCKS_PER_TILE = FullQuantLayout::KV_TILE / BLOCK_Y;
        constexpr uint32_t OFFSET_SHIFT = __builtin_ctz(BLOCK_Y * sizeof(float));

        const uint32_t begin = cursor;
        const uint32_t remaining = selected - begin;
        const uint32_t blockCount = remaining < BLOCKS_PER_TILE ? remaining : BLOCKS_PER_TILE;
        auto sourceIndices = source.GetIndexTensor();
        const uint32_t firstBlock = static_cast<uint32_t>(sourceIndices.GetValue(begin));
        const uint32_t lastBlock = static_cast<uint32_t>(sourceIndices.GetValue(begin + blockCount - 1U));
        tile = source.DescribeTile(cursor, selected);
        // The mask DMA's V_MTE2 also protects the reused S/O scratch. Both scale paths
        // complete the mask DMA with their MTE2_V fence before DecodeUnionMask.
        StartUnionMaskCopy(mask, tile);
        auto dst = state.template Ub<float>(BufferLayout::K_SCALE + (round % FullQuantLayout::DOUBLE_BUFFER) *
                                                                        FullQuantLayout::KV_TILE * sizeof(float));
        // Strictly increasing IDs make the endpoint check sufficient. Require a full tile
        // and aligned page splits so no DMA padding can overwrite the next scale span.
        constexpr uint32_t BLOCK_BYTES = BLOCK_Y * sizeof(float);
        const bool aligned = (firstBlock * BLOCK_BYTES) % 32U == 0U;
        if (aligned && blockCount == BLOCKS_PER_TILE && lastBlock - firstBlock == BLOCKS_PER_TILE - 1U &&
            tile.pages[FullQuantLayout::PAGES_PER_TILE - 1U].validTokens == FullQuantLayout::PAGE_TOKENS) {
            CopyContiguousUnionKScale<BLOCK_Y>(scales, source, dst, firstBlock, pageStride, head);
            return;
        }
        const uint32_t firstPage = firstBlock / BLOCKS_PER_PAGE;
        const uint32_t pageSpan = lastBlock / BLOCKS_PER_PAGE - firstPage + 1U;
        // Count gaps in the logical span. Use a 25% occupancy threshold for binary search (Y4: 8, Y8: 4).
        constexpr uint32_t MIN_BLOCKS_PER_PAGE = BLOCKS_PER_PAGE / 4U;
        static_assert(BLOCK_Y != 8U || BLOCKS_PER_TILE <= UNION_SCALE_WINDOW_PAGES);
        const bool dense = blockCount >= pageSpan * MIN_BLOCKS_PER_PAGE;
        const bool compact = pageSpan > UNION_SCALE_WINDOW_PAGES || (BLOCK_Y == 8U && !dense);
        auto repeat = state.template Ub<uint32_t>(UNION_K_SCALE_REPEAT_MAP);
        auto inner = state.template Ub<int32_t>(UNION_K_SCALE_INNER_OFFSETS);
        if (!state.cacheMapsReady_) {
            for (uint32_t i = 0; i < FullQuantLayout::KV_TILE; ++i) {
                repeat.SetValue(i, (i / BLOCK_Y) * sizeof(int32_t));
                inner.SetValue(i, (i % BLOCK_Y) * sizeof(float));
            }
            state.template Sync<AscendC::HardEvent::S_V>();
            state.cacheMapsReady_ = true;
        }
        auto window = state.template Ub<float>(BufferLayout::K_SCALE_GATHER);
        auto indices = state.template Ub<int32_t>(UNION_SCALE_INPUT_INDICES);
        auto offsets = state.template Ub<uint32_t>(UNION_SCALE_GATHER_OFFSETS);
        AscendC::DataCopyPad(indices, sourceIndices[begin],
                             AscendC::DataCopyExtParams(1, blockCount * sizeof(int32_t), 0, 0, 0),
                             AscendC::DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        state.template Sync<AscendC::HardEvent::MTE2_S>();

        if (compact) {
            CopyCompactScalePages<BLOCK_Y>(scales, source, window, indices, blockCount, pageStride, head);
        } else if (dense) {
            CopyScalePages<true, BLOCK_Y>(scales, source, window, indices, blockCount, pageStride, head, firstPage);
        } else {
            CopyScalePages<false, BLOCK_Y>(scales, source, window, indices, blockCount, pageStride, head, firstPage);
        }
        state.template Sync<AscendC::HardEvent::MTE2_V>();

        // Only the last chunk can be short. Exclude its padding from the gather.
        const uint32_t lastChunk = (blockCount - 1U) / BLOCKS_PER_PAGE;
        const uint32_t validColumns = lastChunk * FullQuantLayout::PAGE_TOKENS + tile.pages[lastChunk].validTokens;
        AscendC::Duplicate(dst, 0.0f, FullQuantLayout::KV_TILE);
        AscendC::Gather(offsets, indices.template ReinterpretCast<uint32_t>(), repeat, uint32_t{0}, validColumns);
        AscendC::PipeBarrier<PIPE_V>();
        auto signedOffsets = offsets.template ReinterpretCast<int32_t>();
        if (!compact) {
            AscendC::Adds(signedOffsets, signedOffsets, -static_cast<int32_t>(firstPage * BLOCKS_PER_PAGE),
                          validColumns);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::ShiftLeft(offsets, offsets, OFFSET_SHIFT, validColumns);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(signedOffsets, signedOffsets, inner, validColumns);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Gather(dst, window, offsets, uint32_t{0}, validColumns);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline uint32_t UnionDecodeColumns(const Tile& tile)
    {
        return (TileColumns(tile) + UNION_MASK_LANES - 1U) / UNION_MASK_LANES * UNION_MASK_LANES;
    }

    __aicore__ inline void StartUnionMaskCopy(AscendC::GlobalTensor<uint32_t> mask, const Tile& tile)
    {
        constexpr uint32_t WORDS_PER_BLOCK = 32U / sizeof(uint32_t);
        const uint32_t decodeColumns = UnionDecodeColumns(tile);
        auto words = state.template Ub<uint32_t>(UNION_MASK_WORDS);
        // The exact mask is packed in selected-column order, independent of KV page boundaries.
        uint32_t validColumns = 0U;
        for (uint32_t chunk = 0; chunk < FullQuantLayout::PAGES_PER_TILE; ++chunk) {
            validColumns += tile.pages[chunk].validTokens;
        }
        if (validColumns < decodeColumns) {
            AscendC::Duplicate(words, uint32_t{0}, decodeColumns);
        }
        state.template Sync<AscendC::HardEvent::V_MTE2>();
        const uint8_t padding = (WORDS_PER_BLOCK - validColumns % WORDS_PER_BLOCK) % WORDS_PER_BLOCK;
        AscendC::DataCopyPad(words, mask, AscendC::DataCopyExtParams(1, validColumns * sizeof(uint32_t), 0, 0, 0),
                             AscendC::DataCopyPadExtParams<uint32_t>{true, 0, padding, 0U});
    }

    __aicore__ inline void PrefetchUnionMask(AscendC::GlobalTensor<uint32_t> mask, const Tile& tile)
    {
        StartUnionMaskCopy(mask, tile);
        state.template Sync<AscendC::HardEvent::MTE2_V>();
    }

    __aicore__ inline void InitUnionTokenBits(uint32_t blockX)
    {
        constexpr uint32_t WORDS_PER_BIT = TOKEN_BIT_BYTES / sizeof(int32_t);
        auto tokenBits = state.template Ub<int32_t>(UNION_TOKEN_BITS);
        for (uint32_t token = 0; token < blockX; ++token) {
            AscendC::Duplicate(tokenBits[token * WORDS_PER_BIT], int32_t{1} << token, WORDS_PER_BIT);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void DecodeUnionMask(const Tile& tile, uint32_t groupSize)
    {
        const uint32_t decodeColumns = UnionDecodeColumns(tile);
        const uint8_t repeats = static_cast<uint8_t>(decodeColumns / UNION_MASK_LANES);
        auto words = state.template Ub<uint16_t>(UNION_MASK_WORDS);
        auto tokenBits = state.template Ub<uint16_t>(UNION_TOKEN_BITS);
        auto bits = state.template Ub<int32_t>(UNION_MASK_DECODE);
        auto predicates = state.template Ub<uint8_t>(UNION_MASK_BITS);
        const uint32_t firstToken = state.rowStart_ / groupSize;
        const uint32_t lastToken = (state.rowStart_ + state.totalRows_ - 1U) / groupSize;
        for (uint32_t token = firstToken; token <= lastToken; ++token) {
            // Arch22 And operates on halfwords. Broadcast one block of repeated INT32 bits
            // across all blocks and repeats, preserving one comparison per original mask word.
            AscendC::And(bits.template ReinterpretCast<uint16_t>(), words,
                         tokenBits[token * (TOKEN_BIT_BYTES / sizeof(uint16_t))], 2U * UNION_MASK_LANES, repeats,
                         AscendC::BinaryRepeatParams(1, 1, 0, 8, 8, 0));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::CompareScalar(predicates[token * UNION_MASK_SLOT_BYTES], bits, int32_t{1} << token,
                                   AscendC::CMPMODE::EQ, decodeColumns);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void BroadcastUnionMask(uint32_t groupSize)
    {
        // Arch22 Select uses temporary UB at 184 KiB, after both row-mask buffers.
        constexpr uint32_t WORDS_PER_BLOCK = 32U / sizeof(uint32_t);
        const uint32_t wordsPerRow = state.columns_ / 32U;
        const bool compactRows = wordsPerRow % WORDS_PER_BLOCK != 0U;
        const uint32_t rowStride = compactRows ? UNION_MASK_SLOT_WORDS : wordsPerRow;
        const AscendC::CopyRepeatParams broadcast(1, 1, rowStride / WORDS_PER_BLOCK, 0);
        auto predicates = state.template Ub<uint32_t>(UNION_MASK_BITS);
        auto rowMask = state.template Ub<uint32_t>(UNION_MASK_WORDS);
        auto staging = compactRows ? state.template Ub<uint32_t>(UNION_MASK_WORDS + UNION_MASK_BATCH_BYTES) : rowMask;
        const uint32_t firstRow = state.rowStart_ + state.rowOffset_;
        // Only the first group can start partway through its heads.
        uint32_t token = firstRow / groupSize;
        uint32_t heads = (token + 1U) * groupSize - firstRow;
        for (uint32_t row = 0U; row < state.rows_;) {
            const uint32_t remaining = state.rows_ - row;
            const uint32_t rows = heads < remaining ? heads : remaining;
            AscendC::Copy(staging[row * rowStride], predicates[token * UNION_MASK_SLOT_WORDS],
                          static_cast<uint64_t>(wordsPerRow), static_cast<uint8_t>(rows), broadcast);
            row += rows;
            ++token;
            heads = groupSize;
        }
        AscendC::PipeBarrier<PIPE_V>();
        if (compactRows) {
            // Copy requires a 32-byte stride. Drop the unused words from each staged row.
            auto pattern = state.template Ub<uint32_t>(UNION_MASK_DECODE);
            const uint32_t active = (uint32_t{1} << wordsPerRow) - 1U;
            AscendC::Duplicate(pattern, active | (active << UNION_MASK_SLOT_WORDS), WORDS_PER_BLOCK);
            AscendC::PipeBarrier<PIPE_V>();
            uint64_t retained = 0U;
            AscendC::GatherMask(rowMask, staging, pattern, true, state.rows_ * UNION_MASK_SLOT_WORDS,
                                AscendC::GatherMaskParams(1, 1, 8, 0), retained);
            AscendC::PipeBarrier<PIPE_V>();
        }
        state.FullMask();
    }

    __aicore__ inline void ApplyUnionMask(AscendC::LocalTensor<float> scores)
    {
        auto rowMask = state.template Ub<uint8_t>(UNION_MASK_WORDS);
        AscendC::Select(scores, rowMask, scores, UNION_MASKED_SCORE, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
                        state.rows_ * state.columns_);
        AscendC::PipeBarrier<PIPE_V>();
        state.FullMask();
    }

    template <bool unionRows = false>
    __aicore__ inline void Softmax(AscendC::GlobalTensor<int32_t> scores, AscendC::GlobalTensor<int8_t> probability,
                                   const Tile& tile, uint32_t round, float attentionScale, uint32_t groupSize = 0U)
    {
        if (state.totalRows_ == 0U) {
            return;
        }
        if constexpr (singleRowTile) {
            if (state.totalRows_ == 0U) {
                return;
            }
            state.rowOffset_ = 0U;
            SoftmaxBatch<unionRows>(scores, probability, tile, round, attentionScale, groupSize);
            return;
        }
        for (state.rowOffset_ = 0U; state.rowOffset_ < state.totalRows_; state.rowOffset_ += BATCH_ROWS) {
            state.rows_ =
                state.totalRows_ - state.rowOffset_ < BATCH_ROWS ? state.totalRows_ - state.rowOffset_ : BATCH_ROWS;
            SoftmaxBatch<unionRows>(scores, probability, tile, round, attentionScale, groupSize);
        }
    }

    template <bool unionRows>
    __aicore__ inline void SoftmaxBatch(AscendC::GlobalTensor<int32_t> scores,
                                        AscendC::GlobalTensor<int8_t> probability, const Tile& tile, uint32_t round,
                                        float attentionScale, uint32_t groupSize)
    {
        state.columns_ = TileColumns(tile);
        const uint32_t scaleSlot = round % FullQuantLayout::DOUBLE_BUFFER;
        const uint32_t slot = compactUb     ? 0U :
                              singleRowTile ? scaleSlot :
                                              (state.rowOffset_ / BATCH_ROWS) % FullQuantLayout::DOUBLE_BUFFER;
        constexpr uint32_t SECOND_S = 72U * FullQuantLayout::KIB;
        static_assert(SECOND_S >= K_CACHE_BASE + ROW_ELEMENTS &&
                      SECOND_S + ROW_ELEMENTS * sizeof(int32_t) <= 192U * FullQuantLayout::KIB);
        auto input = state.template Ub<int32_t>(state.pageScaleEvents_ && scaleSlot ?
                                                    SECOND_S :
                                                    BufferLayout::S_INPUT + slot * ROW_ELEMENTS * sizeof(int32_t));
        auto work = compactUb     ? input.template ReinterpretCast<float>() :
                    singleRowTile ? state.template Ub<float>(BufferLayout::SCORES) :
                                    input.template ReinterpretCast<float>();
        auto p = state.template Ub<int8_t>(fullPage && scaleSlot ? K_CACHE_BASE :
                                                                   BufferLayout::P_OUTPUT + slot * ROW_ELEMENTS);
        // Each AIV emits only its valid rows; Cube ignores padded MMAD rows.
        if (state.rows_ != 0) {
            if constexpr (!singleRowTile) {
                // O input aliases S; protect the first S DMA after an O update.
                if (state.rowOffset_ == 0U) {
                    state.template Sync<AscendC::HardEvent::V_MTE2>();
                }
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(slot);
            }
            if (state.pageScaleEvents_)
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(scaleSlot + 2U);
            AscendC::DataCopy(input, scores[(state.rowStart_ + state.rowOffset_) * state.columns_],
                              state.rows_ * state.columns_);
            // Both transfers use MTE2: this fence completes S and the earlier K-scale DMA.
            state.template Sync<AscendC::HardEvent::MTE2_V>();
            AscendC::Cast(work, input, AscendC::RoundMode::CAST_NONE, state.rows_ * state.columns_);
            AscendC::PipeBarrier<PIPE_V>();
            if constexpr (unionRows) {
                BroadcastUnionMask(groupSize);
                if (state.rows_ == BATCH_ROWS && state.columns_ == FullQuantLayout::KV_TILE) {
                    SoftmaxRows<true, true>(work, tile, round, scaleSlot, attentionScale);
                } else {
                    SoftmaxRows<false, true>(work, tile, round, scaleSlot, attentionScale);
                }
            } else if (compactUb && state.rows_ == BATCH_ROWS && state.columns_ == FullQuantLayout::KV_TILE) {
                SoftmaxRows<true>(work, tile, round, scaleSlot, attentionScale);
            } else {
                SoftmaxRows<false>(work, tile, round, scaleSlot, attentionScale);
            }
            if constexpr (!singleRowTile) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(slot);
            }
            if constexpr (fullPage)
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(scaleSlot);
            Quantize(work, p, state.rows_ * state.columns_);
            if (state.pageScaleEvents_)
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(scaleSlot + 2U);
            if constexpr (!singleRowTile) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(slot);
            }
        }
        state.template Sync<AscendC::HardEvent::V_MTE3>();
        AscendC::DataCopy(probability[(state.rowStart_ + state.rowOffset_) * state.columns_], p,
                          state.rows_ * state.columns_);
        // P is reusable only after MTE3 has consumed the local slot.
        if constexpr (singleRowTile) {
            if constexpr (fullPage)
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(scaleSlot);
            else
                state.template Sync<AscendC::HardEvent::MTE3_V>();
        } else {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(slot);
        }
    }

    template <bool isPaged, class PlanType>
    __aicore__ inline void PrefetchExactKScale(AscendC::GlobalTensor<float> scales, const Tile& tile,
                                               uint64_t pageStride, uint32_t head, uint32_t round, uint64_t kvStart,
                                               uint64_t totalKvTokens, uint32_t blockY, const PlanType& plan)
    {
        auto dst = state.template Ub<float>(BufferLayout::K_SCALE + (round % FullQuantLayout::DOUBLE_BUFFER) *
                                                                        FullQuantLayout::KV_TILE * sizeof(float));
        auto offsets = state.template Ub<uint32_t>(BufferLayout::K_SCALE_OFFSETS);
        const bool packFour = blockY == 4U;
        if (packFour) {
            PreparePackedKScaleOffsets(offsets);
        }
        AscendC::Duplicate(dst, 0.0f, FullQuantLayout::KV_TILE);
        state.template Sync<AscendC::HardEvent::V_MTE2>();
        bool needsGather = false;
        for (uint32_t chunk = 0; chunk < FullQuantLayout::PAGES_PER_TILE; ++chunk) {
            const auto& part = tile.pages[chunk];
            if (part.validTokens == 0U) {
                continue;
            }
            if (part.contiguous) {
                const uint64_t source =
                    ScaleOffset<isPaged>(part.sourceToken, pageStride, head, kvStart, totalKvTokens);
                CopyScaleSpan(dst[chunk * FullQuantLayout::PAGE_TOKENS], scales[source], part.validTokens);
                continue;
            }
            auto scratch =
                state.template Ub<float>(BufferLayout::K_SCALE_GATHER + chunk * BufferLayout::K_SCALE_CHUNK_BYTES);
            uint32_t packed = 0U;
            for (uint32_t ri = part.planBegin; ri < part.planEnd; ++ri) {
                const auto run = plan.GetSpan(ri);
                const uint64_t source = ScaleOffset<isPaged>(run.token, pageStride, head, kvStart, totalKvTokens);
                if (!packFour) {
                    // Full Y>=8 spans and all preceding destination offsets
                    // are multiples of 32 bytes; only the last tail needs pad.
                    CopyScaleSpan(dst[chunk * FullQuantLayout::PAGE_TOKENS + packed], scales[source], run.length);
                } else {
                    CopyPackedKScaleSpan(scratch[packed * 2U], scales[source], run.length);
                }
                packed += run.length;
            }
            needsGather |= packFour;
        }
        if (needsGather) {
            GatherPackedKScale(dst, offsets, tile);
        }
    }

    template <bool isPaged, bool direct>
    struct UnionKScaleEmitter {
        EpilogueOnlineSoftmax& epilogue;
        AscendC::GlobalTensor<float>& scales;
        AscendC::LocalTensor<float>& dst;
        uint64_t pageStride;
        uint32_t head;
        uint64_t kvStart;
        uint64_t totalKvTokens;
        bool needsGather = false;

        __aicore__ inline void operator()(uint32_t, uint32_t chunk, const Page& part, const SparseRun& span)
        {
            const uint64_t offset =
                epilogue.template ScaleOffset<isPaged>(span.token, pageStride, head, kvStart, totalKvTokens);
            const uint32_t base = chunk * FullQuantLayout::PAGE_TOKENS;
            const uint32_t packed = part.validTokens - span.length;
            if constexpr (direct) {
                // Every preceding Y>=8 span is a multiple of 32 bytes. Only the last may need padding.
                epilogue.CopyScaleSpan(dst[base + packed], scales[offset], span.length);
            } else if (part.contiguous) {
                epilogue.CopyScaleSpan(dst[base], scales[offset], span.length);
            } else {
                auto scratch = epilogue.state.template Ub<float>(BufferLayout::K_SCALE_GATHER +
                                                                 chunk * BufferLayout::K_SCALE_CHUNK_BYTES);
                epilogue.CopyPackedKScaleSpan(scratch[packed * 2U], scales[offset], span.length);
                needsGather = true;
            }
        }
    };

    // Resolve each span once, writing Y>=8 directly or packing Y=4 for the final gather.
    template <bool isPaged, bool direct, class Source>
    __aicore__ inline Tile PrefetchUnionExactKScale(AscendC::GlobalTensor<float> scales, const Source& source,
                                                    uint32_t& cursor, uint32_t count, uint64_t pageStride,
                                                    uint32_t head, uint32_t round, uint64_t kvStart,
                                                    uint64_t totalKvTokens)
    {
        const uint32_t slot = round % FullQuantLayout::DOUBLE_BUFFER;
        auto dst = state.template Ub<float>(BufferLayout::K_SCALE + slot * WideUbLayout::K_SCALE_SLOT_BYTES);
        if constexpr (!direct) {
            PreparePackedKScaleOffsets(state.template Ub<uint32_t>(BufferLayout::K_SCALE_OFFSETS));
        }
        AscendC::Duplicate(dst, 0.0f, FullQuantLayout::KV_TILE);
        state.template Sync<AscendC::HardEvent::V_MTE2>();
        UnionKScaleEmitter<isPaged, direct> emit{*this, scales, dst, pageStride, head, kvStart, totalKvTokens};
        const Tile tile = source.NextScaleTile(cursor, count, emit);
        if constexpr (!direct) {
            if (emit.needsGather) {
                GatherPackedKScale(dst, state.template Ub<uint32_t>(BufferLayout::K_SCALE_OFFSETS), tile);
            }
        }
        return tile;
    }

    __aicore__ inline void PreparePackedKScaleOffsets(AscendC::LocalTensor<uint32_t> offsets)
    {
        if (!state.shortScaleOffsetsReady_) {
            // Every four useful floats occupy one 32-byte DMA slot. This
            // mapping is independent of sparse IDs and is reused by all tasks.
            for (uint32_t i = 0; i < FullQuantLayout::PAGE_TOKENS; ++i) {
                offsets.SetValue(i, (i / 4U * 8U + i % 4U) * sizeof(float));
            }
            state.template Sync<AscendC::HardEvent::S_V>();
            state.shortScaleOffsetsReady_ = true;
        }
    }

    __aicore__ inline void CopyPackedKScaleSpan(AscendC::LocalTensor<float> dst, AscendC::GlobalTensor<float> src,
                                                uint32_t length)
    {
        const uint32_t full = length / 4U;
        if (full != 0U) {
            AscendC::DataCopyExtParams copy{static_cast<uint16_t>(full), 4U * sizeof(float), 0, 0, 0};
            AscendC::DataCopyPadExtParams<float> pad{true, 0, 4, 0.0f};
            AscendC::DataCopyPad(dst, src, copy, pad);
        }
        const uint32_t tail = length % 4U;
        if (tail != 0U) {
            CopyScaleSpan(dst[full * 8U], src[full * 4U], tail);
        }
    }

    __aicore__ inline void GatherPackedKScale(AscendC::LocalTensor<float> dst, AscendC::LocalTensor<uint32_t> offsets,
                                              const Tile& tile)
    {
        state.template Sync<AscendC::HardEvent::MTE2_V>();
        for (uint32_t chunk = 0; chunk < FullQuantLayout::PAGES_PER_TILE; ++chunk) {
            const auto& part = tile.pages[chunk];
            if (part.validTokens != 0U && !part.contiguous) {
                auto scratch =
                    state.template Ub<float>(BufferLayout::K_SCALE_GATHER + chunk * BufferLayout::K_SCALE_CHUNK_BYTES);
                AscendC::Gather(dst[chunk * FullQuantLayout::PAGE_TOKENS], scratch, offsets, uint32_t{0},
                                part.validTokens);
            }
        }
        state.template Sync<AscendC::HardEvent::V_MTE2>();
    }

    __aicore__ inline void CopyScaleSpan(AscendC::LocalTensor<float> dst, AscendC::GlobalTensor<float> src,
                                         uint32_t count)
    {
        AscendC::DataCopyExtParams copy{1, count * uint32_t{sizeof(float)}, 0, 0, 0};
        AscendC::DataCopyPadExtParams<float> pad{true, 0, static_cast<uint8_t>((8U - count % 8U) % 8U), 0.0f};
        AscendC::DataCopyPad(dst, src, copy, pad);
    }

    template <bool isPaged>
    __aicore__ inline uint64_t ScaleOffset(uint64_t token, uint64_t pageStride, uint32_t head, uint64_t kvStart,
                                           uint64_t totalKvTokens)
    {
        if constexpr (isPaged) {
            return token / FullQuantLayout::PAGE_TOKENS * pageStride + head * uint64_t{FullQuantLayout::PAGE_TOKENS} +
                   token % FullQuantLayout::PAGE_TOKENS;
        }
        return static_cast<uint64_t>(head) * totalKvTokens + kvStart + token;
    }

    // Same 512-column, three-level block reduction as the FP16 epilogue.
    // The last mask covers only valid rows, including GQA tails smaller than eight.
    template <bool IS_MAX, bool full>
    __aicore__ inline void ReduceRows(AscendC::LocalTensor<float> dst, AscendC::LocalTensor<float> scores)
    {
        auto scratch = state.template Ub<float>(BufferLayout::P_INT32);
        if (((full ? FullQuantLayout::KV_TILE : state.columns_) % 64U) == 0U) {
            state.FullMask();
            if constexpr (IS_MAX) {
                AscendC::BlockReduceMax<float, false>(
                    scratch, scores,
                    (full ? BATCH_ROWS : state.rows_) * (full ? FullQuantLayout::KV_TILE : state.columns_) / 64U,
                    uint64_t{0}, 1, 1, 8);
            } else {
                AscendC::BlockReduceSum<float, false>(
                    scratch, scores,
                    (full ? BATCH_ROWS : state.rows_) * (full ? FullQuantLayout::KV_TILE : state.columns_) / 64U,
                    uint64_t{0}, 1, 1, 8);
            }
            AscendC::PipeBarrier<PIPE_V>();
            state.RowMask((full ? FullQuantLayout::KV_TILE : state.columns_) / 8U);
            if constexpr (IS_MAX) {
                AscendC::BlockReduceMax<float, false>(scratch[BATCH_ROWS * 64U], scratch,
                                                      (full ? BATCH_ROWS : state.rows_), uint64_t{0}, 1, 1,
                                                      (full ? FullQuantLayout::KV_TILE : state.columns_) / 64U);
            } else {
                AscendC::BlockReduceSum<float, false>(scratch[BATCH_ROWS * 64U], scratch,
                                                      (full ? BATCH_ROWS : state.rows_), uint64_t{0}, 1, 1,
                                                      (full ? FullQuantLayout::KV_TILE : state.columns_) / 64U);
            }
            AscendC::PipeBarrier<PIPE_V>();
            uint64_t mask = 0;
            const uint32_t count = (full ? BATCH_ROWS : state.rows_) < 8U ? (full ? BATCH_ROWS : state.rows_) : 8U;
            for (uint32_t row = 0; row < count; ++row) {
                mask |= ((uint64_t{1} << ((full ? FullQuantLayout::KV_TILE : state.columns_) / 64U)) - 1U)
                        << (row * 8U);
            }
            AscendC::SetVectorMask<int8_t>(0, mask);
            if constexpr (IS_MAX) {
                AscendC::BlockReduceMax<float, false>(dst, scratch[BATCH_ROWS * 64U],
                                                      ((full ? BATCH_ROWS : state.rows_) + 7U) / 8U, uint64_t{0}, 1, 1,
                                                      8);
            } else {
                AscendC::BlockReduceSum<float, false>(dst, scratch[BATCH_ROWS * 64U],
                                                      ((full ? BATCH_ROWS : state.rows_) + 7U) / 8U, uint64_t{0}, 1, 1,
                                                      8);
            }
        } else {
            // A final 32-column fragment uses a masked two-level per-segment tree.
            for (uint32_t column = 0; column < (full ? FullQuantLayout::KV_TILE : state.columns_); column += 64U) {
                const uint32_t width = (full ? FullQuantLayout::KV_TILE : state.columns_) - column < 64U ?
                                           (full ? FullQuantLayout::KV_TILE : state.columns_) - column :
                                           64U;
                state.RowMask(width);
                if constexpr (IS_MAX) {
                    AscendC::BlockReduceMax<float, false>(scratch, scores[column], (full ? BATCH_ROWS : state.rows_),
                                                          uint64_t{0}, 1, 1,
                                                          (full ? FullQuantLayout::KV_TILE : state.columns_) / 8U);
                } else {
                    AscendC::BlockReduceSum<float, false>(scratch, scores[column], (full ? BATCH_ROWS : state.rows_),
                                                          uint64_t{0}, 1, 1,
                                                          (full ? FullQuantLayout::KV_TILE : state.columns_) / 8U);
                }
                AscendC::PipeBarrier<PIPE_V>();
                uint64_t mask = 0;
                for (uint32_t row = 0;
                     row < ((full ? BATCH_ROWS : state.rows_) < 8U ? (full ? BATCH_ROWS : state.rows_) : 8U); ++row) {
                    mask |= ((uint64_t{1} << (width / 8U)) - 1U) << (row * 8U);
                }
                AscendC::SetVectorMask<int8_t>(0, mask);
                auto result = column == 0U ? dst : scratch[BATCH_ROWS * 64U];
                if constexpr (IS_MAX) {
                    AscendC::BlockReduceMax<float, false>(
                        result, scratch, ((full ? BATCH_ROWS : state.rows_) + 7U) / 8U, uint64_t{0}, 1, 1, 8);
                } else {
                    AscendC::BlockReduceSum<float, false>(
                        result, scratch, ((full ? BATCH_ROWS : state.rows_) + 7U) / 8U, uint64_t{0}, 1, 1, 8);
                }
                AscendC::PipeBarrier<PIPE_V>();
                if (column != 0U) {
                    state.RowMask((full ? BATCH_ROWS : state.rows_));
                    if constexpr (IS_MAX) {
                        AscendC::Max(dst, dst, result, (full ? BATCH_ROWS : state.rows_));
                    } else {
                        AscendC::Add(dst, dst, result, (full ? BATCH_ROWS : state.rows_));
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }
        }
        AscendC::PipeBarrier<PIPE_V>();
        state.FullMask();
    }

    __aicore__ inline bool TryMulExpandedUnionKScale(AscendC::LocalTensor<float> scores, uint32_t slot)
    {
        constexpr uint32_t EXPAND_ROWS = 8U;
        constexpr uint32_t ELEMENTS = EXPAND_ROWS * FullQuantLayout::KV_TILE;
        constexpr uint32_t BYTES = ELEMENTS * sizeof(float);
        constexpr uint32_t LANES = 64U;
        static_assert(BufferLayout::O_ACC + BYTES <= BufferLayout::Q_SCALE);
        constexpr uint32_t BASE = BufferLayout::Q_SCALE - BYTES;
        static_assert(BASE % 32U == 0U);
        static_assert(BATCH_ROWS % EXPAND_ROWS == 0U && FullQuantLayout::KV_TILE % LANES == 0U);

        // Match InitTask's padded O_ACC extent. Only borrow its unused tail for this KV tile.
        const uint32_t paddedRows = (state.totalRows_ + 7U) / 8U * 8U;
        if (state.totalRows_ < 2U * BATCH_ROWS ||
            paddedRows * state.alignedDim_ > (BASE - BufferLayout::O_ACC) / sizeof(float)) {
            return false;
        }

        auto expanded = state.template Ub<float>(BASE);
        if (state.rowOffset_ == 0U) {
            // All row batches in this tile use the same K scales. Copy each stripe to eight rows.
            auto src =
                state.template Ub<uint32_t>(BufferLayout::K_SCALE + slot * FullQuantLayout::KV_TILE * sizeof(float));
            auto dst = expanded.template ReinterpretCast<uint32_t>();
            const AscendC::CopyRepeatParams broadcast(1, 1, FullQuantLayout::KV_TILE / STAT_STRIDE, 0);
            for (uint32_t col = 0; col < FullQuantLayout::KV_TILE; col += LANES) {
                AscendC::Copy(dst[col], src[col], uint64_t{LANES}, EXPAND_ROWS, broadcast);
            }
            AscendC::PipeBarrier<PIPE_V>();
            state.FullMask();
        }
        for (uint32_t offset = 0; offset < ROW_ELEMENTS; offset += ELEMENTS) {
            AscendC::Mul<float, false>(scores[offset], scores[offset], expanded, uint64_t{0}, ELEMENTS / LANES,
                                       AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        }
        return true;
    }

    template <bool full, bool unionRows = false>
    __aicore__ inline void SoftmaxRows(AscendC::LocalTensor<float> scores, const Tile& tile, uint32_t round,
                                       uint32_t slot, float attentionScale)
    {
        auto reduceMax = state.template Ub<float>(BufferLayout::REDUCE_MAX);
        auto reduceSum = state.template Ub<float>(BufferLayout::REDUCE_SUM);
        auto scratch = state.template Ub<float>(BufferLayout::P_INT32);
        auto maximum = state.template Ub<float>(BufferLayout::RUNNING_MAX + state.rowOffset_ * sizeof(float));
        auto sum = state.template Ub<float>(BufferLayout::RUNNING_SUM + state.rowOffset_ * sizeof(float));
        auto alpha = state.template Ub<float>(BufferLayout::ALPHA +
                                              (round % FullQuantLayout::STAGES) * BufferLayout::ALPHA_SLOT_BYTES +
                                              state.rowOffset_ * STAT_STRIDE * sizeof(float));
        auto broadcast = scratch[BATCH_ROWS * 72U];
        auto packedAlpha = scratch[BATCH_ROWS * 80U];
        // Initialize reduction padding; scaled Q is cached across KV tiles.
        AscendC::Duplicate(packedAlpha, 0.0f, BATCH_ROWS * 2U);
        // Union compares one full FP32 vector, including padding beyond the active rows.
        AscendC::Duplicate(reduceMax, 0.0f, unionRows ? UNION_MASK_LANES : BATCH_ROWS);
        AscendC::PipeBarrier<PIPE_V>();
        auto broadcastQ = state.template Ub<float>(Q_BROADCAST + state.rowOffset_ * STAT_STRIDE * sizeof(float));
        state.FullMask();
        bool usedExpandedK = false;
        if constexpr (full && unionRows) {
            usedExpandedK = TryMulExpandedUnionKScale(scores, slot);
        }
        if (!usedExpandedK) {
            for (uint32_t column = 0; column < (full ? FullQuantLayout::KV_TILE : state.columns_); column += 64) {
                if constexpr (!full) {
                    state.RowMask((full ? FullQuantLayout::KV_TILE : state.columns_) - column < 64U ?
                                      (full ? FullQuantLayout::KV_TILE : state.columns_) - column :
                                      64U);
                }
                AscendC::Mul<float, false>(
                    scores[column], scores[column],
                    state.template Ub<float>(BufferLayout::K_SCALE +
                                             slot * FullQuantLayout::KV_TILE * sizeof(float))[column],
                    uint64_t{0}, (full ? BATCH_ROWS : state.rows_),
                    AscendC::BinaryRepeatParams(1, 1, 1, (full ? FullQuantLayout::KV_TILE : state.columns_) / 8U,
                                                (full ? FullQuantLayout::KV_TILE : state.columns_) / 8U, 0));
            }
        }
        if (state.pageScaleEvents_)
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(slot);
        if constexpr (full && unionRows) {
            // Each row has eight identical Q scales. Expand each to one 32-byte block
            // per 64 scores. The first 4 KiB of scratch is free until ReduceRows.
            static_assert(FullQuantLayout::KV_TILE == STAT_STRIDE * UNION_MASK_LANES);
            constexpr uint32_t REPEATS = BATCH_ROWS * STAT_STRIDE;
            static_assert(REPEATS * STAT_STRIDE <= BATCH_ROWS * 64U);
            AscendC::Brcb(scratch.template ReinterpretCast<uint32_t>(), broadcastQ.template ReinterpretCast<uint32_t>(),
                          BATCH_ROWS, AscendC::BrcbRepeatParams(1, STAT_STRIDE));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul<float, false>(scores, scores, scratch, uint64_t{0}, REPEATS,
                                       AscendC::BinaryRepeatParams(1, 1, 0, 8, 8, 1));
        } else {
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t column = 0; column < (full ? FullQuantLayout::KV_TILE : state.columns_); column += 64) {
                if constexpr (!full) {
                    state.RowMask((full ? FullQuantLayout::KV_TILE : state.columns_) - column < 64U ?
                                      (full ? FullQuantLayout::KV_TILE : state.columns_) - column :
                                      64U);
                }
                AscendC::Mul<float, false>(
                    scores[column], scores[column], broadcastQ, uint64_t{0}, (full ? BATCH_ROWS : state.rows_),
                    AscendC::BinaryRepeatParams(1, 1, 0, (full ? FullQuantLayout::KV_TILE : state.columns_) / 8U,
                                                (full ? FullQuantLayout::KV_TILE : state.columns_) / 8U, 1));
            }
        }
        AscendC::PipeBarrier<PIPE_V>();
        if constexpr (unionRows) {
            ApplyUnionMask(scores);
        } else {
            // One masked vector fill per affected 64-token segment, repeated over all rows.
            for (uint32_t page = 0;
                 page * FullQuantLayout::PAGE_TOKENS < (full ? FullQuantLayout::KV_TILE : state.columns_); ++page) {
                for (uint32_t column = 0;
                     column < FullQuantLayout::PAGE_TOKENS &&
                     page * FullQuantLayout::PAGE_TOKENS + column < (full ? FullQuantLayout::KV_TILE : state.columns_);
                     column += 64) {
                    const uint32_t valid = tile.pages[page].validTokens;
                    if (valid < column + 64) {
                        const uint32_t first = valid > column ? valid - column : 0;
                        const uint32_t remaining = (full ? FullQuantLayout::KV_TILE : state.columns_) -
                                                   page * FullQuantLayout::PAGE_TOKENS - column;
                        const uint64_t active = remaining >= 64U ? ~uint64_t{0} : ((uint64_t{1} << remaining) - 1U);
                        uint64_t mask[2] = {(~uint64_t{0} << first) & active, 0};
                        AscendC::Duplicate(scores[page * FullQuantLayout::PAGE_TOKENS + column], -3.402823466e38f, mask,
                                           (full ? BATCH_ROWS : state.rows_), 1,
                                           (full ? FullQuantLayout::KV_TILE : state.columns_) / 8U);
                    }
                }
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
        ReduceRows<true, full>(reduceMax, scores);
        state.RowMask((full ? BATCH_ROWS : state.rows_));
        if (round != 0U) {
            AscendC::Max<float, false>(reduceMax, maximum, reduceMax, uint64_t{0}, 1,
                                       AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
        }
        auto expMax = reduceMax;
        if constexpr (unionRows) {
            // Keep the running max unchanged. For rows empty across all tiles so far,
            // subtract zero so masked scores exponentiate to zero instead of exp(MIN - MIN).
            // Max reduction scratch and reduceSum are free until the sum reduction.
            auto visible = scratch.template ReinterpretCast<uint8_t>();
            expMax = reduceSum;
            state.FullMask();
            AscendC::CompareScalar(visible, reduceMax, UNION_MASKED_SCORE, AscendC::CMPMODE::GT, UNION_MASK_LANES);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Select(expMax, visible, reduceMax, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, BATCH_ROWS);
            AscendC::PipeBarrier<PIPE_V>();
            state.RowMask(state.rows_);
        }
        if (round == 0) {
            AscendC::Duplicate(packedAlpha, 0.0f, BATCH_ROWS);
        } else {
            AscendC::Sub<float, false>(packedAlpha, maximum, expMax, uint64_t{0}, 1,
                                       AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp<float, false>(packedAlpha, packedAlpha, uint64_t{0}, 1,
                                       AscendC::UnaryRepeatParams(1, 1, 8, 8));
        }
        AscendC::PipeBarrier<PIPE_V>();
        state.FullMask();
        // Keep the existing three alpha versions and 32-byte row stride for PV consumers.
        AscendC::Brcb(alpha.template ReinterpretCast<uint32_t>(), packedAlpha.template ReinterpretCast<uint32_t>(),
                      BATCH_ROWS / 8U, AscendC::BrcbRepeatParams(1, 8));
        AscendC::Brcb(broadcast.template ReinterpretCast<uint32_t>(), expMax.template ReinterpretCast<uint32_t>(),
                      BATCH_ROWS / 8U, AscendC::BrcbRepeatParams(1, 8));
        AscendC::DataCopy(maximum, reduceMax, BATCH_ROWS);
        AscendC::PipeBarrier<PIPE_V>();
        state.FullMask();
        for (uint32_t column = 0; column < (full ? FullQuantLayout::KV_TILE : state.columns_); column += 64) {
            if constexpr (!full) {
                state.RowMask((full ? FullQuantLayout::KV_TILE : state.columns_) - column < 64U ?
                                  (full ? FullQuantLayout::KV_TILE : state.columns_) - column :
                                  64U);
            }
            AscendC::Sub<float, false>(
                scores[column], scores[column], broadcast, uint64_t{0}, (full ? BATCH_ROWS : state.rows_),
                AscendC::BinaryRepeatParams(1, 1, 0, (full ? FullQuantLayout::KV_TILE : state.columns_) / 8U,
                                            (full ? FullQuantLayout::KV_TILE : state.columns_) / 8U, 1));
        }
        AscendC::PipeBarrier<PIPE_V>();
        state.FullMask();
        AscendC::Exp(scores, scores,
                     (full ? BATCH_ROWS : state.rows_) * (full ? FullQuantLayout::KV_TILE : state.columns_));
        AscendC::PipeBarrier<PIPE_V>();
        ReduceRows<false, full>(reduceSum, scores);
        state.RowMask((full ? BATCH_ROWS : state.rows_));
        if (round == 0U) {
            AscendC::DataCopy(sum, reduceSum, BATCH_ROWS);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            AscendC::Mul<float, false>(sum, sum, packedAlpha, uint64_t{0}, 1,
                                       AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<float, false>(sum, sum, reduceSum, uint64_t{0}, 1,
                                       AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
        }
        state.FullMask();
    }

    __aicore__ inline void Quantize(AscendC::LocalTensor<float> weights, AscendC::LocalTensor<int8_t> dst,
                                    uint32_t elements)
    {
        AscendC::Muls(weights, weights, state.pScale_, elements);
        AscendC::PipeBarrier<PIPE_V>();
        // Exp(S-rowMax) is in [0,1]; scales in [0,127] need no clipping.
        if (state.pScale_ < 0.0f || state.pScale_ > 127.0f) {
            AscendC::Mins(weights, weights, 127.0f, elements);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(weights, weights, 0.0f, elements);
            AscendC::PipeBarrier<PIPE_V>();
        }
        // Reuse the existing wide-row FP32 rounding path for every row tile.
        // Clipped probabilities are in [0,127], so the rounded values are exact in FP16/INT8.
        auto halfValue = state.template Ub<half>(BufferLayout::P_FP16);
        // Integer and half-integer boundaries in [0,127] are exact, even-significand half values.
        // Round-to-odd preserves the side of each boundary until the final nearest-even conversion.
        AscendC::Cast(halfValue, weights, AscendC::RoundMode::CAST_ODD, elements);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(dst, halfValue, AscendC::RoundMode::CAST_RINT, elements);
    }
};

} // namespace GbsaKernelArch22::Int8

#endif
