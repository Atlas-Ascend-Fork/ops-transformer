/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSA_BLOCK_EPILOGUE_PREPARE_KV_MXFP8_UNION_ARCH35_HPP
#define GBSA_BLOCK_EPILOGUE_PREPARE_KV_MXFP8_UNION_ARCH35_HPP

#include "../../../attn_infra/arch/gbsa_resource.hpp"
#include "../../../attn_infra/epilogue/gbsa_epilogue_dispatch_policy.hpp"
#include "../../../attn_infra/epilogue/block/gbsa_block_epilogue_arch35_utils.hpp"
#include "../../../arch35/gbsa_layout_utils.hpp"
#include "../../gemm/tile_common/gbsa_build_kv_records_mxfp8.hpp"

namespace NpuArch::Epilogue::Block {

template <bool PAGED_CACHE_FLAG_, bool RESIDUAL_BLOCK_FLAG_, bool PreserveSparseOrder = false>
class PrepareMxfp8UnionOffsets {
public:
    using ArchTag = Arch::AtlasA5;
    static constexpr bool PAGED_CACHE_FLAG = PAGED_CACHE_FLAG_;
    static constexpr bool RESIDUAL_BLOCK_FLAG = RESIDUAL_BLOCK_FLAG_;
    static constexpr uint32_t COPY_ALIGNMENT = 16U;

    __aicore__ inline PrepareMxfp8UnionOffsets(Arch::Resource<ArchTag>& resource, UBufTileHelper& uBufTileHelper,
                                               uint32_t tileSize, uint32_t l1TileN, uint32_t blockY, uint32_t pageSize,
                                               uint64_t tokenStride, uint64_t kPageStride, uint64_t vPageStride,
                                               uint64_t kScalePageStride, uint32_t runtimeTokenBytes)
        : tileSize_(tileSize),
          l1TileN_(l1TileN),
          blockY_(blockY),
          pageSize_(pageSize),
          tokenStride_(tokenStride),
          kPageStride_(kPageStride),
          vPageStride_(vPageStride),
          kScalePageStride_(kScalePageStride),
          tokenBytes_(runtimeTokenBytes)
    {
        groupWords_ = GbsaKernelArch35::Mxfp8Descriptor::GroupWords(l1TileN_, blockY_, PAGED_CACHE_FLAG);
        recordsBufMask_ = uBufTileHelper.kvOffsetUbBufNum - 1U;
        for (uint32_t i = 0; i < uBufTileHelper.kvOffsetUbBufNum; ++i) {
            recordsBuf_[i] = resource.ubBuf.template GetBufferByByte<uint64_t>(uBufTileHelper.maskStartOffset +
                                                                               i * groupWords_ * sizeof(uint64_t));
        }
    }

    template <bool SeparatePages = false, class Consumer>
    __aicore__ inline void operator()(AscendC::GlobalTensor<uint64_t> info,
                                      const __gm__ int32_t* __restrict__ sparseIdx,
                                      const __gm__ int32_t* __restrict__ blockTable, uint32_t tileIdx,
                                      uint32_t tileTokens, uint32_t explicitCount, uint32_t residualId,
                                      Consumer& consumer)
    {
        (void)residualId;
        if constexpr (PAGED_CACHE_FLAG) {
            if constexpr (SeparatePages) {
                Build<false>(info, sparseIdx, blockTable, tileIdx, tileTokens, explicitCount, consumer);
                return;
            }
            if (kPageStride_ != vPageStride_ || kPageStride_ / 32U != kScalePageStride_) {
                Build<false>(info, sparseIdx, blockTable, tileIdx, tileTokens, explicitCount, consumer);
                return;
            }
        }
        Build<PAGED_CACHE_FLAG>(info, sparseIdx, blockTable, tileIdx, tileTokens, explicitCount, consumer);
    }

private:
    template <uint32_t B, class C>
    __aicore__ inline uint32_t PanelRecords(const __gm__ int32_t* ids, const __gm__ int32_t* table,
                                            __ubuf__ uint64_t* records, uint32_t blocks, uint32_t rows, uint64_t stride,
                                            uint64_t pitch, C& consumer)
    {
        if (blocks * B == 128U && consumer.template BeginWindow<B>(ids, blocks)) {
            const auto count = Gemm::Tile::BuildFullPagedKvRecordsUnion<128U, B, true>(ids, table, records, blocks,
                                                                                       rows, stride, pitch, consumer);
            consumer.template FinishWindow<B>(ids, blocks, records, count);
            return count;
        }
        return EmitUnionUniform<B>(ids, table, records, blocks, consumer);
    }

    // Each operand has its own page pitch. The order of emitted rows must
    // agree with the token columns in exactMask, even on a shuffled page table.
    template <uint32_t BlockRows, class Consumer>
    __aicore__ inline uint32_t BuildUnionStridedGroup(const __gm__ int32_t* ids, const __gm__ int32_t* pages,
                                                      __ubuf__ uint64_t* records, uint32_t blocks, Consumer& consumer)
    {
        constexpr uint32_t blocksPerPage = 128U / BlockRows;
        if (blocks == blocksPerPage && consumer.template BeginWindow<BlockRows>(ids, blocks)) {
            const uint32_t count = EmitUnionStridedGroup<BlockRows>(ids, pages, records, blocks, consumer);
            if (count != 0U) {
                return count;
            }
        }
        return EmitUnionUniform<BlockRows>(ids, pages, records, blocks, consumer);
    }

    template <uint32_t BlockRows, class Consumer>
    __aicore__ inline uint32_t EmitUnionUniform(const __gm__ int32_t* ids, const __gm__ int32_t* pages,
                                                __ubuf__ uint64_t* records, uint32_t blocks, Consumer& consumer)
    {
        constexpr uint32_t blocksPerPage = 128U / BlockRows;
        // Cube already checks for two adjacent compatible ND2NZ records.
        // Emit independent page offsets and the corresponding scale in order.
        constexpr uint32_t header = GbsaKernelArch35::Mxfp8Descriptor::HEADER_WORDS;
        constexpr uint32_t words = GbsaKernelArch35::Mxfp8Descriptor::RECORD_WORDS;
        records[1] = (static_cast<uint64_t>(BlockRows) << 32U) | words;
        const uint64_t blockBytes = static_cast<uint64_t>(BlockRows) * tokenBytes_;
        for (uint32_t j = 0; j < blocks; ++j) {
            const uint32_t id = static_cast<uint32_t>(ids[j]);
            const uint64_t page = static_cast<uint32_t>(pages[id / blocksPerPage]);
            const uint64_t inner = (id % blocksPerPage) * blockBytes;
            consumer.template Record<BlockRows>(page * (kScalePageStride_ * 32U) + inner, BlockRows, 0U, 1U);
            const uint32_t word = header + j * words;
            records[word] = page * kPageStride_ + inner;
            records[word + 1U] = page * vPageStride_ + inner;
        }
        return blocks;
    }

    template <uint32_t BlockRows, class Consumer>
    __aicore__ inline uint32_t EmitUnionStridedGroup(const __gm__ int32_t* ids, const __gm__ int32_t* pages,
                                                     __ubuf__ uint64_t* records, uint32_t blocks, Consumer& consumer)
    {
        constexpr uint32_t blocksPerPage = 128U / BlockRows;
        // The caller verified contiguous token rows, independent of the three page pitches.
        const uint64_t blockBytes = static_cast<uint64_t>(BlockRows) * tokenBytes_;
        uint32_t count = 0;
        uint32_t pendingRows = 0;
        uint32_t cachedPage = 0xFFFFFFFFU;
        uint64_t keyBase = 0, valueBase = 0, scaleBase = 0;
        uint64_t key = 0, value = 0;
        auto emit = [&](uint32_t matrices, uint64_t keyStride, uint64_t valueStride) __aicore__ {
            const uint32_t word = GbsaKernelArch35::Mxfp8Descriptor::HEADER_WORDS +
                                  count * GbsaKernelArch35::Mxfp8Descriptor::CAPACITY_RECORD_WORDS;
            const uint64_t meta = (static_cast<uint64_t>(pendingRows) << 1U) | (matrices - 1U);
            records[word] = key;
            records[word + 1U] = value;
            records[word + 2U] = (keyStride << 32U) | meta;
            records[word + 3U] = (valueStride << 32U) | meta;
            ++count;
        };
        for (uint32_t index = 0; index < blocks; ++index) {
            const uint32_t id = static_cast<uint32_t>(ids[index]);
            const uint32_t logical = id / blocksPerPage;
            const uint64_t inner = (id % blocksPerPage) * blockBytes;
            if (logical != cachedPage) {
                const uint64_t page = static_cast<uint32_t>(pages[logical]);
                keyBase = page * kPageStride_;
                valueBase = page * vPageStride_;
                scaleBase = page * (kScalePageStride_ * 32U);
                if (!consumer.StageScalePage(logical, scaleBase)) {
                    // Stop at the first escape and replay the whole group in sparse order.
                    consumer.DrainWindow();
                    return 0U;
                }
                cachedPage = logical;
            }
            const uint64_t nextKey = keyBase + inner;
            const uint64_t nextValue = valueBase + inner;
            if (pendingRows != 0U) {
                const uint64_t keyStride = nextKey - key;
                const uint64_t valueStride = nextValue - value;
                const uint64_t span = static_cast<uint64_t>(pendingRows) * tokenBytes_;
                if (keyStride == span && valueStride == span) {
                    pendingRows += BlockRows;
                    continue;
                }
                if (pendingRows == BlockRows && keyStride >= span && valueStride >= span &&
                    (keyStride | valueStride) <= 0xFFFFFFFFULL && ((keyStride | valueStride) % COPY_ALIGNMENT) == 0U) {
                    emit(2U, keyStride, valueStride);
                    pendingRows = 0;
                    continue;
                }
                emit(1U, 0U, 0U);
            }
            key = nextKey;
            value = nextValue;
            pendingRows = BlockRows;
        }
        if (pendingRows != 0U) {
            emit(1U, 0U, 0U);
        }
        if (!consumer.CommitWindow(ids, blocks)) {
            return 0U;
        }
        return count;
    }

    template <bool compactPaged, class Consumer>
    __aicore__ inline void Build(AscendC::GlobalTensor<uint64_t> info, const __gm__ int32_t* __restrict__ sparseIdx,
                                 const __gm__ int32_t* __restrict__ blockTable, uint32_t tileIdx, uint32_t tileTokens,
                                 uint32_t explicitCount, Consumer& consumer)
    {
        // Independent page pitches use [K offset, V offset, K meta, V meta].
        // With shared addressing one [offset, meta] describes both operands.
        constexpr uint32_t recordWords = PAGED_CACHE_FLAG && !compactPaged ?
                                             GbsaKernelArch35::Mxfp8Descriptor::CAPACITY_RECORD_WORDS :
                                             GbsaKernelArch35::Mxfp8Descriptor::RECORD_WORDS;
        const uint32_t groupNum = (tileTokens + l1TileN_ - 1U) / l1TileN_;
        for (uint32_t groupIdx = AscendC::GetSubBlockIdx(); groupIdx < groupNum; groupIdx += 2U) {
            // Alternate across actual groups, including groups in successive tiles/tasks.
            // Only wait when reusing this half; the other half may still be copying.
            const auto eventId = static_cast<event_t>(EVENT_ID5 + recordsBufIdx_);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(eventId);
            auto records_ = recordsBuf_[recordsBufIdx_];
            auto records = reinterpret_cast<__ubuf__ uint64_t*>(records_.GetPhyAddr());
            auto groupInfo = info[groupIdx * groupWords_];
            const uint32_t groupBegin = groupIdx * l1TileN_;
            const uint32_t groupTokens = min(l1TileN_, tileTokens - groupBegin);
            const uint32_t compactBegin = tileIdx * tileSize_ + groupBegin;
            consumer.BeginGroup(groupIdx, groupTokens);
            bool fullRecords = false;
            uint32_t inner = compactBegin % blockY_;
            uint32_t count = 0;
            uint32_t dealtLenAccum = 0;
            uint32_t previousLen = 0;
            uint32_t previousPage = 0;
            uint32_t previousPageEnd = 0;
            uint64_t previousOffset = 0;
            uint64_t previousVOffset = 0;
            if constexpr (!PAGED_CACHE_FLAG) {
                const uint32_t firstBlock = compactBegin / blockY_;
                const uint32_t blocks = groupTokens / blockY_;
                if (tokenStride_ == tokenBytes_ && inner == 0 && blocks * blockY_ == groupTokens &&
                    firstBlock + blocks <= explicitCount) {
                    if (blockY_ == 4U) {
                        count = Gemm::Tile::BuildFullKvRecordsRuntime<4U>(sparseIdx + firstBlock, records,
                                                                          groupTokens / 4U, 4U, consumer, tokenBytes_);
                    } else if (blockY_ == 8U) {
                        count = Gemm::Tile::BuildFullKvRecordsRuntime<8U>(sparseIdx + firstBlock, records,
                                                                          groupTokens / 8U, 8U, consumer, tokenBytes_);
                    } else if (blockY_ == 16U) {
                        count = Gemm::Tile::BuildFullKvRecordsRuntime<16U>(
                            sparseIdx + firstBlock, records, groupTokens / 16U, 16U, consumer, tokenBytes_);
                    } else {
                        count = Gemm::Tile::BuildFullKvRecordsRuntime<>(sparseIdx + firstBlock, records, blocks,
                                                                        blockY_, consumer, tokenBytes_);
                    }
                    fullRecords = true;
                    dealtLenAccum = groupTokens;
                }
            }
            if constexpr (PAGED_CACHE_FLAG) {
                records[1] = recordWords;
            }
            if constexpr (PAGED_CACHE_FLAG && !compactPaged) {
                const uint32_t first = compactBegin / blockY_;
                const uint32_t blocks = groupTokens / blockY_;
                if (pageSize_ == 128U && tokenStride_ == tokenBytes_ && inner == 0U &&
                    blocks * blockY_ == groupTokens && first + blocks <= explicitCount) {
                    if (blockY_ == 4U) {
                        count = BuildUnionStridedGroup<4U>(sparseIdx + first, blockTable, records, blocks, consumer);
                    } else if (blockY_ == 8U) {
                        count = BuildUnionStridedGroup<8U>(sparseIdx + first, blockTable, records, blocks, consumer);
                    } else if (blockY_ == 16U) {
                        count = BuildUnionStridedGroup<16U>(sparseIdx + first, blockTable, records, blocks, consumer);
                    }
                    if (count != 0U) {
                        dealtLenAccum = groupTokens;
                    }
                }
            }
            if (compactPaged &&
                (tokenBytes_ == 96U || tokenBytes_ == 128U || tokenBytes_ == 192U || tokenBytes_ == 256U)) {
                const uint32_t firstBlock = compactBegin / blockY_;
                const uint32_t blocks = groupTokens / blockY_;
                if (pageSize_ == 128U && (blockY_ == 2U || blockY_ == 4U || blockY_ == 8U || blockY_ == 16U) &&
                    inner == 0U && blocks * blockY_ == groupTokens && firstBlock + blocks <= explicitCount) {
                    if (tokenStride_ == tokenBytes_ && blockY_ == 4U) {
                        count = PanelRecords<4U>(sparseIdx + firstBlock, blockTable, records, groupTokens / 4U, 4U,
                                                 tokenStride_, kPageStride_, consumer);
                    } else if (tokenStride_ == tokenBytes_ && blockY_ == 8U) {
                        count = PanelRecords<8U>(sparseIdx + firstBlock, blockTable, records, groupTokens / 8U, 8U,
                                                 tokenStride_, kPageStride_, consumer);
                    } else if (tokenStride_ == tokenBytes_ && blockY_ == 16U) {
                        count = PanelRecords<16U>(sparseIdx + firstBlock, blockTable, records, groupTokens / 16U, 16U,
                                                  tokenStride_, kPageStride_, consumer);
                    } else {
                        count = Gemm::Tile::BuildFullPagedKvRecordsUnion<128U, 0U, false>(
                            sparseIdx + firstBlock, blockTable, records, blocks, blockY_, tokenStride_, kPageStride_,
                            consumer);
                    }
                    fullRecords = true;
                    dealtLenAccum = groupTokens;
                }
            }
            for (uint32_t blockIdx = compactBegin / blockY_; dealtLenAccum < groupTokens; ++blockIdx) {
                const uint32_t rows = min(blockY_ - inner, groupTokens - dealtLenAccum);
                const int32_t blockId = sparseIdx[blockIdx];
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
                        if constexpr (!compactPaged) {
                            vOffset = static_cast<uint64_t>(page) * vPageStride_;
                        }
                        token = pageInner;
                    }
                    kOffset += token * tokenStride_;
                    if constexpr (!compactPaged) {
                        vOffset += token * tokenStride_;
                    }
                    const uint32_t word = GbsaKernelArch35::Mxfp8Descriptor::HEADER_WORDS + count * recordWords;
                    if constexpr (PAGED_CACHE_FLAG) {
                        const bool forward = kOffset >= previousOffset;
                        const uint64_t kStride = forward ? kOffset - previousOffset : previousOffset - kOffset;
                        const uint64_t vStride =
                            vOffset >= previousVOffset ? vOffset - previousVOffset : previousVOffset - vOffset;
                        if (previousLen != 0U && page == previousPage && pageInner == previousPageEnd) {
                            // Within one physical page both K and V use tokenStride_.
                            // Extend an unpaired run without changing valid token order.
                            previousLen += len;
                            records[word - (compactPaged ? 1U : 2U)] = static_cast<uint64_t>(previousLen) << 1U;
                            if constexpr (!compactPaged) {
                                records[word - 1U] = static_cast<uint64_t>(previousLen) << 1U;
                            }
                        } else if (previousLen == blockY_ && len == blockY_ && forward &&
                                   (!compactPaged || kStride >= len * tokenStride_) &&
                                   (compactPaged || vOffset >= previousVOffset) && kStride <= 0xFFFFFFFFULL &&
                                   kStride % COPY_ALIGNMENT == 0U &&
                                   (compactPaged || (vStride <= 0xFFFFFFFFULL && vStride % COPY_ALIGNMENT == 0U))) {
                            records[word - (compactPaged ? 1U : 2U)] =
                                (kStride << 32U) | (static_cast<uint64_t>(len) << 1U) | 1U;
                            if constexpr (!compactPaged) {
                                records[word - 1U] = (vStride << 32U) | (static_cast<uint64_t>(len) << 1U) | 1U;
                            }
                            if constexpr (compactPaged) {
                                consumer.Record(previousOffset, len, kStride, 2U);
                            } else {
                                RecordPageScale(consumer, previousPage, previousOffset, len);
                                RecordPageScale(consumer, page, kOffset, len);
                            }
                            previousLen = 0;
                        } else {
                            if (previousLen != 0U) {
                                if constexpr (compactPaged) {
                                    consumer.Record(previousOffset, previousLen, 0U, 1U);
                                } else {
                                    RecordPageScale(consumer, previousPage, previousOffset, previousLen);
                                }
                            }
                            records[word] = kOffset;
                            if constexpr (compactPaged) {
                                records[word + 1U] = static_cast<uint64_t>(len) << 1U;
                            } else {
                                records[word + 1U] = vOffset;
                                records[word + 2U] = static_cast<uint64_t>(len) << 1U;
                                records[word + 3U] = static_cast<uint64_t>(len) << 1U;
                            }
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
            if constexpr (PAGED_CACHE_FLAG) {
                if (previousLen != 0U) {
                    if constexpr (compactPaged) {
                        consumer.Record(previousOffset, previousLen, 0U, 1U);
                    } else {
                        RecordPageScale(consumer, previousPage, previousOffset, previousLen);
                    }
                }
                fullRecords = true; // Every finalized K record has already issued its scale copy.
            }
            consumer.EndGroup(records, count, fullRecords);
            records[0] = count;
            const uint32_t actualWords =
                PAGED_CACHE_FLAG && !compactPaged ? static_cast<uint32_t>(records[1]) : recordWords;
            const uint32_t copyWords =
                (GbsaKernelArch35::Mxfp8Descriptor::HEADER_WORDS + count * actualWords + 3U) / 4U * 4U;
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(eventId);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(eventId);
            AscendC::DataCopy(groupInfo, records_, copyWords);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(eventId);
            recordsBufIdx_ ^= recordsBufMask_;
        }
    }

    template <class Consumer>
    __aicore__ inline void RecordPageScale(Consumer& consumer, uint32_t page, uint64_t kOffset, uint32_t rows)
    {
        const uint64_t withinPage = kOffset - static_cast<uint64_t>(page) * kPageStride_;
        consumer.Record(withinPage, rows, 0U, 1U, static_cast<uint64_t>(page) * kScalePageStride_);
    }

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
    uint64_t kScalePageStride_;
    uint32_t tokenBytes_; // Per-head width D, not the uint64_t interleaved token stride.
};

} // namespace NpuArch::Epilogue::Block

#endif // GBSA_BLOCK_EPILOGUE_PREPARE_KV_MXFP8_UNION_ARCH35_HPP
