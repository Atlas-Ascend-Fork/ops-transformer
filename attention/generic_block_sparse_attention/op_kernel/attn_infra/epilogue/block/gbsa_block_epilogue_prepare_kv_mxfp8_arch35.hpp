/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSA_BLOCK_EPILOGUE_PREPARE_KV_MXFP8_ARCH35_HPP
#define GBSA_BLOCK_EPILOGUE_PREPARE_KV_MXFP8_ARCH35_HPP

#include "../../../attn_infra/arch/gbsa_resource.hpp"
#include "../../../attn_infra/epilogue/gbsa_epilogue_dispatch_policy.hpp"
#include "../../../attn_infra/epilogue/block/gbsa_block_epilogue_arch35_utils.hpp"
#include "../../../arch35/gbsa_layout_utils.hpp"
#include "../../gemm/tile_common/gbsa_build_kv_records_mxfp8.hpp"

namespace NpuArch::Epilogue::Block {

template <bool PAGED_CACHE_FLAG_, bool RESIDUAL_BLOCK_FLAG_>
class PrepareMxfp8FullOffsets {
public:
    using ArchTag = Arch::AtlasA5;
    static constexpr bool PAGED_CACHE_FLAG = PAGED_CACHE_FLAG_;
    static constexpr bool RESIDUAL_BLOCK_FLAG = RESIDUAL_BLOCK_FLAG_;
    // Preserve the source descriptor policy's pair-alignment rule.
    static constexpr uint32_t COPY_ALIGNMENT = 16U;

    __aicore__ inline PrepareMxfp8FullOffsets(Arch::Resource<ArchTag>& resource, UBufTileHelper& uBufTileHelper,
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
        // The mask reservation is unused by the current sparse softmax path.
        groupWords_ = GbsaKernelArch35::Mxfp8Descriptor::GroupWords(l1TileN_, blockY_, PAGED_CACHE_FLAG);
        recordsBufMask_ = uBufTileHelper.kvOffsetUbBufNum - 1U;
        for (uint32_t i = 0; i < uBufTileHelper.kvOffsetUbBufNum; ++i) {
            recordsBuf_[i] = resource.ubBuf.template GetBufferByByte<uint64_t>(uBufTileHelper.maskStartOffset +
                                                                               i * groupWords_ * sizeof(uint64_t));
        }
    }

    __aicore__ inline void operator()(AscendC::GlobalTensor<uint64_t> info,
                                      const __gm__ int32_t* __restrict__ sparseIdx,
                                      const __gm__ int32_t* __restrict__ blockTable, uint32_t tileIdx,
                                      uint32_t tileTokens, uint32_t explicitCount, uint32_t residualId)
    {
        Gemm::Tile::KvRecordsOnly consumer;
        (*this)(info, sparseIdx, blockTable, tileIdx, tileTokens, explicitCount, residualId, consumer);
    }

    template <bool SeparatePages = false, class Consumer>
    __aicore__ inline void operator()(AscendC::GlobalTensor<uint64_t> info,
                                      const __gm__ int32_t* __restrict__ sparseIdx,
                                      const __gm__ int32_t* __restrict__ blockTable, uint32_t tileIdx,
                                      uint32_t tileTokens, uint32_t explicitCount, uint32_t residualId,
                                      Consumer& consumer)
    {
        if constexpr (PAGED_CACHE_FLAG && SeparatePages) {
            BuildStridedPaged(info, sparseIdx, blockTable, tileIdx, tileTokens, explicitCount, residualId, consumer);
        } else {
            BuildCompact(info, sparseIdx, blockTable, tileIdx, tileTokens, explicitCount, residualId, consumer);
        }
    }

private:
    // Resolve each selected span directly against independent PA page pitches.
    // Records use [K offset, K meta, V offset, V meta] so offset and meta stay
    // adjacent for AIC pair loads (LDP.b64), and K-scale preserves paired copies.
    // Scale addresses are stored in K-byte units (1 E8M0 scale byte == 32 K bytes)
    // so intra-page tokenStride offsets match K/V directly before consumer / 32U.
    template <class Consumer>
    struct PagePitchWriter {
        struct Address {
            uint64_t key;
            uint64_t value;
            uint64_t scaleKeyBytes;
        };

        Consumer& consumer;
        uint64_t keyPage;
        uint64_t valuePage;
        uint64_t scalePageKeyBytes;
        uint64_t tokenStride;
        __ubuf__ uint64_t* keyRecords = nullptr;
        uint32_t count = 0;
        uint32_t pendingRows = 0;
        uint32_t previousPage = 0;
        uint32_t previousEnd = 0;
        uint64_t logicalPage = ~0ULL;
        uint32_t physicalPage = 0;
        Address pageBase{};
        Address pending{};
        typename Consumer::FullBlockCopy fullBlockCopy{};

        __aicore__ inline void BeginGroup(uint32_t group, uint32_t rows, __ubuf__ uint64_t* records)
        {
            consumer.BeginGroup(group, rows);
            keyRecords = records;
            count = 0;
            pendingRows = 0;
            logicalPage = ~0ULL;
        }

        __aicore__ inline void ResolvePage(uint64_t logical, const __gm__ int32_t* pages)
        {
            if (logical == logicalPage) {
                return;
            }
            logicalPage = logical;
            physicalPage = static_cast<uint32_t>(pages[logical]);
            const uint64_t page = physicalPage;
            pageBase = {page * keyPage, page * valuePage, page * scalePageKeyBytes};
        }

        template <uint32_t BlockRows>
        __aicore__ inline void RecordScale(uint64_t scaleOffsetKeyBytes, uint32_t rows, uint64_t scaleStrideKeyBytes,
                                           uint32_t matrices)
        {
            if constexpr (BlockRows == 0U) {
                consumer.Record(scaleOffsetKeyBytes, rows, scaleStrideKeyBytes, matrices);
            } else {
                consumer.template RecordFullBlocks<BlockRows>(scaleOffsetKeyBytes, rows, scaleStrideKeyBytes, matrices,
                                                              fullBlockCopy);
            }
        }

        __aicore__ inline void Write(const Address& source, uint32_t rows, uint64_t keyStride, uint64_t valueStride,
                                     uint32_t matrices)
        {
            const uint32_t word = GbsaKernelArch35::Mxfp8Descriptor::HEADER_WORDS +
                                  count * GbsaKernelArch35::Mxfp8Descriptor::CAPACITY_RECORD_WORDS;
            ++count;
            keyRecords[word] = source.key;
            keyRecords[word + 1U] = Gemm::Tile::EncodeMxfp8Meta(rows, keyStride, matrices);
            keyRecords[word + 2U] = source.value;
            keyRecords[word + 3U] = Gemm::Tile::EncodeMxfp8Meta(rows, valueStride, matrices);
        }

        template <uint32_t BlockRows>
        __aicore__ inline void EmitPending()
        {
            Write(pending, pendingRows, 0U, 0U, 1U);
            RecordScale<BlockRows>(pending.scaleKeyBytes, pendingRows, 0U, 1U);
            pendingRows = 0;
        }

        template <uint32_t BlockRows>
        __aicore__ inline void AppendFullBlock(uint32_t inner)
        {
            Append<BlockRows>(inner, BlockRows, BlockRows);
        }

        template <uint32_t BlockRows = 0U>
        __aicore__ inline void Append(uint32_t inner, uint32_t rows, uint32_t blockY)
        {
            if (pendingRows != 0U && physicalPage == previousPage && inner == previousEnd) {
                pendingRows += rows;
                previousEnd = inner + rows;
                return;
            }
            const uint64_t innerBytes = static_cast<uint64_t>(inner) * tokenStride;
            const Address next{pageBase.key + innerBytes, pageBase.value + innerBytes,
                               pageBase.scaleKeyBytes + innerBytes};
            if (pendingRows == blockY && rows == blockY) {
                const bool reverse = next.key < pending.key;
                const Address& first = reverse ? next : pending;
                const Address& second = reverse ? pending : next;
                const uint64_t span = static_cast<uint64_t>(rows) * tokenStride;
                if (second.value >= first.value && second.scaleKeyBytes >= first.scaleKeyBytes) {
                    const uint64_t keyStride = second.key - first.key;
                    const uint64_t valueStride = second.value - first.value;
                    if (keyStride >= span && keyStride <= 0xFFFFFFFFULL && valueStride >= span &&
                        valueStride <= 0xFFFFFFFFULL && ((keyStride | valueStride) % COPY_ALIGNMENT) == 0U) {
                        Write(first, rows, keyStride, valueStride, 2U);
                        const uint64_t scaleStrideKeyBytes = second.scaleKeyBytes - first.scaleKeyBytes;
                        if (scaleStrideKeyBytes >= span && (scaleStrideKeyBytes / 32U) <= 0xFFFFFFFFULL) {
                            RecordScale<BlockRows>(first.scaleKeyBytes, rows, scaleStrideKeyBytes, 2U);
                        } else {
                            RecordScale<BlockRows>(first.scaleKeyBytes, rows, 0U, 1U);
                            RecordScale<BlockRows>(second.scaleKeyBytes, rows, 0U, 1U);
                        }
                        pendingRows = 0;
                        return;
                    }
                }
            }
            if (pendingRows != 0U) {
                EmitPending<BlockRows>();
            }
            pending = next;
            pendingRows = rows;
            previousPage = physicalPage;
            previousEnd = inner + rows;
        }

        template <uint32_t BlockRows = 0U>
        __aicore__ inline void Finish()
        {
            if (pendingRows != 0U) {
                EmitPending<BlockRows>();
            }
            consumer.EndGroup(keyRecords, count, true);
        }
    };

    template <uint32_t RecordWords>
    __aicore__ inline void PublishGroup(AscendC::GlobalTensor<uint64_t> groupInfo,
                                        const AscendC::LocalTensor<uint64_t>& recordsBuf, __ubuf__ uint64_t* records,
                                        uint32_t count, event_t eventId)
    {
        records[0] = count;
        records[1] = RecordWords;
        const uint32_t copyWords =
            (GbsaKernelArch35::Mxfp8Descriptor::HEADER_WORDS + count * RecordWords + 3U) / 4U * 4U;
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(eventId);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(eventId);
        AscendC::DataCopy(groupInfo, recordsBuf, copyWords);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(eventId);
        recordsBufIdx_ ^= recordsBufMask_;
    }

    template <uint32_t BlockRows, class Writer>
    __aicore__ inline void BuildFullStridedPagedGroup(const __gm__ int32_t* indices, const __gm__ int32_t* pages,
                                                      uint32_t blocks, Writer& writer)
    {
        writer.fullBlockCopy = writer.consumer.template CalcFullBlockCopy<BlockRows>();
        constexpr uint32_t blocksPerPage = 128U / BlockRows;
        if (blocks == blocksPerPage && Gemm::Tile::IsContiguousFullPage(indices, blocksPerPage)) {
            writer.ResolvePage(static_cast<uint32_t>(indices[0]) / blocksPerPage, pages);
            writer.Write(writer.pageBase, 128U, 0U, 0U, 1U);
            writer.consumer.template RecordFullBlocks<BlockRows>(writer.pageBase.scaleKeyBytes, 128U, 0U, 1U,
                                                                 writer.fullBlockCopy);
            writer.consumer.EndGroup(writer.keyRecords, writer.count, true);
            return;
        }
        for (uint32_t i = 0; i < blocks; ++i) {
            const uint64_t token = static_cast<uint64_t>(indices[i]) * BlockRows;
            writer.ResolvePage(token / 128U, pages);
            writer.template AppendFullBlock<BlockRows>(static_cast<uint32_t>(token % 128U));
        }
        writer.template Finish<BlockRows>();
    }

    template <class Writer>
    __aicore__ inline uint32_t BuildStridedPagedGroup(const __gm__ int32_t* indices, const __gm__ int32_t* pages,
                                                      uint32_t start, uint32_t tokens, uint32_t explicitCount,
                                                      uint32_t residualId, Writer& writer)
    {
        const uint32_t first = start / blockY_;
        uint32_t inner = start % blockY_;
        const uint32_t blocks = tokens / blockY_;
        if (pageSize_ == 128U && Gemm::Tile::HasBoundedMxfp8ScaleStride(tokenStride_) && inner == 0U &&
            blocks * blockY_ == tokens && first + blocks <= explicitCount) {
            if (blockY_ == 4U) {
                BuildFullStridedPagedGroup<4U>(indices + first, pages, tokens / 4U, writer);
                return writer.count;
            }
            if (blockY_ == 8U) {
                BuildFullStridedPagedGroup<8U>(indices + first, pages, tokens / 8U, writer);
                return writer.count;
            }
            if (blockY_ == 16U) {
                BuildFullStridedPagedGroup<16U>(indices + first, pages, tokens / 16U, writer);
                return writer.count;
            }
        }
        uint32_t dealt = 0;
        for (uint32_t index = first; dealt < tokens; ++index) {
            const uint32_t rows = min(blockY_ - inner, tokens - dealt);
            uint32_t blockId;
            if constexpr (RESIDUAL_BLOCK_FLAG) {
                blockId = index == explicitCount ? residualId : static_cast<uint32_t>(indices[index]);
            } else {
                blockId = static_cast<uint32_t>(indices[index]);
            }
            const uint64_t source = static_cast<uint64_t>(blockId) * blockY_ + inner;
            uint64_t page = source / pageSize_;
            uint32_t pageInner = static_cast<uint32_t>(source % pageSize_);
            for (uint32_t remaining = rows; remaining != 0U; ++page, pageInner = 0U) {
                const uint32_t span = min(remaining, pageSize_ - pageInner);
                writer.ResolvePage(page, pages);
                writer.Append(pageInner, span, blockY_);
                remaining -= span;
            }
            dealt += rows;
            inner = 0;
        }
        writer.Finish();
        return writer.count;
    }

    template <class Consumer>
    __aicore__ inline void BuildStridedPaged(AscendC::GlobalTensor<uint64_t> info,
                                             const __gm__ int32_t* __restrict__ sparseIdx,
                                             const __gm__ int32_t* __restrict__ blockTable, uint32_t tileIdx,
                                             uint32_t tileTokens, uint32_t explicitCount, uint32_t residualId,
                                             Consumer& consumer)
    {
        constexpr uint32_t recordWords = GbsaKernelArch35::Mxfp8Descriptor::CAPACITY_RECORD_WORDS;
        PagePitchWriter<Consumer> writer{consumer, kPageStride_, vPageStride_, kScalePageStride_ * 32U, tokenStride_};
        const uint32_t groupNum = (tileTokens + l1TileN_ - 1U) / l1TileN_;
        for (uint32_t groupIdx = AscendC::GetSubBlockIdx(); groupIdx < groupNum; groupIdx += 2U) {
            const auto eventId = static_cast<event_t>(EVENT_ID5 + recordsBufIdx_);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(eventId);
            auto records_ = recordsBuf_[recordsBufIdx_];
            auto records = reinterpret_cast<__ubuf__ uint64_t*>(records_.GetPhyAddr());
            auto groupInfo = info[groupIdx * groupWords_];
            const uint32_t groupBegin = groupIdx * l1TileN_;
            const uint32_t groupTokens = min(l1TileN_, tileTokens - groupBegin);
            const uint32_t compactBegin = tileIdx * tileSize_ + groupBegin;
            writer.BeginGroup(groupIdx, groupTokens, records);
            const uint32_t count = BuildStridedPagedGroup(sparseIdx, blockTable, compactBegin, groupTokens,
                                                          explicitCount, residualId, writer);
            PublishGroup<recordWords>(groupInfo, records_, records, count, eventId);
        }
    }

    template <class Consumer>
    __aicore__ inline uint32_t BuildCompactFallback(const __gm__ int32_t* __restrict__ sparseIdx,
                                                    const __gm__ int32_t* __restrict__ blockTable,
                                                    __ubuf__ uint64_t* records, uint32_t compactBegin,
                                                    uint32_t groupTokens, uint32_t explicitCount, uint32_t residualId,
                                                    Consumer& consumer, bool& fullRecords)
    {
        constexpr uint32_t headerWords = GbsaKernelArch35::Mxfp8Descriptor::HEADER_WORDS;
        constexpr uint32_t recordWords = GbsaKernelArch35::Mxfp8Descriptor::RECORD_WORDS;
        uint32_t inner = compactBegin % blockY_;
        uint32_t count = 0;
        uint32_t dealtLenAccum = 0;
        uint32_t previousLen = 0;
        uint32_t previousPage = 0;
        uint32_t previousPageEnd = 0;
        uint64_t previousOffset = 0;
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
                uint32_t pageInner = 0;
                uint32_t page = 0;
                if constexpr (PAGED_CACHE_FLAG) {
                    pageInner = static_cast<uint32_t>(token % pageSize_);
                    page = blockTable[token / pageSize_];
                    len = min(len, pageSize_ - pageInner);
                    kOffset = static_cast<uint64_t>(page) * kPageStride_;
                    token = pageInner;
                }
                kOffset += token * tokenStride_;
                const uint32_t word = headerWords + count * recordWords;
                if constexpr (PAGED_CACHE_FLAG) {
                    const bool reverse = kOffset < previousOffset;
                    const uint64_t kStride = reverse ? previousOffset - kOffset : kOffset - previousOffset;
                    if (previousLen != 0U && page == previousPage && pageInner == previousPageEnd) {
                        // Within one physical page both K and V use tokenStride_.
                        // Extend an unpaired run without changing valid token order.
                        previousLen += len;
                        records[word - 1U] = Gemm::Tile::EncodeMxfp8Meta(previousLen);
                    } else if (previousLen == blockY_ && len == blockY_ &&
                               kStride >= static_cast<uint64_t>(len) * tokenStride_ && kStride <= 0xFFFFFFFFULL &&
                               kStride % COPY_ALIGNMENT == 0U) {
                        // Reorder K and V together, only within this group. Short page/tail
                        // fragments stay single, so valid tokens never move into padded columns.
                        const uint64_t first = reverse ? kOffset : previousOffset;
                        if (reverse) {
                            records[word - recordWords] = first;
                        }
                        records[word - 1U] = Gemm::Tile::EncodeMxfp8Meta(len, kStride, 2U);
                        consumer.Record(first, len, kStride, 2U);
                        previousLen = 0;
                    } else {
                        if (previousLen != 0U) {
                            consumer.Record(previousOffset, previousLen, 0U, 1U);
                        }
                        records[word] = kOffset;
                        records[word + 1U] = Gemm::Tile::EncodeMxfp8Meta(len);
                        ++count;
                        previousLen = len;
                        previousOffset = kOffset;
                    }
                    previousPage = page;
                    previousPageEnd = pageInner + len;
                } else {
                    const uint64_t stride = kOffset - previousOffset;
                    if (previousLen != 0U && kOffset == previousOffset + previousLen * tokenStride_) {
                        // Adjacent blocks share the token stride and need only one copy.
                        previousLen += len;
                        records[word - 1U] = Gemm::Tile::EncodeMxfp8Meta(previousLen);
                    } else if (previousLen == blockY_ && len == blockY_ && stride <= 0xFFFFFFFFULL &&
                               stride % COPY_ALIGNMENT == 0U) {
                        records[word - 1U] = Gemm::Tile::EncodeMxfp8Meta(len, stride, 2U);
                        previousLen = 0;
                    } else {
                        records[word] = kOffset;
                        records[word + 1U] = Gemm::Tile::EncodeMxfp8Meta(len);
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
                consumer.Record(previousOffset, previousLen, 0U, 1U);
            }
            fullRecords = true; // Every finalized K record has already issued its scale copy.
        }
        return count;
    }

    template <class Consumer>
    __aicore__ inline uint32_t BuildCompactGroup(const __gm__ int32_t* __restrict__ sparseIdx,
                                                 const __gm__ int32_t* __restrict__ blockTable,
                                                 __ubuf__ uint64_t* records, uint32_t compactBegin,
                                                 uint32_t groupTokens, uint32_t explicitCount, uint32_t residualId,
                                                 Consumer& consumer, bool& fullRecords)
    {
        const uint32_t inner = compactBegin % blockY_;
        const uint32_t firstBlock = compactBegin / blockY_;
        const uint32_t blocks = groupTokens / blockY_;
        const bool completeBlocks =
            inner == 0U && blocks * blockY_ == groupTokens && firstBlock + blocks <= explicitCount;
        if constexpr (!PAGED_CACHE_FLAG) {
            if (tokenStride_ == tokenBytes_ && completeBlocks) {
                fullRecords = true;
                if (blockY_ == 4U) {
                    return Gemm::Tile::BuildFullKvRecordsRuntime<4U>(sparseIdx + firstBlock, records, groupTokens / 4U,
                                                                     4U, consumer, tokenBytes_);
                }
                if (blockY_ == 8U) {
                    return Gemm::Tile::BuildFullKvRecordsRuntime<8U>(sparseIdx + firstBlock, records, groupTokens / 8U,
                                                                     8U, consumer, tokenBytes_);
                }
                if (blockY_ == 16U) {
                    return Gemm::Tile::BuildFullKvRecordsRuntime<16U>(sparseIdx + firstBlock, records,
                                                                      groupTokens / 16U, 16U, consumer, tokenBytes_);
                }
                return Gemm::Tile::BuildFullKvRecordsRuntime<>(sparseIdx + firstBlock, records, blocks, blockY_,
                                                               consumer, tokenBytes_);
            }
        } else if ((tokenBytes_ == 96U || tokenBytes_ == 128U || tokenBytes_ == 192U || tokenBytes_ == 256U) &&
                   pageSize_ == 128U && (blockY_ == 2U || blockY_ == 4U || blockY_ == 8U || blockY_ == 16U) &&
                   completeBlocks) {
            fullRecords = true;
            const bool boundedScaleStride = Gemm::Tile::HasBoundedMxfp8ScaleStride(tokenStride_);
            if (boundedScaleStride && blockY_ == 4U) {
                return Gemm::Tile::BuildFullPagedKvRecords<128U, 4U>(sparseIdx + firstBlock, blockTable, records,
                                                                     groupTokens / 4U, 4U, tokenStride_, kPageStride_,
                                                                     consumer);
            }
            if (boundedScaleStride && blockY_ == 8U) {
                return Gemm::Tile::BuildFullPagedKvRecords<128U, 8U>(sparseIdx + firstBlock, blockTable, records,
                                                                     groupTokens / 8U, 8U, tokenStride_, kPageStride_,
                                                                     consumer);
            }
            if (boundedScaleStride && blockY_ == 16U) {
                return Gemm::Tile::BuildFullPagedKvRecords<128U, 16U>(sparseIdx + firstBlock, blockTable, records,
                                                                      groupTokens / 16U, 16U, tokenStride_,
                                                                      kPageStride_, consumer);
            }
            return Gemm::Tile::BuildFullPagedKvRecords<128U>(sparseIdx + firstBlock, blockTable, records, blocks,
                                                             blockY_, tokenStride_, kPageStride_, consumer);
        }
        return BuildCompactFallback(sparseIdx, blockTable, records, compactBegin, groupTokens, explicitCount,
                                    residualId, consumer, fullRecords);
    }

    template <class Consumer>
    __aicore__ inline void BuildCompact(AscendC::GlobalTensor<uint64_t> info,
                                        const __gm__ int32_t* __restrict__ sparseIdx,
                                        const __gm__ int32_t* __restrict__ blockTable, uint32_t tileIdx,
                                        uint32_t tileTokens, uint32_t explicitCount, uint32_t residualId,
                                        Consumer& consumer)
    {
        // Shared addressing uses two-word records [offset, meta].
        constexpr uint32_t recordWords = GbsaKernelArch35::Mxfp8Descriptor::RECORD_WORDS;
        const uint32_t groupNum = (tileTokens + l1TileN_ - 1U) / l1TileN_;
        for (uint32_t groupIdx = AscendC::GetSubBlockIdx(); groupIdx < groupNum; groupIdx += 2U) {
            // Alternate across actual groups, including groups in successive tiles/tasks.
            // Only wait when reusing this half; the other half may still be copying.
            const auto eventId = static_cast<event_t>(EVENT_ID5 + recordsBufIdx_);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(eventId);
            auto records_ = recordsBuf_[recordsBufIdx_];
            // This UB region is private to V0. Events 5/6 protect each half
            // explicitly; direct stores avoid a conservative tensor-wide
            // auto-sync dependency on the other half's outstanding MTE3 copy.
            auto records = reinterpret_cast<__ubuf__ uint64_t*>(records_.GetPhyAddr());
            auto groupInfo = info[groupIdx * groupWords_];
            const uint32_t groupBegin = groupIdx * l1TileN_;
            const uint32_t groupTokens = min(l1TileN_, tileTokens - groupBegin);
            const uint32_t compactBegin = tileIdx * tileSize_ + groupBegin;
            consumer.BeginGroup(groupIdx, groupTokens);
            bool fullRecords = false;
            const uint32_t count = BuildCompactGroup(sparseIdx, blockTable, records, compactBegin, groupTokens,
                                                     explicitCount, residualId, consumer, fullRecords);
            consumer.EndGroup(records, count, fullRecords);
            PublishGroup<recordWords>(groupInfo, records_, records, count, eventId);
        }
    }

public:
    // The most recently produced local group stays valid until this producer
    // reuses its slot. Consumers may read it while MTE3 publishes the same data.
    __aicore__ inline AscendC::LocalTensor<uint64_t> GetLocalRecords(uint32_t previous = 0) const
    {
        return recordsBuf_[(recordsBufIdx_ ^ recordsBufMask_) ^ (previous & recordsBufMask_)];
    }

private:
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

#endif // GBSA_BLOCK_EPILOGUE_PREPARE_KV_MXFP8_ARCH35_HPP
