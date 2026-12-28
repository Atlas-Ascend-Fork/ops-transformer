/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSA_BUILD_KV_RECORDS_MXFP8_HPP
#define GBSA_BUILD_KV_RECORDS_MXFP8_HPP

#include <cstdint>

#include "../../../arch35/gbsa_layout_utils.hpp"

namespace NpuArch::Gemm::Tile {

// Complete BNSD blocks need no token/page splitting. Keep the pending run in
// registers and write it only after its length and optional second matrix are
// known. The descriptor format and selected-token order remain unchanged.
struct KvRecordsOnly {
    struct FullBlockCopy {};
    __aicore__ inline void Record(uint64_t, uint32_t, uint64_t, uint32_t) {}
    template <uint32_t BlockRows>
    __aicore__ inline void Record(uint64_t, uint32_t, uint64_t, uint32_t)
    {}
    template <uint32_t BlockRows>
    __aicore__ inline FullBlockCopy CalcFullBlockCopy() const
    {
        return {};
    }
    template <uint32_t BlockRows>
    __aicore__ inline void RecordFullBlocks(uint64_t, uint32_t, uint64_t, uint32_t, const FullBlockCopy&)
    {}
    __aicore__ inline void BeginGroup(uint32_t, uint32_t) {}
    template <class Records>
    __aicore__ inline void EndGroup(Records, uint32_t, bool)
    {}
};

template <uint32_t BlockRows = 0U, class Indices, class Records, class Consumer>
__aicore__ inline uint32_t BuildFullKvRecordsRuntime(Indices indices, Records records, uint32_t blocks,
                                                     uint32_t runtimeRows, Consumer& consumer, uint32_t TokenBytes)
{
    const uint32_t blockRows = BlockRows == 0U ? runtimeRows : BlockRows;
    const uint64_t blockBytes = static_cast<uint64_t>(blockRows) * TokenBytes;
    uint64_t offset = static_cast<uint64_t>(indices[0]) * blockBytes;
    uint32_t rows = blockRows;
    uint32_t count = 0;
    for (uint32_t index = 1; index < blocks; ++index) {
        const uint64_t next = static_cast<uint64_t>(indices[index]) * blockBytes;
        if (next == offset + static_cast<uint64_t>(rows) * TokenBytes) {
            rows += blockRows;
            continue;
        }
        const uint64_t stride = next - offset;
        const uint32_t word =
            GbsaKernelArch35::Mxfp8Descriptor::HEADER_WORDS + count * GbsaKernelArch35::Mxfp8Descriptor::RECORD_WORDS;
        records[word] = offset;
        ++count;
        if (rows == blockRows && stride <= 0xFFFFFFFFULL && stride % 16 == 0) {
            records[word + 1] = (stride << 32) | (static_cast<uint64_t>(rows) << 1) | 1;
            if constexpr (BlockRows == 0U) {
                consumer.Record(offset, rows, stride, 2);
            } else {
                consumer.template Record<BlockRows>(offset, rows, stride, 2);
            }
            if (++index == blocks) {
                return count;
            }
            offset = static_cast<uint64_t>(indices[index]) * blockBytes;
        } else {
            records[word + 1] = static_cast<uint64_t>(rows) << 1;
            if constexpr (BlockRows == 0U) {
                consumer.Record(offset, rows, 0, 1);
            } else {
                consumer.template Record<BlockRows>(offset, rows, 0, 1);
            }
            offset = next;
        }
        rows = blockRows;
    }
    records[GbsaKernelArch35::Mxfp8Descriptor::HEADER_WORDS + count * GbsaKernelArch35::Mxfp8Descriptor::RECORD_WORDS] =
        offset;
    records[9 + count * 2] = static_cast<uint64_t>(rows) << 1;
    if constexpr (BlockRows == 0U) {
        consumer.Record(offset, rows, 0, 1);
    } else {
        consumer.template Record<BlockRows>(offset, rows, 0, 1);
    }
    return count + 1;
}

template <class Indices, class Records>
__aicore__ inline uint32_t BuildFullKvRecordsRuntime(Indices indices, Records records, uint32_t blocks,
                                                     uint32_t blockRows, uint32_t TokenBytes)
{
    KvRecordsOnly consumer;
    return BuildFullKvRecordsRuntime<>(indices, records, blocks, blockRows, consumer, TokenBytes);
}

// Preserve the fixed-token API for existing callers and standalone descriptor tests.
template <uint32_t TokenBytes, uint32_t BlockRows = 0U, class Indices, class Records, class Consumer>
__aicore__ inline uint32_t BuildFullKvRecords(Indices indices, Records records, uint32_t blocks, uint32_t runtimeRows,
                                              Consumer& consumer)
{
    return BuildFullKvRecordsRuntime<BlockRows>(indices, records, blocks, runtimeRows, consumer, TokenBytes);
}

template <uint32_t TokenBytes, class Indices, class Records>
__aicore__ inline uint32_t BuildFullKvRecords(Indices indices, Records records, uint32_t blocks, uint32_t runtimeRows)
{
    KvRecordsOnly consumer;
    return BuildFullKvRecordsRuntime<>(indices, records, blocks, runtimeRows, consumer, TokenBytes);
}

// Scale coordinates are expressed in K-byte units (1 E8M0 scale byte per 32 K bytes).
// The raw K-scale UB slot reserves 32B per token, so bounded span copies require scaleStride <= 32B.
__aicore__ inline bool HasBoundedMxfp8ScaleStride(uint64_t tokenStrideBytes)
{
    return tokenStrideBytes / 32U <= 32U;
}

__aicore__ inline uint64_t EncodeMxfp8Meta(uint32_t rows, uint64_t stride = 0U, uint32_t matrices = 1U)
{
    return (stride << 32U) | (static_cast<uint64_t>(rows) << 1U) | static_cast<uint64_t>(matrices - 1U);
}

template <class Indices>
__aicore__ inline bool IsContiguousFullPage(Indices indices, uint32_t blocksPerPage)
{
    const uint32_t first = static_cast<uint32_t>(indices[0]);
    if (first % blocksPerPage != 0U ||
        static_cast<uint32_t>(indices[blocksPerPage - 1U]) != first + blocksPerPage - 1U) {
        return false;
    }
    for (uint32_t i = 1U; i + 1U < blocksPerPage; ++i) {
        if (static_cast<uint32_t>(indices[i]) != first + i) {
            return false;
        }
    }
    return true;
}

template <uint32_t BlockRows, class Records, class Consumer, class FullCopy>
__aicore__ inline void EmitPagedKvRecord(Records records, uint32_t& count, uint64_t recordOffset, uint32_t recordRows,
                                         uint64_t recordStride, uint32_t matrices, Consumer& consumer,
                                         const FullCopy& fullCopy)
{
    const uint32_t word =
        GbsaKernelArch35::Mxfp8Descriptor::HEADER_WORDS + count * GbsaKernelArch35::Mxfp8Descriptor::RECORD_WORDS;
    records[word] = recordOffset;
    records[word + 1U] = EncodeMxfp8Meta(recordRows, recordStride, matrices);
    if constexpr (BlockRows != 0U) {
        consumer.template RecordFullBlocks<BlockRows>(recordOffset, recordRows, recordStride, matrices, fullCopy);
    } else {
        (void)fullCopy;
        consumer.Record(recordOffset, recordRows, recordStride, matrices);
    }
    ++count;
}

// For MXFP8 PA caches with shared page geometry and a common page table, a
// complete block needs one relative offset and one meta word. Keep pending
// runs in registers until they are final; cache only equal logical pages,
// without assuming that the sparse block list is sorted.
template <uint32_t PageRows, uint32_t BlockRows = 0U, class Indices, class Pages, class Records, class Consumer>
__aicore__ inline uint32_t BuildFullPagedKvRecords(Indices indices, Pages pages, Records records, uint32_t blocks,
                                                   uint32_t runtimeRows, uint64_t tokenStride, uint64_t pageStride,
                                                   Consumer& consumer)
{
    const uint32_t blockRows = BlockRows == 0U ? runtimeRows : BlockRows;
    typename Consumer::FullBlockCopy fullCopy{};
    uint32_t count = 0;
    if constexpr (BlockRows != 0U) {
        fullCopy = consumer.template CalcFullBlockCopy<BlockRows>();
        constexpr uint32_t blocksPerPage = PageRows / BlockRows;
        if (blocks == blocksPerPage && IsContiguousFullPage(indices, blocksPerPage)) {
            const uint32_t logicalPage = static_cast<uint32_t>(indices[0]) / blocksPerPage;
            const uint64_t pageBase = static_cast<uint64_t>(pages[logicalPage]) * pageStride;
            EmitPagedKvRecord<BlockRows>(records, count, pageBase, PageRows, 0U, 1U, consumer, fullCopy);
            return count;
        }
    }
    uint64_t cachedPage = 0xFFFFFFFFFFFFFFFFULL;
    uint64_t pageBase = 0;
    uint64_t offset = 0;
    uint32_t page = 0;
    uint32_t rows = 0;
    uint32_t previousPage = 0;
    uint32_t previousEnd = 0;
    const uint64_t blockSpan = static_cast<uint64_t>(blockRows) * tokenStride;
    for (uint32_t index = 0; index < blocks; ++index) {
        const uint64_t token = static_cast<uint64_t>(indices[index]) * blockRows;
        const uint64_t logicalPage = token / PageRows;
        const uint32_t inner = static_cast<uint32_t>(token % PageRows);
        if (logicalPage != cachedPage) {
            page = pages[logicalPage];
            pageBase = static_cast<uint64_t>(page) * pageStride;
            cachedPage = logicalPage;
        }
        const uint64_t next = pageBase + inner * tokenStride;
        if (rows != 0U && page == previousPage && inner == previousEnd) {
            rows += blockRows;
        } else {
            const bool reverse = next < offset;
            const uint64_t stride = reverse ? offset - next : next - offset;
            if (rows == blockRows && stride >= blockSpan && stride <= 0xFFFFFFFFULL && stride % 16U == 0U) {
                EmitPagedKvRecord<BlockRows>(records, count, reverse ? next : offset, blockRows, stride, 2U, consumer,
                                             fullCopy);
                rows = 0U;
            } else {
                if (rows != 0U) {
                    EmitPagedKvRecord<BlockRows>(records, count, offset, rows, 0U, 1U, consumer, fullCopy);
                }
                offset = next;
                rows = blockRows;
            }
        }
        previousPage = page;
        previousEnd = inner + blockRows;
    }
    if (rows != 0U) {
        EmitPagedKvRecord<BlockRows>(records, count, offset, rows, 0U, 1U, consumer, fullCopy);
    }
    return count;
}

// Union paged KV record builder: preserves exactMask sparse column order and
// optionally stages scale pages for panel packing.
template <uint32_t PageRows, uint32_t BlockRows = 0U, bool Panel = false, class Indices, class Pages, class Records,
          class Consumer>
__aicore__ inline uint32_t BuildFullPagedKvRecordsUnion(Indices indices, Pages pages, Records records, uint32_t blocks,
                                                        uint32_t runtimeRows, uint64_t tokenStride, uint64_t pageStride,
                                                        Consumer& consumer)
{
    const uint32_t blockRows = BlockRows == 0U ? runtimeRows : BlockRows;
    uint64_t cachedPage = 0xFFFFFFFFFFFFFFFFULL;
    uint64_t pageBase = 0, offset = 0;
    uint32_t page = 0, rows = 0, previousPage = 0, previousEnd = 0;
    uint32_t count = 0;
    for (uint32_t index = 0; index < blocks; ++index) {
        const uint64_t token = static_cast<uint64_t>(indices[index]) * blockRows;
        const uint64_t logicalPage = token / PageRows;
        const uint32_t inner = token % PageRows;
        if (logicalPage != cachedPage) {
            page = pages[logicalPage];
            pageBase = static_cast<uint64_t>(page) * pageStride;
            if constexpr (Panel) {
                consumer.StageScalePage(logicalPage, pageBase);
            }
            cachedPage = logicalPage;
        }
        const uint64_t next = pageBase + inner * tokenStride;
        if (rows != 0U && page == previousPage && inner == previousEnd) {
            rows += blockRows;
        } else {
            // Union pairs keep exactMask order. A backwards unsigned delta
            // exceeds the 32-bit ND2NZ stride range and stays unpaired.
            const uint64_t stride = next - offset;
            if (rows == blockRows && stride >= blockRows * tokenStride && stride <= 0xFFFFFFFFULL &&
                stride % 16U == 0U) {
                const uint32_t word = 8U + count * 2U;
                records[word] = offset;
                records[word + 1U] = (stride << 32U) | (static_cast<uint64_t>(blockRows) << 1U) | 1U;
                if constexpr (BlockRows == 0U) {
                    consumer.Record(offset, blockRows, stride, 2U);
                } else if constexpr (!Panel) {
                    consumer.template Record<BlockRows>(offset, blockRows, stride, 2U);
                }
                ++count;
                rows = 0U;
            } else {
                if (rows != 0U) {
                    const uint32_t word = 8U + count * 2U;
                    records[word] = offset;
                    records[word + 1U] = static_cast<uint64_t>(rows) << 1U;
                    if constexpr (BlockRows == 0U) {
                        consumer.Record(offset, rows, 0U, 1U);
                    } else if constexpr (!Panel) {
                        consumer.template Record<BlockRows>(offset, rows, 0U, 1U);
                    }
                    ++count;
                }
                offset = next;
                rows = blockRows;
            }
        }
        previousPage = page;
        previousEnd = inner + blockRows;
    }
    if (rows != 0U) {
        const uint32_t word = 8U + count * 2U;
        records[word] = offset;
        records[word + 1U] = static_cast<uint64_t>(rows) << 1U;
        if constexpr (BlockRows == 0U) {
            consumer.Record(offset, rows, 0U, 1U);
        } else if constexpr (!Panel) {
            consumer.template Record<BlockRows>(offset, rows, 0U, 1U);
        }
        ++count;
    }
    return count;
}

} // namespace NpuArch::Gemm::Tile

#endif // GBSA_BUILD_KV_RECORDS_MXFP8_HPP
