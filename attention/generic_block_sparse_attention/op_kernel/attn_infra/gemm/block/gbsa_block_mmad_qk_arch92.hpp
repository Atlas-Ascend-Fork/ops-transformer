/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSA_BLOCK_MMAD_QK_ARCH92_HPP
#define GBSA_BLOCK_MMAD_QK_ARCH92_HPP

#include <type_traits>
#include "../../../arch92/gbsa_tensor_layout_arch92.hpp"
#include "../../../arch92/gbsa_decode_pipeline_arch92.hpp"
#include "../../arch/gbsa_cross_core_sync.hpp"
#include "../../arch/gbsa_resource.hpp"
#include "../../gbsa_gemm_coord.hpp"
#include "../tile_common/gbsa_tile_mmad.hpp"
#include "../../../tla/gbsa_tla_tensor.hpp"

namespace GbsaKernelArch92 {

struct Mm1L1TileHelper {
    uint32_t mm1L1TileM;
    uint32_t mm1L1TileN;
    uint32_t mm1L1TileKLeft;
    uint32_t mm1L1TileKRight;
    uint32_t qL1BufNum;
    uint32_t kL1BufNum;

    __aicore__ inline Mm1L1TileHelper() = default;

    __aicore__ inline Mm1L1TileHelper(uint32_t m, uint32_t n, uint32_t kl, uint32_t kr, uint32_t qSlots,
                                      uint32_t kSlots)
        : mm1L1TileM(m),
          mm1L1TileN(n),
          mm1L1TileKLeft(kl),
          mm1L1TileKRight(kr),
          qL1BufNum(qSlots),
          kL1BufNum(kSlots)
    {}
};

template <class L0TileShape, class TileCopy, bool isPaged, bool TransposeScore = false>
class BlockMmadQK {
    using ArchTag = NpuArch::Arch::Ascend960DT;
    using ElementQ = typename TileCopy::ElementA;
    using ElementK = typename TileCopy::ElementB;
    using LayoutL1A = typename TileCopy::LayoutTagL1A;
    using LayoutL1B = typename TileCopy::LayoutTagL1B;
    using LayoutL1Q = std::conditional_t<TransposeScore, LayoutL1B, LayoutL1A>;
    using LayoutL1K = std::conditional_t<TransposeScore, LayoutL1A, LayoutL1B>;
    using LayoutL0Q =
        std::conditional_t<TransposeScore, typename TileCopy::LayoutTagL0B, typename TileCopy::LayoutTagL0A>;
    using LayoutL0K =
        std::conditional_t<TransposeScore, typename TileCopy::LayoutTagL0A, typename TileCopy::LayoutTagL0B>;
    using PositionL0Q = std::conditional_t<TransposeScore, NpuArch::Arch::PositionL0B, NpuArch::Arch::PositionL0A>;
    using PositionL0K = std::conditional_t<TransposeScore, NpuArch::Arch::PositionL0A, NpuArch::Arch::PositionL0B>;
    using Accumulator = typename TileCopy::ElementAccumulator;

public:
    using ElementA = ElementQ;
    using ElementB = ElementK;
    using ElementC = float;
    static constexpr uint32_t L0_TILE_M = tla::get<0>(L0TileShape{});
    static constexpr uint32_t L0_TILE_N = tla::get<1>(L0TileShape{});
    static constexpr uint32_t L0_TILE_K = tla::get<2>(L0TileShape{});
    static constexpr uint32_t L0_TILE_KV = TransposeScore ? L0_TILE_M : L0_TILE_N;
    static constexpr uint32_t L0_TILE_Q = TransposeScore ? L0_TILE_N : L0_TILE_M;
    static constexpr uint32_t L0_STAGES = 2U;

    __aicore__ inline BlockMmadQK(NpuArch::Arch::Resource<ArchTag>& resource, const Mm1L1TileHelper& tiling)
        : kGroupRows_(tiling.mm1L1TileN),
          kL1Slots_(tiling.kL1BufNum)
    {
        l1Q_ = resource.l1Buf.template GetBufferByByte<ElementQ>(0U);
        const uint32_t qBytes = tiling.mm1L1TileM * tiling.mm1L1TileKLeft * sizeof(ElementQ) * tiling.qL1BufNum;
        const uint32_t kSlotBytes = tiling.mm1L1TileN * tiling.mm1L1TileKRight * sizeof(ElementK);
        for (uint32_t slot = 0; slot < kL1Slots_; ++slot) {
            l1K_[slot] = resource.l1Buf.template GetBufferByByte<ElementK>(qBytes + slot * kSlotBytes);
        }
        for (uint32_t slot = 0; slot < L0_STAGES; ++slot) {
            if constexpr (TransposeScore) {
                l0K_[slot] = resource.l0ABuf.template GetBufferByByte<ElementK>(slot * ArchTag::L0A_SIZE / L0_STAGES);
                l0Q_[slot] = resource.l0BBuf.template GetBufferByByte<ElementQ>(slot * ArchTag::L0B_SIZE / L0_STAGES);
            } else {
                l0Q_[slot] = resource.l0ABuf.template GetBufferByByte<ElementQ>(slot * ArchTag::L0A_SIZE / L0_STAGES);
                l0K_[slot] = resource.l0BBuf.template GetBufferByByte<ElementK>(slot * ArchTag::L0B_SIZE / L0_STAGES);
            }
            l0S_[slot] =
                resource.l0CBuf.template GetBufferByByte<Accumulator>(slot * ArchTag::L0C_SIZE / (2U * L0_STAGES));
        }
    }

    template <class TensorQ>
    __aicore__ inline void loadQGM(TensorQ& gmQ, NpuArch::GemmCoord shape, uint32_t tokens, uint32_t heads,
                                   uint64_t tokenStride)
    {
        typename TileCopy::template CopyGmToL1A<TensorQ> copyQ;
        const auto qShape = tla::MakeShape(shape.m(), shape.n());
        // Pack Q once in zN. Union reads the same bytes as the nZ view of Q^T.
        auto l1Q = tla::MakeTensor(l1Q_, tla::MakeLayout<ElementQ, LayoutL1A>(shape.m(), shape.n()),
                                   NpuArch::Arch::PositionL1{});
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        const auto origin = tla::MakeCoord(0U, 0U);
        if (tokens == 1U || tokenStride == static_cast<uint64_t>(heads) * tla::get<0>(gmQ.stride())) {
            copyQ(GetTile(l1Q, origin, qShape), GetTile(gmQ, origin, qShape));
        } else {
            const auto groupShape = tla::MakeShape(heads, shape.n());
            const auto groupDst = GetTile(l1Q, origin, groupShape);
            // One ND matrix per token, packed into successive rows of the same NZ Q tile.
            if (tokenStride <= 0xffffU) {
                copyQ(groupDst, GetTile(gmQ, origin, groupShape), tokens, static_cast<uint32_t>(tokenStride),
                      heads * tla::get<0, 0>(l1Q.stride()));
            } else {
                for (uint32_t t = 0; t < tokens; ++t) {
                    auto src = tla::MakeTensor(gmQ.data()[t * tokenStride], gmQ.layout(), NpuArch::Arch::PositionGM{});
                    copyQ(GetTile(l1Q, tla::MakeCoord(t * heads, 0U), groupShape), GetTile(src, origin, groupShape));
                    AscendC::PipeBarrier<PIPE_MTE2>();
                }
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
    }

    template <bool IsShort, class TensorK, class TensorS>
    __aicore__ inline void operator()(TensorK& gmK, TensorS& ubS, NpuArch::GemmCoord shape, uint32_t tileIndex,
                                      uint32_t kvBaseTile, uint64_t l0QPrefix, uint64_t l0KPrefix,
                                      NpuArch::Arch::CrossCoreFlag scoreFlag,
                                      AscendC::GlobalTensor<uint64_t> descriptors, uint32_t groupWords,
                                      uint32_t descriptorReadyFlag, uint32_t issue, uint32_t qRows, uint32_t qOffset,
                                      bool lastHalf, const GbsaRegularA6::DirectKv& direct)
    {
        const uint32_t rows = shape.m();
        const uint32_t columns = shape.n();
        const uint32_t dim = shape.k();
        const uint32_t groupCount = 1U + (columns - 1U) / kGroupRows_;
        // A two-group Direct tile has distinct L1 slots. Submit K0, Q, K1 before MTE1 needs K0.
        // A shorter final tile uses its actual group count for slot rotation.
        const bool prefetchQuery = IsShort && !TransposeScore && direct.indices != nullptr && qOffset == 0U;
        uint32_t prefetchedGroups = 0U;
        if (prefetchQuery) {
            const uint32_t firstSlot = (tileIndex * groupCount) % kL1Slots_;
            PrefetchDirectKey(gmK, descriptors, direct, tileIndex, 0U, firstSlot, dim, min(columns, kGroupRows_));
        }
        const uint32_t slicesPerGroup = kGroupRows_ / L0_TILE_KV;
        const uint32_t slicesPerTile = 1U + (kvBaseTile - 1U) / L0_TILE_KV;
        const uint32_t depthSlices = 1U + (dim - 1U) / L0_TILE_K;
        const auto l1Q = tla::MakeTensor(
            l1Q_, tla::MakeLayout<ElementQ, LayoutL1Q>(TransposeScore ? dim : rows, TransposeScore ? qRows : dim),
            NpuArch::Arch::PositionL1{});
        if (prefetchQuery) {
            // loadQGM has already ordered the Q copy. Only depth zero is moved here.
            const uint32_t querySlot = l0QPrefix % L0_STAGES;
            const uint32_t queryEvent = EVENT_ID0 + querySlot;
            const uint32_t depth = min(dim, L0_TILE_K);
            auto firstQuery =
                tla::MakeTensor(l0Q_[querySlot], tla::MakeLayout<ElementQ, LayoutL0Q>(rows, depth), PositionL0Q{});
            auto queryTile = GetTile(l1Q, tla::MakeCoord(0U, 0U), tla::MakeShape(rows, depth));
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(queryEvent);
            copyL1Q_(firstQuery, queryTile);
            prefetchedGroups = 1U;
            if (groupCount == 2U && kL1Slots_ == 2U) {
                // With exactly two groups and two slots, group 1 always occupies slot 1.
                PrefetchDirectKey(gmK, descriptors, direct, tileIndex, 1U, 1U, dim, columns - kGroupRows_);
                prefetchedGroups = 2U;
            }
        }
        typename TileCopy::template CopyL0CToDst<TensorS> copyScore;

        const bool needDescriptor = !IsShort || direct.indices == nullptr;
        const bool earlyReady =
            IsShort && needDescriptor && GbsaRegularA6::Decode::PublishFirstGroup(tileIndex, groupCount);
        if (qOffset == 0U && needDescriptor) {
            if (earlyReady) {
                AscendC::CrossCoreWaitFlag<4, PIPE_S>(GbsaRegularA6::Decode::FIRST_GROUP_READY);
            } else {
                AscendC::CrossCoreWaitFlag<4, PIPE_S>(descriptorReadyFlag);
            }
            if constexpr (IsShort) {
                PrefetchReadyGroups(descriptors, groupWords, 0U, earlyReady ? 1U : groupCount);
            }
        }

        for (uint32_t group = 0; group < groupCount; ++group) {
            // The normal tile notification covers every remaining group.
            if (earlyReady && group == 1U) {
                AscendC::CrossCoreWaitFlag<4, PIPE_S>(descriptorReadyFlag);
                PrefetchReadyGroups(descriptors, groupWords, 1U, groupCount);
            }
            const uint32_t groupRows = min(kGroupRows_, columns - group * kGroupRows_);
            const uint32_t groupSlices = 1U + (groupRows - 1U) / L0_TILE_KV;
            const uint32_t l1KSlot = (tileIndex * groupCount + group) % kL1Slots_;
            const uint32_t l1KEvent = EVENT_ID1 + l1KSlot;
            auto l1K = tla::MakeTensor(l1K_[l1KSlot],
                                       tla::MakeLayout<ElementK, LayoutL1K>(TransposeScore ? groupRows : dim,
                                                                            TransposeScore ? dim : groupRows),
                                       NpuArch::Arch::PositionL1{});
            // Both halves read the same single L1 K group. Only the first submits DMA.
            if (qOffset == 0U && group >= prefetchedGroups) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1KEvent);
                auto groupInfo = descriptors[group * groupWords];
                if constexpr (!IsShort) {
                    RefreshGroup(groupInfo);
                }
                LoadKeyGroup<IsShort>(gmK, l1K, groupInfo, dim, direct, tileIndex, group, groupRows);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1KEvent);
            }
            if (qOffset == 0U) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1KEvent);
            }

            for (uint32_t slice = 0; slice < groupSlices; ++slice) {
                const uint32_t n = min(L0_TILE_KV, groupRows - slice * L0_TILE_KV);
                const uint32_t scoreSlice = group * slicesPerGroup + slice;
                const uint32_t scoreSlot = (issue * slicesPerTile + scoreSlice) % L0_STAGES;
                const uint32_t scoreEvent = EVENT_ID0 + scoreSlot;
                const bool firstSlice = scoreSlice == 0U;
                const bool lastSlice = group + 1U == groupCount && slice + 1U == groupSlices;
                auto l0S = tla::MakeTensor(l0S_[scoreSlot],
                                           tla::MakeLayoutL0C(TransposeScore ? n : rows, TransposeScore ? rows : n),
                                           NpuArch::Arch::PositionL0C{});
                for (uint32_t depth = 0; depth < depthSlices; ++depth) {
                    const uint32_t k = min(L0_TILE_K, dim - depth * L0_TILE_K);
                    const uint32_t qSlot = (l0QPrefix + depth) % L0_STAGES;
                    const uint32_t kSlot = (l0KPrefix + scoreSlice * depthSlices + depth) % L0_STAGES;
                    const uint32_t qEvent = (TransposeScore ? EVENT_ID2 : EVENT_ID0) + qSlot;
                    const uint32_t kEvent = (TransposeScore ? EVENT_ID0 : EVENT_ID2) + kSlot;
                    auto l0K = tla::MakeTensor(
                        l0K_[kSlot],
                        tla::MakeLayout<ElementK, LayoutL0K>(TransposeScore ? n : k, TransposeScore ? k : n),
                        PositionL0K{});
                    const uint32_t depthOffset = depth * L0_TILE_K;
                    const uint32_t kvOffset = slice * L0_TILE_KV;
                    auto kTile = GetTile(l1K,
                                         tla::MakeCoord(TransposeScore ? kvOffset : depthOffset,
                                                        TransposeScore ? depthOffset : kvOffset),
                                         tla::MakeShape(TransposeScore ? n : k, TransposeScore ? k : n));
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kEvent);
                    copyL1K_(l0K, kTile);
                    if constexpr (!IsShort) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(kEvent);
                    }
                    if (lastHalf && slice + 1U == groupSlices && depth + 1U == depthSlices) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1KEvent);
                    }

                    auto l0Q = tla::MakeTensor(
                        l0Q_[qSlot],
                        tla::MakeLayout<ElementQ, LayoutL0Q>(TransposeScore ? k : rows, TransposeScore ? rows : k),
                        PositionL0Q{});
                    if (firstSlice && !(prefetchQuery && depth == 0U)) {
                        auto qTile = GetTile(
                            l1Q,
                            tla::MakeCoord(TransposeScore ? depthOffset : 0U, TransposeScore ? qOffset : depthOffset),
                            tla::MakeShape(TransposeScore ? k : rows, TransposeScore ? rows : k));
                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(qEvent);
                        copyL1Q_(l0Q, qTile);
                    }
                    if constexpr (IsShort) {
                        // Q and K share MTE1. Signal only after both copies, including a prefetched Q.
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(kEvent);
                    } else if (firstSlice) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(qEvent);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(qEvent);
                    }
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(kEvent);
                    if (depth == 0U) {
                        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(scoreEvent);
                    }
                    if constexpr (TransposeScore) {
                        auto score = GetTile(l0S, tla::MakeCoord(0U, 0U), tla::MakeShape(n, rows));
                        mm_(score, l0K, l0Q, GbsaKernelArch92::AlignUp(n, 16U), rows, k, depth == 0U);
                    } else {
                        auto score = GetTile(l0S, tla::MakeCoord(0U, 0U), tla::MakeShape(rows, n));
                        mm_(score, l0Q, l0K, rows, n, k, depth == 0U);
                    }
                    if (lastSlice) {
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(qEvent);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kEvent);
                }

                if (firstSlice) {
                    NpuArch::Arch::CrossCoreWaitFlag<4, PIPE_FIX>(scoreFlag);
                }
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(scoreEvent);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(scoreEvent);
                const uint32_t kvOffset = scoreSlice * L0_TILE_KV;
                auto ubTile =
                    GetTile(ubS, tla::MakeCoord(TransposeScore ? kvOffset : 0U, TransposeScore ? 0U : kvOffset),
                            tla::MakeShape(GbsaKernelArch92::AlignUp(TransposeScore ? n : rows, 8U),
                                           GbsaKernelArch92::AlignUp(TransposeScore ? rows : n, 16U)));
                copyScore(ubTile, l0S);
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(scoreEvent);
            }
        }
        NpuArch::Arch::CrossCoreSetFlag<4, PIPE_FIX>(scoreFlag);
    }

private:
    static_assert(std::is_same_v<ElementQ, ElementK> &&
                  (sizeof(ElementQ) == 2U || std::is_same_v<ElementQ, fp8_e4m3fn_t>));
    static constexpr uint32_t CACHE_LINE_WORDS = 8U;
    static constexpr uint32_t RECORD_WORDS = isPaged ? 4U : 2U;

    template <class TensorK>
    __aicore__ inline void PrefetchDirectKey(TensorK& gmK, AscendC::GlobalTensor<uint64_t> descriptors,
                                             const GbsaRegularA6::DirectKv& direct, uint32_t tile, uint32_t group,
                                             uint32_t slot, uint32_t dim, uint32_t rows)
    {
        const uint32_t event = EVENT_ID1 + slot;
        auto key =
            tla::MakeTensor(l1K_[slot], tla::MakeLayout<ElementK, LayoutL1K>(dim, rows), NpuArch::Arch::PositionL1{});
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(event);
        LoadKeyGroup<true>(gmK, key, descriptors, dim, direct, tile, group, rows);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(event);
    }

    // Like A5, invalidate the entire ready batch before issuing any preloads.
    // Each descriptor reserves a header line and at least one record line.
    static __aicore__ inline void PrefetchReadyGroups(AscendC::GlobalTensor<uint64_t> descriptors, uint32_t groupWords,
                                                      uint32_t begin, uint32_t end)
    {
        for (uint32_t group = begin; group < end; ++group) {
            auto info = descriptors[group * groupWords];
            AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                              AscendC::DcciDst::CACHELINE_OUT>(info);
            AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                              AscendC::DcciDst::CACHELINE_OUT>(info[CACHE_LINE_WORDS]);
        }
        for (uint32_t group = begin; group < end; ++group) {
            auto info = descriptors[group * groupWords];
            AscendC::DataCachePreload(info, static_cast<int64_t>(0));
            AscendC::DataCachePreload(info[CACHE_LINE_WORDS], static_cast<int64_t>(0));
        }
    }

    static __aicore__ inline void RefreshGroup(AscendC::GlobalTensor<uint64_t> groupInfo)
    {
        AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                          AscendC::DcciDst::CACHELINE_OUT>(groupInfo);
        RefreshRecordLines(groupInfo, CACHE_LINE_WORDS, groupInfo.GetValue(0));
    }

    static __aicore__ inline void RefreshRecordLines(AscendC::GlobalTensor<uint64_t> groupInfo, uint32_t firstWord,
                                                     uint32_t count)
    {
        const uint32_t recordEnd = CACHE_LINE_WORDS + count * RECORD_WORDS;
        for (uint32_t word = firstWord; word < recordEnd; word += CACHE_LINE_WORDS) {
            AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                              AscendC::DcciDst::CACHELINE_OUT>(groupInfo[word]);
        }
        for (uint32_t word = firstWord; word < recordEnd; word += CACHE_LINE_WORDS) {
            AscendC::DataCachePreload(groupInfo[word], static_cast<int64_t>(0));
        }
    }

    template <bool IsShort, class TensorK, class TensorL1K>
    static __aicore__ inline void LoadKeyGroup(TensorK& gmK, TensorL1K& l1K, AscendC::GlobalTensor<uint64_t> groupInfo,
                                               uint32_t dim, const GbsaRegularA6::DirectKv& direct, uint32_t tile,
                                               uint32_t group, uint32_t rows)
    {
        constexpr uint32_t elementsPerC0 = NpuArch::BYTE_PER_C0 / sizeof(ElementK);
        const auto& src = gmK.data();
        const auto& storage = l1K.data();
        const AscendC::LocalTensor<ElementK> l1Base(AscendC::TPosition::A1, 0, ArchTag::L1_SIZE / sizeof(ElementK));
        const uint32_t dstAddress = static_cast<uint32_t>(reinterpret_cast<uint64_t>(storage.GetPhyAddr()) -
                                                          reinterpret_cast<uint64_t>(l1Base.GetPhyAddr()));
        const AscendC::LocalTensor<ElementK> dst(AscendC::TPosition::A1, dstAddress, storage.GetSize());
        const uint32_t dstRowStride = TransposeScore ? tla::get<0, 0>(l1K.stride()) : tla::get<1, 0>(l1K.stride());
        const uint32_t dstBase = l1K.layout()(l1K.coord());
        AscendC::Nd2NzParams params;
        params.dValue = dim;
        params.srcDValue = tla::get<1>(gmK.stride());
        params.dstNzC0Stride =
            (TransposeScore ? tla::get<1, 1>(l1K.stride()) : tla::get<0, 1>(l1K.stride())) / elementsPerC0;
        params.dstNzNStride = dstRowStride / elementsPerC0;
        if constexpr (IsShort) {
            if (direct.indices != nullptr) {
                direct.CopyGroup<true>(src, dst, params, tile, group, rows, dstBase, dstRowStride);
                return;
            }
        }
        const __gm__ uint64_t* records = groupInfo.GetPhyAddr();
        const uint32_t blockCount = records[0];
        if constexpr (IsShort) {
            // The first record line is already hot. Reuse the count needed by the copy loop.
            RefreshRecordLines(groupInfo, 2U * CACHE_LINE_WORDS, blockCount);
        }
        uint32_t rowOffset = 0;
        for (uint32_t record = 0; record < blockCount; ++record) {
            const uint32_t word = CACHE_LINE_WORDS + record * RECORD_WORDS;
            const uint64_t meta = records[word + (isPaged ? 2U : 1U)];
            const uint32_t length = static_cast<uint32_t>(meta) >> 1U;
            params.ndNum = 1U + static_cast<uint32_t>(meta & 1U);
            params.nValue = length;
            params.srcNdMatrixStride = static_cast<uint32_t>(meta >> 32U);
            params.dstNzMatrixStride = length * dstRowStride;
            AscendC::DataCopy(dst[dstBase + rowOffset * dstRowStride], src[records[word]], params);
            rowOffset += params.ndNum * length;
        }
    }

    AscendC::LocalTensor<ElementQ> l1Q_;
    AscendC::LocalTensor<ElementK> l1K_[2];
    AscendC::LocalTensor<ElementQ> l0Q_[L0_STAGES];
    AscendC::LocalTensor<ElementK> l0K_[L0_STAGES];
    AscendC::LocalTensor<Accumulator> l0S_[L0_STAGES];
    NpuArch::Gemm::Tile::TileMmadTla<ArchTag, ElementQ, LayoutL1A> mm_;
    std::conditional_t<TransposeScore, typename TileCopy::CopyL1ToL0B, typename TileCopy::CopyL1ToL0A> copyL1Q_;
    std::conditional_t<TransposeScore, typename TileCopy::CopyL1ToL0A, typename TileCopy::CopyL1ToL0B> copyL1K_;
    uint32_t kGroupRows_;
    uint32_t kL1Slots_;
};

} // namespace GbsaKernelArch92

#endif // GBSA_BLOCK_MMAD_QK_ARCH92_HPP
