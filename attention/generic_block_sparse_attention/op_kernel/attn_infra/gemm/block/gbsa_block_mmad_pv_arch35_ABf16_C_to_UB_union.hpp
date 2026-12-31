/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GEMM_BLOCK_PV_ARCH35_ABF16_C2UB_UNION_HPP
#define GEMM_BLOCK_PV_ARCH35_ABF16_C2UB_UNION_HPP

// Included inside BlockMmadTla<MmadAtlasA5BsaPV>. Regular PV stays in the companion header.
// Union-only PV entry points. Keep Regular operator()/SparseVGroupL1Load/ComputePV untouched.
template <bool COMPACT_OFFSETS, class TensorB, class TensorL1B>
__aicore__ inline void SparseVGroupL1LoadUnion(TensorB& gBTensor, TensorL1B& l1BTensorTla,
                                               AscendC::GlobalTensor<uint64_t> groupInfo, uint32_t rowOffset,
                                               uint32_t embed)
{
    if constexpr (!COMPACT_OFFSETS) {
        SparseVGroupL1Load(gBTensor, l1BTensorTla, groupInfo, rowOffset, embed);
        return;
    } else {
        constexpr uint32_t defaultRecordWords = PAGED_CACHE_FLAG ? 4U : 2U;
        constexpr uint32_t elementsPerC0 = BYTE_PER_C0 / sizeof(ElementB);
        const auto& srcData = gBTensor.data();
        const auto& dstStorage = l1BTensorTla.data();
        // Rebind the existing L1 view with an explicit logical position.
        // Subtract the L1 base so the address is relative in CPU debug as well.
        const AscendC::LocalTensor<ElementB> l1Base(AscendC::TPosition::A1, 0, ArchTag::L1_SIZE / sizeof(ElementB));
        const uint32_t dstAddr =
            static_cast<uint32_t>((uint64_t)dstStorage.GetPhyAddr() - (uint64_t)l1Base.GetPhyAddr());
        const AscendC::LocalTensor<ElementB> dstData(AscendC::TPosition::A1, dstAddr, dstStorage.GetSize());
        const uint32_t dstRowStride = tla::get<0, 0>(l1BTensorTla.stride());
        const auto dstBase = l1BTensorTla.layout()(l1BTensorTla.coord());
        AscendC::Nd2NzParams copyParams;
        copyParams.dValue = embed;
        copyParams.srcDValue = tla::get<0>(gBTensor.stride());
        copyParams.dstNzC0Stride = tla::get<1, 1>(l1BTensorTla.stride()) / elementsPerC0;
        copyParams.dstNzNStride = dstRowStride / elementsPerC0;
        const __gm__ uint64_t* records = groupInfo.GetPhyAddr();
        const uint32_t blockCount = records[0];
        const uint32_t recordWords = PAGED_CACHE_FLAG ? static_cast<uint32_t>(records[1]) : defaultRecordWords;
        for (uint32_t i = 0; i < blockCount; ++i) {
            const uint32_t word = 8U + i * recordWords;
            const uint64_t sourceOffset = records[word + recordWords / 2U - 1U];
            const uint64_t lengthOrMeta = records[word + recordWords - 1U];
            const uint32_t curDealtLen = static_cast<uint32_t>(lengthOrMeta) >> 1U;
            const uint32_t ndNum = 1U + static_cast<uint32_t>(lengthOrMeta & 1U);
            copyParams.ndNum = ndNum;
            copyParams.nValue = curDealtLen;
            copyParams.srcNdMatrixStride = static_cast<uint32_t>(lengthOrMeta >> 32U);
            copyParams.dstNzMatrixStride = curDealtLen * dstRowStride;
            AscendC::DataCopy(dstData[dstBase + rowOffset * dstRowStride], srcData[sourceOffset], copyParams);
            rowOffset += ndNum * curDealtLen;
        }
    }
}

template <class TensorL1A, class TensorL1B, class TensorC>
__aicore__ inline void ComputePVSplitUnion(TensorL1A& l1ATensorTla, TensorL1B& l1BTensorTla, TensorC& ubCTensor,
                                           GemmCoord actualOriShape, uint32_t gatheredKvSTileIdx,
                                           uint64_t prefixSumL0AStages, uint64_t prefixSumL0BStages,
                                           Arch::CrossCoreFlag smToMm2Flag, Arch::CrossCoreFlag mm2ToReFlag,
                                           uint32_t l1BEventId, uint32_t vReadyBase, uint32_t kvOffsetGroupN)
{
    static_assert(PRECOMPUTE_SPARSE, "ComputePVSplitUnion requires precomputed sparse descriptors");
    using CopyL0CToDst = typename TileCopy_::template CopyL0CToDst<TensorC>;
    CopyL0CToDst copyL0CToDst;
    const uint32_t rowNum = actualOriShape[0];
    const uint32_t embed = actualOriShape[1];
    const uint32_t curBaseTileSize = actualOriShape[2];
    constexpr uint32_t mL0LoopNum = 1U;
    constexpr uint32_t nL0LoopNum = 2U;
    const uint32_t kL0LoopNum = CeilDiv(curBaseTileSize, L0_TILE_K);
    const uint32_t l0TileNTail = embed - L0_TILE_N;
    const uint32_t l0CBaseId = gatheredKvSTileIdx * nL0LoopNum;
    auto l0CLayoutTla = tla::MakeLayoutL0C(rowNum, L0_TILE_N);
    const uint32_t l0ABaseId = prefixSumL0AStages % L0_STAGES;
    const uint32_t l0BBaseId = prefixSumL0BStages % L0_STAGES;
    uint32_t vGroupIdx = 0;
    for (uint32_t kL0Itr = 0; kL0Itr < kL0LoopNum; kL0Itr++) {
        const uint32_t l0TileKAct = (kL0Itr == kL0LoopNum - 1U) ? (curBaseTileSize - kL0Itr * L0_TILE_K) : L0_TILE_K;
#pragma unroll
        for (uint32_t nL0Itr = 0; nL0Itr < nL0LoopNum; nL0Itr++) {
            const uint32_t l0TileNAct = nL0Itr == nL0LoopNum - 1U ? l0TileNTail : L0_TILE_N;
            const uint32_t l0CBufId = (l0CBaseId + nL0Itr) % L0_STAGES;
            const uint32_t l0CEventId = l0CBufId + 2;
            auto l0CTensorTla = tla::MakeTensor(l0CTensor[l0CBufId], l0CLayoutTla, Arch::PositionL0C{});
            for (uint32_t mL0Itr = 0; mL0Itr < mL0LoopNum; mL0Itr++) {
                uint32_t l0TileMAct = rowNum;
                auto l0CTensorTlaTile =
                    GetTile(l0CTensorTla, tla::MakeCoord(0, 0), tla::MakeShape(l0TileMAct, l0TileNAct));
                const uint32_t l0LoopCounter = kL0Itr * nL0LoopNum + nL0Itr;
                uint32_t l0ALoopCounter = l0ABaseId + kL0Itr;
                uint32_t l0BLoopCounter = l0BBaseId + l0LoopCounter;
                uint32_t l0ABufId = l0ALoopCounter % L0_STAGES;
                uint32_t l0BBufId = l0BLoopCounter % L0_STAGES;
                uint32_t l0AEventId = l0ABufId;
                uint32_t l0BEventId = l0BBufId + 2U;
                auto l0ALayoutTla = tla::MakeLayout<ElementA, LayoutTagL0A>(l0TileMAct, l0TileKAct);
                auto l0ATensorTla = tla::MakeTensor(l0ATensor[l0ABufId], l0ALayoutTla, Arch::PositionL0A{});
                // P is ready once the softmax handoff has completed. Its L0A
                // transfer need not wait for the independent V group in L1.
                if (nL0Itr == 0U) {
                    auto l1ATensorTlaTile = GetTile(l1ATensorTla, tla::MakeCoord(0, kL0Itr * L0_TILE_K),
                                                    tla::MakeShape(l0TileMAct, l0TileKAct));
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventId);
                    copyL1ToL0A(l0ATensorTla, l1ATensorTlaTile);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0AEventId);
                    if (kL0Itr * L0_TILE_K == vGroupIdx * kvOffsetGroupN) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(vReadyBase + vGroupIdx);
                        ++vGroupIdx;
                    }
                }
                auto l1BTensorTlaTile = GetTile(l1BTensorTla, tla::MakeCoord(kL0Itr * L0_TILE_K, nL0Itr * L0_TILE_N),
                                                tla::MakeShape(l0TileKAct, l0TileNAct));
                auto l0BLayoutTla = tla::MakeLayout<ElementB, LayoutTagL0B>(l0TileKAct, l0TileNAct);
                auto l0BTensorTla = tla::MakeTensor(l0BTensor[l0BBufId], l0BLayoutTla, Arch::PositionL0B{});

                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventId);
                copyL1ToL0B(l0BTensorTla, l1BTensorTlaTile);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0BEventId);

                if ((nL0Itr == nL0LoopNum - 1) && (kL0Itr == kL0LoopNum - 1)) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventId);
                }
                // Release L1 P after its last copy. Both MMADs retain the L0A copy.
                if ((nL0Itr == 0U) && (kL0Itr == kL0LoopNum - 1)) {
                    SetCrossCoreSync<4, PIPE_MTE1>(smToMm2Flag);
                }

                bool initMmad = (kL0Itr == 0);
                uint32_t l0TileMAligned = RoundUp(l0TileMAct, 16);
                if (nL0Itr == 0U) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0AEventId);
                }
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0BEventId);
                if (kL0Itr == 0) {
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CEventId);
                }
                tileMmad(l0CTensorTlaTile, l0ATensorTla, l0BTensorTla, l0TileMAligned, l0TileNAct, l0TileKAct,
                         initMmad);
                if (nL0Itr == nL0LoopNum - 1U) {
                    // The second MMAD must finish reading P before reusing L0A.
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventId);
                }
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventId);
            }
            if (kL0Itr + 1U == kL0LoopNum) {
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(l0CEventId);
            }
        }
    }
#pragma unroll
    for (uint32_t nL0Itr = 0; nL0Itr < nL0LoopNum; nL0Itr++) {
        const uint32_t l0TileNAct = nL0Itr == nL0LoopNum - 1U ? l0TileNTail : L0_TILE_N;
        const uint32_t l0CBufId = (l0CBaseId + nL0Itr) % L0_STAGES;
        const uint32_t l0CEventId = l0CBufId + 2;
        auto l0CTensorTla =
            tla::MakeTensor(l0CTensor[l0CBufId], tla::MakeLayoutL0C(rowNum, l0TileNAct), Arch::PositionL0C{});
        if (nL0Itr == 0) {
            WaitCrossCoreSync<4, PIPE_FIX>(mm2ToReFlag);
        }
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(l0CEventId);
        uint32_t nFixPAligned8 = RoundUp(l0TileNAct, 8);
        auto ubCTensorTlaTile =
            GetTile(ubCTensor, tla::MakeCoord(0, nL0Itr * L0_TILE_N), tla::MakeShape(rowNum, nFixPAligned8));
        copyL0CToDst(ubCTensorTlaTile, l0CTensorTla);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CEventId);
    }
    SetCrossCoreSync<4, PIPE_FIX>(mm2ToReFlag);
}

template <bool COMPACT_OFFSETS, bool PIPELINE_OPT, bool PAGE_RING, class TensorB, class TensorC>
__aicore__ inline void RunUnion(TensorB& gBTensor, TensorC& ubCTensor, GemmCoord actualOriShape,
                                uint32_t gatheredKvSTileIdx, uint64_t prefixSumL0AStages, uint64_t prefixSumL0BStages,
                                Arch::CrossCoreFlag smToMm2Flag, Arch::CrossCoreFlag mm2ToReFlag, uint64_t tokenStride,
                                AscendC::GlobalTensor<uint64_t> kvOffsetInfo, uint32_t kvOffsetGroupWords,
                                uint32_t kvOffsetGroupN, uint32_t pipelineIndex = 0xffffffffU, bool singlePage = false)
{
    static_assert(PRECOMPUTE_SPARSE, "RunUnion requires precomputed sparse descriptors");
    const uint32_t rowNum = actualOriShape[0];
    const uint32_t embed = actualOriShape[1];
    const uint32_t curBaseTileSize = actualOriShape[2];
    const uint32_t l1BBufId = gatheredKvSTileIdx & (l1BBufNum - 1U);
    const uint32_t l1BEventId = l1BBufId + 3U;
    uint32_t l1ABufId = gatheredKvSTileIdx % l1ABufNum;
    if constexpr (PAGE_RING) {
        // Only direct pages advance P across Q groups. In the descriptor
        // loop pipelineIndex selects a descriptor slot, not a P buffer.
        l1ABufId = (singlePage ? pipelineIndex : gatheredKvSTileIdx) % l1ABufNum;
    }
    auto l1BLayoutTla = tla::MakeLayout<ElementB, LayoutTagL1B>(curBaseTileSize, embed);
    auto l1BTensorTla = tla::MakeTensor(l1BTensor[l1BBufId], l1BLayoutTla, Arch::PositionL1{});
    auto l1ALayoutTla = tla::MakeLayout<ElementA, LayoutTagL1A>(rowNum, curBaseTileSize);
    auto l1ATensorTla = tla::MakeTensor(l1ATensor[l1ABufId], l1ALayoutTla, Arch::PositionL1{});
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventId);
    const uint32_t vGroupNum = CeilDiv(curBaseTileSize, kvOffsetGroupN);
    const uint32_t vReadyBase = EVENT_ID3 + l1BBufId * CeilDiv(l1BTileK, kvOffsetGroupN);
    for (uint32_t groupIdx = 0; groupIdx < vGroupNum; ++groupIdx) {
        bool loadedDirectPage = false;
        if constexpr (PAGE_RING) {
            if (singlePage) {
                using CopyGmToL1B = typename TileCopy_::template CopyGmToL1B<TensorB>;
                CopyGmToL1B copy;
                const uint32_t offset = groupIdx * kvOffsetGroupN;
                const uint32_t rows = min(kvOffsetGroupN, curBaseTileSize - offset);
                auto gm = tla::MakeTensor(gBTensor.data()[static_cast<uint64_t>(offset) * tokenStride],
                                          gBTensor.layout(), Arch::PositionGM{});
                auto src = GetTile(gm, tla::MakeCoord(0U, 0U), tla::MakeShape(rows, embed));
                auto dst = GetTile(l1BTensorTla, tla::MakeCoord(offset, 0U), tla::MakeShape(rows, embed));
                copy(dst, src);
                loadedDirectPage = true;
            }
        }
        if (!loadedDirectPage) {
            SparseVGroupL1LoadUnion<COMPACT_OFFSETS>(
                gBTensor, l1BTensorTla, kvOffsetInfo[groupIdx * kvOffsetGroupWords], groupIdx * kvOffsetGroupN, embed);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(vReadyBase + groupIdx);
    }
    uint32_t freeSlot = gatheredKvSTileIdx;
    if constexpr (COMPACT_OFFSETS || PAGE_RING) {
        freeSlot = pipelineIndex != 0xffffffffU ? pipelineIndex : gatheredKvSTileIdx;
    }
    const uint32_t freeFlag = GbsaKernelArch35::KV_OFFSET_FLAG_BASE + freeSlot % GbsaKernelArch35::KV_OFFSET_STAGES;
    bool publishFreeFlag = true;
    if constexpr (PAGE_RING) {
        publishFreeFlag = !singlePage;
    }
    if (publishFreeFlag) {
        AscendC::CrossCoreSetFlag<4, PIPE_S>(freeFlag);
        AscendC::CrossCoreSetFlag<4, PIPE_S>(freeFlag + V0_V1_FLAG_ID_OFFSET);
    }
    WaitCrossCoreSync<4, PIPE_MTE1>(smToMm2Flag);
    if (embed <= L0_TILE_N) {
        ComputePV<1U>(l1ATensorTla, l1BTensorTla, ubCTensor, actualOriShape, gatheredKvSTileIdx, prefixSumL0AStages,
                      prefixSumL0BStages, smToMm2Flag, mm2ToReFlag, l1BEventId, vReadyBase, kvOffsetGroupN);
    } else if constexpr (PIPELINE_OPT) {
        ComputePVSplitUnion(l1ATensorTla, l1BTensorTla, ubCTensor, actualOriShape, gatheredKvSTileIdx,
                            prefixSumL0AStages, prefixSumL0BStages, smToMm2Flag, mm2ToReFlag, l1BEventId, vReadyBase,
                            kvOffsetGroupN);
    } else {
        ComputePV<2U>(l1ATensorTla, l1BTensorTla, ubCTensor, actualOriShape, gatheredKvSTileIdx, prefixSumL0AStages,
                      prefixSumL0BStages, smToMm2Flag, mm2ToReFlag, l1BEventId, vReadyBase, kvOffsetGroupN);
    }
}

#endif // GEMM_BLOCK_PV_ARCH35_ABF16_C2UB_UNION_HPP
