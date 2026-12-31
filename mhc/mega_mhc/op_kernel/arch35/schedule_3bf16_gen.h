/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_SCHEDULE_3BF16_GEN_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_SCHEDULE_3BF16_GEN_H

#include "compute/mega_mhc_3bf16_compute.h"
#include "schedule_mk.h"

namespace MegaMhc::Schedule {
using namespace AscendC;

constexpr uint32_t kPhiPackMaxTileElements = 512U;
constexpr uint32_t kPhiPackChunkElements = 64U;

/** Split FP32 phi or unscale pre-packed 3BF16 phi into workspace for generalized 3BF16 projection. */
template <bool SCALED_OUTPUT = false, bool TwoParts = false>
__aicore__ inline void PackPhiPhase(Kernel::Tensors<bfloat16_t>& tensors, const MegaMhcTilingData& tiling)
{
    if ASCEND_IS_AIV {
        const uint32_t aivId = GetBlockIdx();
        const uint32_t totalChunks = tiling.k / kPhiPackChunkElements;
        const uint32_t baseChunks = totalChunks / tiling.activeAiv;
        const uint32_t remainder = totalChunks % tiling.activeAiv;
        const uint32_t chunkBegin = aivId * baseChunks + (aivId < remainder ? aivId : remainder);
        const uint32_t chunkCount = baseChunks + static_cast<uint32_t>(aivId < remainder);
        if (chunkCount == 0U) {
            return;
        }

        TPipe pipe;
        TBuf<TPosition::VECCALC> srcBuf;
        TBuf<TPosition::VECCALC> dst0Buf;
        TBuf<TPosition::VECCALC> dst1Buf;
        TBuf<TPosition::VECCALC> dst2Buf;
        const uint32_t maxElems = kProjectionColumns * kPhiPackMaxTileElements;
        Kernel::InitUbBuffer(&pipe, srcBuf, maxElems * sizeof(float));
        Kernel::InitUbBuffer(&pipe, dst0Buf, maxElems * sizeof(bfloat16_t));
        Kernel::InitUbBuffer(&pipe, dst1Buf, maxElems * sizeof(bfloat16_t));
        if constexpr (!TwoParts) {
            Kernel::InitUbBuffer(&pipe, dst2Buf, maxElems * sizeof(bfloat16_t));
        }
        auto src = srcBuf.Get<float>();
        auto dst0 = dst0Buf.Get<bfloat16_t>();
        auto dst1 = dst1Buf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> dst2;
        if constexpr (!TwoParts) {
            dst2 = dst2Buf.Get<bfloat16_t>();
        }

        const uint64_t partPlane = static_cast<uint64_t>(kProjectionColumns) * tiling.k;
        uint32_t kOffset = chunkBegin * kPhiPackChunkElements;
        uint32_t remaining = chunkCount * kPhiPackChunkElements;
        while (remaining > 0U) {
            const uint32_t tileK = remaining < kPhiPackMaxTileElements ? remaining : kPhiPackMaxTileElements;
            const uint32_t rowGapElems = tiling.k - tileK;
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            if (tiling.phiPrePacked != 0U) {
                DataCopyExtParams loadParams{static_cast<uint16_t>(kProjectionColumns),
                                             static_cast<uint32_t>(tileK * sizeof(bfloat16_t)),
                                             static_cast<uint32_t>(rowGapElems * sizeof(bfloat16_t)), 0U, 0U};
                DataCopyPadExtParams<bfloat16_t> padParams{false, 0U, 0U, 0U};
                DataCopyPad(dst0, tensors.packedPhiIn[kOffset], loadParams, padParams);
                DataCopyPad(dst1, tensors.packedPhiIn[partPlane + kOffset], loadParams, padParams);
                if constexpr (!TwoParts) {
                    DataCopyPad(dst2, tensors.packedPhiIn[2ULL * partPlane + kOffset], loadParams, padParams);
                }
            } else {
                DataCopyExtParams loadParams{static_cast<uint16_t>(kProjectionColumns),
                                             static_cast<uint32_t>(tileK * sizeof(float)),
                                             static_cast<uint32_t>(rowGapElems * sizeof(float)), 0U, 0U};
                DataCopyPadExtParams<float> padParams{false, 0U, 0U, 0U};
                DataCopyPad(src, tensors.phi[kOffset], loadParams, padParams);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            auto high = reinterpret_cast<__ubuf__ bfloat16_t*>(dst0.GetPhyAddr());
            auto mid = reinterpret_cast<__ubuf__ bfloat16_t*>(dst1.GetPhyAddr());
            auto low = TwoParts ? nullptr : reinterpret_cast<__ubuf__ bfloat16_t*>(dst2.GetPhyAddr());
            const uint32_t elements = kProjectionColumns * tileK;
            if (tiling.phiPrePacked != 0U) {
                Compute::UnscalePackedPhi3Bf16Plane(mid, elements, 1.0f / 256.0f);
                if constexpr (!TwoParts) {
                    Compute::UnscalePackedPhi3Bf16Plane(low, elements, 1.0f / 65536.0f);
                }
            } else {
                auto phi = reinterpret_cast<__ubuf__ float*>(src.GetPhyAddr());
                Compute::DecomposePhiTile<SCALED_OUTPUT, TwoParts>(phi, high, mid, low, elements);
            }

            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyExtParams storeParams{static_cast<uint16_t>(kProjectionColumns),
                                          static_cast<uint32_t>(tileK * sizeof(bfloat16_t)), 0U,
                                          static_cast<uint32_t>(rowGapElems * sizeof(bfloat16_t)), 0U};
            DataCopyPad(tensors.packedPhi[kOffset], dst0, storeParams);
            DataCopyPad(tensors.packedPhi[partPlane + kOffset], dst1, storeParams);
            if constexpr (!TwoParts) {
                DataCopyPad(tensors.packedPhi[2ULL * partPlane + kOffset], dst2, storeParams);
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);

            kOffset += tileK;
            remaining -= tileK;
        }
    }
}

/** Publish all AIV writes (x2Out + packedPhi) before both AIC MTE2 and AIV MTE2 read them. */
struct General3Bf16Handoff : MkHandoff {
    __aicore__ inline static void WaitRows(uint16_t readyFlag = Kernel::kPairReadyFlag)
    {
        if ASCEND_IS_AIV {
            CrossCoreSetFlag<0, PIPE_MTE3>(kMkRowsReadyFlag);
            CrossCoreWaitFlag<0, PIPE_MTE3>(kMkRowsReadyFlag);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            CrossCoreSetFlag<Kernel::kPairSyncMode, PIPE_MTE3>(readyFlag);
        }
        if ASCEND_IS_AIC {
            CrossCoreWaitFlag<Kernel::kPairSyncMode, PIPE_MTE2>(readyFlag);
            CrossCoreWaitFlag<Kernel::kPairSyncMode, PIPE_MTE2>(readyFlag + Kernel::kSubblockFlagOffset);
        }
    }
};

/** Run generalized 3BF16 projection: AIC runs BF16 3-part Mmad directly from GM; AIV computes partialRms. */
__aicore__ inline void RunProjection3Bf16Phase(Kernel::Tensors<bfloat16_t>& tensors, const MegaMhcTilingData& tiling)
{
    TPipe pipe;
    if ASCEND_IS_AIC {
        Cube::ProjectionCube3Bf16 cube;
        cube.Init(&pipe, &tiling);
        const uint32_t aicIndex = GetBlockIdx();
        const uint32_t mIndex = aicIndex / tiling.kGrid;
        const uint32_t kIndex = aicIndex % tiling.kGrid;
        const uint32_t l1TileCount = Kernel::PlannedL1TileCount(tiling, kIndex);
        const uint64_t kStart = Kernel::PlannedKStart(tiling, kIndex);

        for (uint32_t wave = 0U; wave < tiling.mWaveCount; ++wave) {
            const uint32_t mRows = Kernel::GetWaveRows(tiling, mIndex, wave);
            if (mRows == 0U) {
                continue;
            }
            const uint64_t mStart =
                static_cast<uint64_t>(wave) * tiling.rowsPerWave + static_cast<uint64_t>(mIndex) * tiling.mTile;
            for (uint32_t tile = 0U; tile < l1TileCount; ++tile) {
                uint32_t kCount = 0U;
                uint32_t l0FullLoops = 0U;
                uint32_t l0Tail = 0U;
                uint32_t tailLoadKStep = 0U;
                Kernel::GetPlannedL1Tile(tiling, kIndex, tile, kCount, l0FullLoops, l0Tail, tailLoadKStep);
                const uint64_t kTileStart = kStart + static_cast<uint64_t>(tile) * tiling.l1K;
                const uint32_t l1Slot = (wave * l1TileCount + tile) & 1U;

                cube.LoadB(tensors.packedPhi, static_cast<uint32_t>(kTileStart), kCount, l1Slot);
                cube.LoadA(tensors.x2Out, mStart, static_cast<uint32_t>(kTileStart), mRows, tiling.nzM, kCount, l1Slot);

                const uint32_t groupIndex = static_cast<uint32_t>(kTileStart / tiling.partialGroupK);
                const uint64_t groupEnd = static_cast<uint64_t>(groupIndex + 1U) * tiling.partialGroupK;
                const bool firstInPartial = kTileStart == static_cast<uint64_t>(groupIndex) * tiling.partialGroupK;
                const bool lastInPartial = kTileStart + kCount >= groupEnd || kTileStart + kCount == tiling.k;
                const uint64_t partialOffset = SeparatePartials::Offset(tiling, groupIndex, mStart);
                cube.ComputeL1Tile(mRows, tiling.nzM, l0FullLoops, l0Tail, tailLoadKStep, firstInPartial, lastInPartial,
                                   l1Slot, tensors.partialMm, partialOffset);
            }
        }
        cube.End();
    }

    if ASCEND_IS_AIV {
        TBuf<TPosition::VECCALC> rmsRowsBuffer;
        TBuf<TPosition::VECCALC> x2Tile0Buffer;
        TBuf<TPosition::VECCALC> x2Tile1Buffer;
        Kernel::InitUbBuffer(&pipe, rmsRowsBuffer, tiling.projectionRows * sizeof(float));
        const uint32_t tileElements = tiling.projectionRows * tiling.l1K;
        Kernel::InitUbBuffer(&pipe, x2Tile0Buffer, tileElements * sizeof(bfloat16_t));
        Kernel::InitUbBuffer(&pipe, x2Tile1Buffer, tileElements * sizeof(bfloat16_t));
        LocalTensor<float> rmsRows = rmsRowsBuffer.Get<float>();
        LocalTensor<bfloat16_t> x2Tile0 = x2Tile0Buffer.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> x2Tile1 = x2Tile1Buffer.Get<bfloat16_t>();
        __ubuf__ float* rmsRowsPtr = reinterpret_cast<__ubuf__ float*>(rmsRows.GetPhyAddr());

        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID3);

        const uint32_t aivBlockIndex = GetBlockIdx();
        const uint32_t aicIndex = aivBlockIndex / Kernel::kAivPerAic;
        const uint32_t subblock = GetSubBlockIdx();
        const uint32_t mIndex = aicIndex / tiling.kGrid;
        const uint32_t kIndex = aicIndex % tiling.kGrid;
        const uint32_t firstRows = tiling.projectionRows;
        const uint32_t l1TileCount = Kernel::PlannedL1TileCount(tiling, kIndex);
        const uint64_t kStart = Kernel::PlannedKStart(tiling, kIndex);

        for (uint32_t wave = 0U; wave < tiling.mWaveCount; ++wave) {
            const uint32_t mRows = Kernel::GetWaveRows(tiling, mIndex, wave);
            const uint64_t mStart =
                static_cast<uint64_t>(wave) * tiling.rowsPerWave + static_cast<uint64_t>(mIndex) * tiling.mTile;
            const uint32_t rowStart = subblock == 0U ? 0U : firstRows;
            const uint32_t rowCount =
                subblock == 0U ? (mRows < firstRows ? mRows : firstRows) : (mRows > firstRows ? mRows - firstRows : 0U);
            if (rowCount == 0U) {
                continue;
            }
            Kernel::ZeroFp32Values(rmsRowsPtr, rowCount);
            for (uint32_t tile = 0U; tile < l1TileCount; ++tile) {
                const uint32_t kCount = Kernel::PlannedL1TileKCount(tiling, kIndex, tile);
                const uint64_t kTileStart = kStart + static_cast<uint64_t>(tile) * tiling.l1K;
                const auto input = (tile & 1U) == 0U ? x2Tile0 : x2Tile1;
                const auto next = (tile & 1U) == 0U ? x2Tile1 : x2Tile0;
                const event_t event = (tile & 1U) == 0U ? EVENT_ID2 : EVENT_ID3;
                const event_t nextEvent = (tile & 1U) == 0U ? EVENT_ID3 : EVENT_ID2;
                if (tile == 0U) {
                    PrefetchProjectionRows(tensors, tiling, mStart + rowStart, rowCount, kTileStart, kCount, input,
                                           event);
                }
                WaitFlag<HardEvent::MTE2_V>(event);
                if (tile + 1U < l1TileCount) {
                    PrefetchProjectionRows(tensors, tiling, mStart + rowStart, rowCount, kTileStart + tiling.l1K,
                                           Kernel::PlannedL1TileKCount(tiling, kIndex, tile + 1U), next, nextEvent);
                }
                Compute::AccumulateProjectionSquaresBf16(reinterpret_cast<__ubuf__ bfloat16_t*>(input.GetPhyAddr()),
                                                         rowCount, kCount, rmsRowsPtr);
                SetFlag<HardEvent::V_MTE2>(event);
            }
            Kernel::CopyUbToGlobal<float>(tensors.partialRms,
                                          static_cast<uint64_t>(kIndex) * tiling.totalRows + mStart + rowStart, rmsRows,
                                          rowCount);
        }

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
    }
}

/** General projection accepts FP32 or prepacked BF16 Phi. */
template <bool WITH_MID, bool WITH_RMS0>
__aicore__ inline void RunGeneral3Bf16Schedule(Kernel::Tensors<bfloat16_t>& tensors, const MegaMhcTilingData& tiling)
{
    RunStages<General3Bf16Handoff>(
        [&]() __aicore__ {
            RunMkProducerPhase<bfloat16_t, WITH_MID, WITH_RMS0>(tensors, tiling);
            PackPhiPhase(tensors, tiling);
        },
        [&]() __aicore__ { RunProjection3Bf16Phase(tensors, tiling); },
        [&]() __aicore__ { RunMkEpiloguePhase<bfloat16_t>(tensors, tiling); });
}

} // namespace MegaMhc::Schedule

#endif // OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_SCHEDULE_3BF16_GEN_H
