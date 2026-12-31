/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_TRANSFER_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_TRANSFER_H

#include <type_traits>
#include "mega_mhc_tiling_key.h"
#include "mega_mhc_common.h"
#include "compute/projection_cube.h"

namespace MegaMhc::Transfer {
using namespace AscendC;

/** One ready/consumed pair per AIV. GM is reusable after MTE2, direct L1 only after MTE1. */
template <ProjectionTransport TRANSPORT>
class PairCredits {
    using Traits = ProjectionTraits<TRANSPORT>;
    static constexpr auto kConsumerPipe = Traits::kReturnAfterLoad ? PIPE_MTE2 : PIPE_MTE1;

    __aicore__ inline static void ReturnPair(uint32_t bufIdx)
    {
        const uint16_t first = static_cast<uint16_t>(Kernel::kPairConsumedFlag + bufIdx * 2U);
        CrossCoreSetFlag<Kernel::kPairSyncMode, kConsumerPipe>(first);
        CrossCoreSetFlag<Kernel::kPairSyncMode, kConsumerPipe>(
            static_cast<uint16_t>(first + Kernel::kSubblockFlagOffset));
    }

public:
    static constexpr bool kPackedNz = Traits::kPackedNz;
    static constexpr bool kReturnAfterLoad = Traits::kReturnAfterLoad;

    __aicore__ inline static void AfterLoad(uint32_t bufIdx = 0U)
    {
        if constexpr (Traits::kReturnAfterLoad) {
            ReturnPair(bufIdx);
        }
    }

    __aicore__ inline static void AfterConsume(uint32_t bufIdx = 0U)
    {
        if constexpr (!Traits::kReturnAfterLoad) {
            ReturnPair(bufIdx);
        }
    }

    /** Allocate two empty-slot credits for each of the paired AIV producers. */
    __aicore__ inline static void SeedPairCredits()
    {
        if ASCEND_IS_AIC {
            for (uint32_t subblock = 0U; subblock < Kernel::kAivPerAic; ++subblock) {
                const uint16_t flag =
                    static_cast<uint16_t>(Kernel::kPairConsumedFlag + subblock * Kernel::kSubblockFlagOffset);
                CrossCoreSetFlag<Kernel::kPairSyncMode, PIPE_MTE1>(flag);
                CrossCoreSetFlag<Kernel::kPairSyncMode, PIPE_MTE1>(flag);
            }
        }
    }

    /** Acquire one FIFO slot credit BEFORE any MTE3 write can overwrite that slot. */
    __aicore__ inline static void AcquireBuffer()
    {
        CrossCoreWaitFlag<Kernel::kPairSyncMode, PIPE_MTE3>(Kernel::kPairConsumedFlag);
    }

    __aicore__ inline static void AcquireSlot()
    {
        AcquireBuffer();
    }

    /** Publish READY after all row stores; AIV uses local flag IDs in pair mode. */
    __aicore__ inline static void PublishReady()
    {
        CrossCoreSetFlag<Kernel::kPairSyncMode, PIPE_MTE3>(Kernel::kPairReadyFlag);
    }

    /** Drain the two returned credits, including credits for empty halves and waves. */
    __aicore__ inline static void DrainCredits()
    {
        CrossCoreWaitFlag<Kernel::kPairSyncMode, PIPE_MTE3>(Kernel::kPairConsumedFlag);
        CrossCoreWaitFlag<Kernel::kPairSyncMode, PIPE_MTE3>(Kernel::kPairConsumedFlag);
    }

    __aicore__ inline static void WaitReady(uint32_t subblock)
    {
        CrossCoreWaitFlag<Kernel::kPairSyncMode, kConsumerPipe>(
            static_cast<uint16_t>(Kernel::kPairReadyFlag + subblock * Kernel::kSubblockFlagOffset));
    }

    __aicore__ inline static void ReturnCredit(uint32_t subblock)
    {
        CrossCoreSetFlag<Kernel::kPairSyncMode, kConsumerPipe>(
            static_cast<uint16_t>(Kernel::kPairConsumedFlag + subblock * Kernel::kSubblockFlagOffset));
    }

    __aicore__ inline static void WaitPair(uint32_t bufIdx = 0U)
    {
        const uint16_t first = static_cast<uint16_t>(Kernel::kPairReadyFlag + bufIdx * 2U);
        CrossCoreWaitFlag<Kernel::kPairSyncMode, kConsumerPipe>(first);
        CrossCoreWaitFlag<Kernel::kPairSyncMode, kConsumerPipe>(
            static_cast<uint16_t>(first + Kernel::kSubblockFlagOffset));
    }

    /** Per-slot mode-4 counters hold at most one token; legacy zero-slot callers keep their protocol. */
    __aicore__ inline static void SeedPairCredits(uint32_t bufCount, bool pooledPair = false)
    {
        if (pooledPair) {
            SeedPairCredits();
            return;
        }
        if ASCEND_IS_AIC {
            for (uint32_t subblock = 0U; subblock < Kernel::kAivPerAic; ++subblock) {
                for (uint32_t bufIdx = 0U; bufIdx < bufCount; ++bufIdx) {
                    const uint16_t flag = static_cast<uint16_t>(Kernel::kPairConsumedFlag + bufIdx * 2U +
                                                                subblock * Kernel::kSubblockFlagOffset);
                    CrossCoreSetFlag<Kernel::kPairSyncMode, PIPE_MTE1>(flag);
                }
            }
        }
    }

    __aicore__ inline static void AcquireBuffer(uint32_t bufIdx)
    {
        const uint16_t flag = static_cast<uint16_t>(Kernel::kPairConsumedFlag + bufIdx * 2U);
        CrossCoreWaitFlag<Kernel::kPairSyncMode, PIPE_MTE3>(flag);
    }

    __aicore__ inline static void PublishReady(uint32_t bufIdx)
    {
        const uint16_t flag = static_cast<uint16_t>(Kernel::kPairReadyFlag + bufIdx * 2U);
        CrossCoreSetFlag<Kernel::kPairSyncMode, PIPE_MTE3>(flag);
    }

    __aicore__ inline static void DrainCredits(uint32_t bufCount, bool pooledPair = false)
    {
        if (pooledPair) {
            DrainCredits();
            return;
        }
        for (uint32_t bufIdx = 0U; bufIdx < bufCount; ++bufIdx) {
            AcquireBuffer(bufIdx);
        }
    }
};

/** GM staging uses paired credits between AIV and AIC. */
class GmStage : public PairCredits<ProjectionTransport::GmStage> {
public:
    __aicore__ inline static void StoreAivRow(const GlobalTensor<float>& stage, uint64_t offset,
                                              const LocalTensor<float>& tile, uint32_t elements,
                                              const MegaMhcTilingData&)
    {
        Kernel::CopyUbToGlobal<float>(stage, offset, tile, elements);
    }

    /** READY follows the MTE3 store. Drain the slot event before UB reuse or exit. */
    __aicore__ inline static void StoreAivRowAsync(const GlobalTensor<float>& stage, uint64_t offset,
                                                   const LocalTensor<float>& tile, uint32_t elements,
                                                   const MegaMhcTilingData&, event_t event = EVENT_ID7)
    {
        SetFlag<HardEvent::V_MTE3>(event);
        WaitFlag<HardEvent::V_MTE3>(event);
        DataCopyExtParams params{1U, static_cast<uint32_t>(elements * sizeof(float)), 0U, 0U, 0U};
        DataCopyPad(stage[offset], tile, params);
        SetFlag<HardEvent::MTE3_V>(event);
    }

    __aicore__ inline static void StoreAivRow(const GlobalTensor<float>& stage, uint64_t offset,
                                              const LocalTensor<float>& tile, uint32_t, uint32_t, uint32_t rows,
                                              const MegaMhcTilingData& tiling)
    {
        StoreAivRow(stage, offset, tile, rows * tiling.l1K, tiling);
    }

    __aicore__ inline static void StoreAivRowAsync(const GlobalTensor<float>& stage, uint64_t offset,
                                                   const LocalTensor<float>& tile, uint32_t, uint32_t, uint32_t rows,
                                                   const MegaMhcTilingData& tiling, event_t event = EVENT_ID7)
    {
        StoreAivRowAsync(stage, offset, tile, rows * tiling.l1K, tiling, event);
    }

    template <bool USE_HF32>
    __aicore__ inline static void LoadA1(Cube::ProjectionCube<USE_HF32>& cube, const GlobalTensor<float>& stage,
                                         uint64_t stageOffset, uint32_t mRows, uint32_t nzM, uint32_t kCount,
                                         uint32_t bufIdx)
    {
        cube.LoadA(stage, stageOffset, mRows, nzM, kCount, bufIdx);
    }
};

/** Pair-mode UB -> L1 transfer; each eight-float source block maps to NZ[k/8,m,8]. */
class UbL1Stage : public PairCredits<ProjectionTransport::UbToL1> {
public:
    /** Synchronous NZ publication from UB to L1. */
    __aicore__ inline static void StoreAivRow(const GlobalTensor<float>& stage, uint64_t offset,
                                              const LocalTensor<float>& tile, uint32_t elements,
                                              const MegaMhcTilingData& tiling)
    {
        StoreAivRowAsync(stage, offset, tile, elements, tiling, EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }

    /** Copy NZ[k/8,row,8] in one DMA; READY follows MTE3 and each UB slot has its own completion event. */
    __aicore__ inline static void StoreAivRowAsync(const GlobalTensor<float>& stage, uint64_t offset,
                                                   const LocalTensor<float>& tile, uint32_t elements,
                                                   const MegaMhcTilingData& tiling, event_t event = EVENT_ID7)
    {
        const uint64_t pairOffset = offset % (static_cast<uint64_t>(kProjectionSlots) * tiling.mTile * tiling.l1K);
        const uint32_t bufIdx = static_cast<uint32_t>(pairOffset / (tiling.mTile * tiling.l1K));
        const uint32_t firstRow = static_cast<uint32_t>((pairOffset % (tiling.mTile * tiling.l1K)) / tiling.l1K);
        const uint32_t rows = elements / tiling.l1K;
        StoreAivRowAsync(stage, offset, tile, bufIdx, firstRow, rows, tiling, event);
    }

    __aicore__ inline static void StoreAivRow(const GlobalTensor<float>& stage, uint64_t offset,
                                              const LocalTensor<float>& tile, uint32_t bufIdx, uint32_t firstRow,
                                              uint32_t rows, const MegaMhcTilingData& tiling)
    {
        StoreAivRowAsync(stage, offset, tile, bufIdx, firstRow, rows, tiling, EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }

    /** Use the scheduler's L1 slot and row range directly. */
    __aicore__ inline static void StoreAivRowAsync(const GlobalTensor<float>&, uint64_t, const LocalTensor<float>& tile,
                                                   uint32_t bufIdx, uint32_t firstRow, uint32_t rows,
                                                   const MegaMhcTilingData& tiling, event_t event = EVENT_ID7)
    {
        LocalTensor<float> destination(
            TPosition::A1,
            (static_cast<uint64_t>(bufIdx) * tiling.l1ASlotElements + firstRow * Compute::kPackedNzRowStride) *
                sizeof(float),
            tiling.l1ASlotElements);
        SetFlag<HardEvent::V_MTE3>(event);
        WaitFlag<HardEvent::V_MTE3>(event);
        DataCopyParams params{static_cast<uint16_t>(tiling.l1K >> 3U), static_cast<uint16_t>(rows),
                              static_cast<uint16_t>(tiling.stageRowStride - rows),
                              static_cast<uint16_t>(tiling.nzM - rows)};
        DataCopy(destination, tile, params);
        SetFlag<HardEvent::MTE3_V>(event);
    }

    /** Activate an already populated A L1 slot; synchronization is owned by the transfer policy. */
    template <bool USE_HF32>
    __aicore__ inline static void LoadA1(Cube::ProjectionCube<USE_HF32>& cube, const GlobalTensor<float>&, uint64_t,
                                         uint32_t, uint32_t, uint32_t, uint32_t bufIdx)
    {
        cube.AcceptDirectA(bufIdx);
    }
};

template <ProjectionTransport TRANSPORT>
using StagePolicyT = std::conditional_t<TRANSPORT == ProjectionTransport::UbToL1, UbL1Stage, GmStage>;

} // namespace MegaMhc::Transfer

#endif // OPS_TRANSFORMER_MHC_MEGA_MHC_TRANSFER_H
