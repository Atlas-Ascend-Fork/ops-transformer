/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_PROJECTION_CUBE_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_PROJECTION_CUBE_H

#include "../mega_mhc_tiling_key.h"
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

namespace MegaMhc::Cube {
using namespace AscendC;

constexpr uint32_t kMinimumProjectionStages = 2U;
constexpr uint32_t kL1AReuseEventBase = 2U;
constexpr uint16_t kL1BEvent0 = 0U;
constexpr uint16_t kL1BEvent1 = 1U;
constexpr uint16_t kL1AEvent0 = 2U;
constexpr uint16_t kL1AEvent1 = 3U;
constexpr uint16_t kL0AEventBase = 3U;
// TPipe reserves M_MTE1 events 0..2. Reuse 3..4 for A and 5..6 for B.
constexpr uint16_t kL0BEventBase = kL0AEventBase + 2U;
constexpr uint16_t kL0BReadyEventBase = 2U;

/** FP32/HF32 Cube micro-pipeline using Host-planned tiles. */
template <bool USE_HF32>
class ProjectionCube {
public:
    /** Allocate the exact planned L1/L0 slots and select HF32 mode on the Cube participant. */
    __aicore__ inline void Init(TPipe* pipe, const MegaMhcTilingData* tiling, uint32_t residentWaveTiles = 0U)
    {
        tiling_ = tiling;
        const uint64_t residentBytes =
            (tiling_->l1BOffsetElements + static_cast<uint64_t>(residentWaveTiles) * tiling_->l1BSlotElements) *
            sizeof(float);
        pipe->InitBuffer(l1Buffer_,
                         static_cast<uint32_t>(residentWaveTiles == 0U ? tiling_->l1PeakBytes : residentBytes));
        LocalTensor<float> l1Base = l1Buffer_.Get<float>();
        aL1_ = l1Base;
        bL1_ = l1Base[tiling_->l1BOffsetElements];

        aL0_[0] = LocalTensor<float>(TPosition::A2, 0, tiling_->l0ASlotElements);
        aL0_[1] = LocalTensor<float>(TPosition::A2, static_cast<uint64_t>(tiling_->l0ASlotElements) * sizeof(float),
                                     tiling_->l0ASlotElements);
        bL0_[0] = LocalTensor<float>(TPosition::B2, 0, tiling_->l0BSlotElements);
        bL0_[1] = LocalTensor<float>(TPosition::B2, static_cast<uint64_t>(tiling_->l0BSlotElements) * sizeof(float),
                                     tiling_->l0BSlotElements);
        const uint32_t cSlots = tiling_->projectionMStages > kMinimumProjectionStages ? tiling_->projectionMStages :
                                                                                        kMinimumProjectionStages;
        for (uint32_t slot = 0U; slot < cSlots; ++slot) {
            cL0_[slot] = LocalTensor<float>(TPosition::CO1,
                                            static_cast<uint64_t>(slot) * tiling_->l0CSlotElements * sizeof(float),
                                            tiling_->l0CSlotElements);
        }

        SetFlag<HardEvent::MTE1_MTE2>(kL1BEvent0);
        SetFlag<HardEvent::MTE1_MTE2>(kL1BEvent1);
        const uint32_t a1BufCount = L1ABuffers(tiling_->reservedPad);
        for (uint32_t slot = 0U; slot < a1BufCount; ++slot) {
            SetFlag<HardEvent::MTE1_MTE2>(kL1AReuseEventBase + slot);
        }
        SetFlag<HardEvent::M_MTE1>(kL0AEventBase);
        SetFlag<HardEvent::M_MTE1>(kL0AEventBase + 1U);
        for (uint32_t slot = 0U; slot < cSlots; ++slot) {
            SetFlag<HardEvent::FIX_M>(slot);
        }
        if (tiling_->projectionBResident != 0U) {
            SetFlag<HardEvent::M_MTE1>(kL0BEventBase);
            SetFlag<HardEvent::M_MTE1>(kL0BEventBase + 1U);
        }
        if ASCEND_IS_AIC {
            // Set both Cube precision controls explicitly.
            SetHF32Mode(USE_HF32 ? 1 : 0);
            SetHF32TransMode(USE_HF32 ? 1 : 0);
        }
    }

    /** Issue ND-to-NZ DMA; the consumer waits for this slot independently. */
    __aicore__ inline void PrefetchA(const GlobalTensor<float>& stageGm, uint64_t stageOffset, uint32_t mRows,
                                     uint32_t nzM, uint32_t kCount, uint32_t slot, uint32_t srcStride = 0U)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(slot + kL1AReuseEventBase);
        LocalTensor<float> destination = aL1_[slot * tiling_->l1ASlotElements];
        Nd2NzParams params;
        params.ndNum = 1;
        params.nValue = mRows;
        params.dValue = kCount;
        params.srcNdMatrixStride = 1;
        params.srcDValue = srcStride == 0U ? tiling_->l1K : srcStride;
        params.dstNzC0Stride = nzM;
        params.dstNzNStride = 1;
        params.dstNzMatrixStride = 1;
        DataCopy(destination, stageGm[stageOffset], params);
        SetFlag<HardEvent::MTE2_MTE1>(slot + kL1AReuseEventBase);
    }

    __aicore__ inline void WaitA(uint32_t slot)
    {
        WaitFlag<HardEvent::MTE2_MTE1>(slot + kL1AReuseEventBase);
    }

    /** Copy the planned [M,K] FP32 activation slice from GM staging into an L1 NZ slot. */
    __aicore__ inline void LoadA(const GlobalTensor<float>& stageGm, uint64_t stageOffset, uint32_t mRows, uint32_t nzM,
                                 uint32_t kCount, uint32_t slot)
    {
        PrefetchA(stageGm, stageOffset, mRows, nzM, kCount, slot);
        WaitA(slot);
    }

    /** Consume the local reuse token for an A slot already filled by the paired AIV MTE3. */
    __aicore__ inline void AcceptDirectA(uint32_t slot)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(slot + kL1AReuseEventBase);
    }

    /** Copy the planned [Q,K] FP32 projection-weight slice into its transposed L1 NZ slot. */
    __aicore__ inline void LoadB(const GlobalTensor<float>& phiGm, uint32_t kStart, uint32_t kCount, uint32_t slot,
                                 bool waveResident = false)
    {
        if (!waveResident) {
            WaitFlag<HardEvent::MTE1_MTE2>(slot);
        }
        const uint16_t event = static_cast<uint16_t>(waveResident ? kL1BEvent0 : slot);
        EnqueuePreloadB(phiGm, kStart, kCount, slot);
        SetFlag<HardEvent::MTE2_MTE1>(event);
        WaitFlag<HardEvent::MTE2_MTE1>(event);
    }

    /** Enqueue one immutable Phi panel; the caller owns its completion handshake. */
    __aicore__ inline void EnqueuePreloadB(const GlobalTensor<float>& phiGm, uint32_t kStart, uint32_t kCount,
                                           uint32_t bSlot)
    {
        LocalTensor<float> destination = bL1_[static_cast<uint64_t>(bSlot) * tiling_->l1BSlotElements];
        Nd2NzParams params;
        params.ndNum = 1;
        params.nValue = kProjectionColumns;
        params.dValue = kCount;
        params.srcNdMatrixStride = 1;
        params.srcDValue = tiling_->k;
        params.dstNzC0Stride = tiling_->nzN;
        params.dstNzNStride = 1;
        params.dstNzMatrixStride = 1;
        DataCopy(destination, phiGm[kStart], params);
    }

    __aicore__ inline void SignalPreloadBComplete(uint16_t event = kL1BEvent0)
    {
        SetFlag<HardEvent::MTE2_MTE1>(event);
    }

    __aicore__ inline void WaitPreloadBComplete(uint16_t event = kL1BEvent0)
    {
        WaitFlag<HardEvent::MTE2_MTE1>(event);
    }

    /** Compute one host-sized L1 tile and Fixpipe the completed K partial to padded [group,M,NZ_N]. */
    template <bool REUSE_B = false, bool RESIDENT_B = false>
    __aicore__ inline void ComputeL1Tile(uint32_t mRows, uint32_t nzM, uint32_t l0FullLoops, uint32_t l0Tail,
                                         uint32_t tailLoadKStep, bool firstInPartial, bool lastInPartial,
                                         uint32_t l1Slot, const GlobalTensor<float>& partialGm, uint64_t partialOffset,
                                         uint32_t bSlot = 0U, uint32_t mStage = 0U, bool releaseB = true,
                                         bool waveResident = false, uint64_t partialPlaneStride = 0U,
                                         bool explicitBSlot = false)
    {
        if constexpr (REUSE_B) {
            cSlot_ = mStage;
        }
        if (firstInPartial && partialPlaneStride == 0U) {
            WaitFlag<HardEvent::FIX_M>(cSlot_);
        }
        uint32_t l0Slot = 0;
        const uint32_t l0Count = l0FullLoops + static_cast<uint32_t>(l0Tail != 0);
        if constexpr (RESIDENT_B) {
            if (mStage == 0U) {
                WaitFlag<HardEvent::M_MTE1>(bSlot + kL0BEventBase);
                for (uint32_t panelPart = 0U; panelPart < l0Count; ++panelPart) {
                    const uint32_t panelStep = panelPart >= l0FullLoops ? tailLoadKStep : tiling_->fullL0LoadKStep;
                    const uint32_t panelOffset = panelPart * tiling_->baseK * tiling_->nzN;
                    LoadB2(bL1_[bSlot * tiling_->l1BSlotElements + panelOffset], bL0_[bSlot][panelOffset], panelStep);
                }
                SetFlag<HardEvent::MTE1_M>(bSlot + kL0BReadyEventBase);
                WaitFlag<HardEvent::MTE1_M>(bSlot + kL0BReadyEventBase);
            }
        }
        for (uint32_t l0Index = 0; l0Index < l0Count; ++l0Index) {
            const bool l0IsTail = l0Index >= l0FullLoops;
            const uint32_t loadKStep = l0IsTail ? tailLoadKStep : tiling_->fullL0LoadKStep;
            const uint32_t aOffset = l0Index * tiling_->baseK * nzM;
            const uint32_t bOffset = l0Index * tiling_->baseK * tiling_->nzN;
            WaitFlag<HardEvent::M_MTE1>(l0Slot + kL0AEventBase);

            LoadA2(aL1_[l1Slot * tiling_->l1ASlotElements + aOffset], aL0_[l0Slot], loadKStep);
            if constexpr (!RESIDENT_B) {
                LoadB2(bL1_[((REUSE_B || waveResident || explicitBSlot) ? bSlot : l1Slot) * tiling_->l1BSlotElements +
                            bOffset],
                       bL0_[l0Slot], loadKStep);
            }
            SetFlag<HardEvent::MTE1_M>(l0Slot);
            WaitFlag<HardEvent::MTE1_M>(l0Slot);

            MmadParams params;
            params.m = nzM;
            params.n = REUSE_B ? kProjectionColumns : tiling_->nzN;
            params.k = l0IsTail ? l0Tail : tiling_->baseK;
            params.disableGemv = true;
            params.cmatrixInitVal = partialPlaneStride != 0U || (firstInPartial && l0Index == 0);
            params.cmatrixSource = false;
            // M_FIX/FIX_M own L0C synchronization; padded MMAD rows must not leave unit flags occupied.
            params.unitFlag = 0;
            if (partialPlaneStride != 0U) {
                WaitFlag<HardEvent::FIX_M>(cSlot_);
            }
            Mmad(cL0_[cSlot_], aL0_[l0Slot], bL0_[RESIDENT_B ? bSlot : l0Slot][RESIDENT_B ? bOffset : 0U], params);
            if (tiling_->mmadNeedsBarrier != 0U) {
                PipeBarrier<PIPE_M>();
            }
            SetFlag<HardEvent::M_MTE1>(l0Slot + kL0AEventBase);
            l0Slot ^= 1U;
            if (partialPlaneStride != 0U) {
                WritePartial(partialGm[partialOffset + l0Index * partialPlaneStride], mRows, nzM);
            }
        }

        if (lastInPartial && partialPlaneStride == 0U) {
            WritePartial(partialGm[partialOffset], mRows, nzM);
        }
        SetFlag<HardEvent::MTE1_MTE2>(l1Slot + kL1AReuseEventBase);
        if constexpr (REUSE_B) {
            if (releaseB) {
                SetFlag<HardEvent::MTE1_MTE2>(bSlot);
                if constexpr (RESIDENT_B) {
                    SetFlag<HardEvent::M_MTE1>(bSlot + kL0BEventBase);
                }
            }
        } else if (releaseB && !waveResident) {
            SetFlag<HardEvent::MTE1_MTE2>(explicitBSlot ? bSlot : l1Slot);
        }
    }

    /** Drain both L0/L1 pipelines and restore the Cube precision mode before returning. */
    __aicore__ inline void End()
    {
        WaitFlag<HardEvent::MTE1_MTE2>(kL1BEvent0);
        WaitFlag<HardEvent::MTE1_MTE2>(kL1BEvent1);
        const uint32_t a1BufCount = L1ABuffers(tiling_->reservedPad);
        for (uint32_t slot = 0U; slot < a1BufCount; ++slot) {
            WaitFlag<HardEvent::MTE1_MTE2>(kL1AReuseEventBase + slot);
        }
        WaitFlag<HardEvent::M_MTE1>(kL0AEventBase);
        WaitFlag<HardEvent::M_MTE1>(kL0AEventBase + 1U);
        const uint32_t cSlots = tiling_->projectionMStages > kMinimumProjectionStages ? tiling_->projectionMStages :
                                                                                        kMinimumProjectionStages;
        for (uint32_t slot = 0U; slot < cSlots; ++slot) {
            WaitFlag<HardEvent::FIX_M>(slot);
        }
        if (tiling_->projectionBResident != 0U) {
            WaitFlag<HardEvent::M_MTE1>(kL0BEventBase);
            WaitFlag<HardEvent::M_MTE1>(kL0BEventBase + 1U);
        }
        if ASCEND_IS_AIC {
            if constexpr (USE_HF32) {
                SetHF32Mode(0);
                SetHF32TransMode(0);
            }
        }
    }

private:
    /** Load A from L1 NZ into L0A. */
    __aicore__ inline void LoadA2(const LocalTensor<float>& source, const LocalTensor<float>& destination,
                                  uint32_t loadKStep)
    {
        LoadData2DParamsV2 params;
        params.mStartPosition = 0;
        params.kStartPosition = 0;
        params.mStep = tiling_->loadMStride;
        params.kStep = loadKStep;
        params.srcStride = tiling_->loadMStride;
        params.dstStride = tiling_->loadMStride;
        params.ifTranspose = false;
        LoadData(destination, source, params);
    }

    /** Load B from L1 NZ into L0B. */
    __aicore__ inline void LoadB2(const LocalTensor<float>& source, const LocalTensor<float>& destination,
                                  uint32_t loadKStep)
    {
        LoadData2DParamsV2 params;
        params.mStartPosition = 0;
        params.kStartPosition = 0;
        params.mStep = tiling_->loadNStride;
        params.kStep = loadKStep;
        params.srcStride = tiling_->loadNStride;
        params.dstStride = tiling_->loadNStride;
        params.ifTranspose = false;
        LoadData(destination, source, params);
    }

    /** Store partial = A * B^T, then rotate L0C so the next partial can overlap this Fixpipe. */
    __aicore__ inline void WritePartial(const GlobalTensor<float>& destination, uint32_t mRows, uint32_t nzM)
    {
        SetFlag<HardEvent::M_FIX>(cSlot_);
        WaitFlag<HardEvent::M_FIX>(cSlot_);
        DataCopyCO12DstParams params;
        params.nSize = tiling_->nzN;
        params.mSize = mRows;
        params.dstStride = tiling_->nzN;
        params.srcStride = nzM;
        params.quantPre = QuantMode_t::NoQuant;
        params.nz2ndEn = true;
        params.unitFlag = 0;
        SetFixpipeNz2ndFlag(1, 1, 1);
        DataCopy(destination, cL0_[cSlot_], params);
        SetFlag<HardEvent::FIX_M>(cSlot_);
        cSlot_ ^= 1U;
    }

    const MegaMhcTilingData* tiling_ = nullptr;
    TBuf<TPosition::A1> l1Buffer_;
    LocalTensor<float> aL1_;
    LocalTensor<float> bL1_;
    LocalTensor<float> aL0_[2];
    LocalTensor<float> bL0_[2];
    LocalTensor<float> cL0_[kMaxProjectionMStages];
    uint32_t cSlot_ = 0;
};

/** Generalized 3BF16 Cube projection: reads BF16 x2 and 3-part BF16 phi directly from GM into L1 NZ. */
class ProjectionCube3Bf16 {
public:
    static constexpr uint32_t kPhiParts = 3U;

    __aicore__ inline void Init(TPipe* pipe, const MegaMhcTilingData* tiling, uint32_t residentWaveTiles = 0U)
    {
        tiling_ = tiling;
        const uint64_t residentBytes =
            (tiling_->l1BOffsetElements + static_cast<uint64_t>(residentWaveTiles) * tiling_->l1BSlotElements) *
            sizeof(float);
        pipe->InitBuffer(l1Buffer_,
                         static_cast<uint32_t>(residentWaveTiles == 0U ? tiling_->l1PeakBytes : residentBytes));
        LocalTensor<bfloat16_t> l1Base = l1Buffer_.Get<bfloat16_t>();
        aL1_ = l1Base;
        bL1_ = l1Base[tiling_->l1BOffsetElements];

        aL0_[0] = LocalTensor<bfloat16_t>(TPosition::A2, 0, tiling_->l0ASlotElements);
        aL0_[1] =
            LocalTensor<bfloat16_t>(TPosition::A2, static_cast<uint64_t>(tiling_->l0ASlotElements) * sizeof(bfloat16_t),
                                    tiling_->l0ASlotElements);
        bL0_[0] = LocalTensor<bfloat16_t>(TPosition::B2, 0, tiling_->l0BSlotElements);
        bL0_[1] =
            LocalTensor<bfloat16_t>(TPosition::B2, static_cast<uint64_t>(tiling_->l0BSlotElements) * sizeof(bfloat16_t),
                                    tiling_->l0BSlotElements);
        cL0_[0] = LocalTensor<float>(TPosition::CO1, 0, tiling_->l0CSlotElements);
        cL0_[1] = LocalTensor<float>(TPosition::CO1, static_cast<uint64_t>(tiling_->l0CSlotElements) * sizeof(float),
                                     tiling_->l0CSlotElements);

        SetFlag<HardEvent::MTE1_MTE2>(kL1BEvent0);
        SetFlag<HardEvent::MTE1_MTE2>(kL1BEvent1);
        SetFlag<HardEvent::MTE1_MTE2>(kL1AEvent0);
        SetFlag<HardEvent::MTE1_MTE2>(kL1AEvent1);
        SetFlag<HardEvent::M_MTE1>(kL0AEventBase);
        SetFlag<HardEvent::M_MTE1>(kL0AEventBase + 1U);
        SetFlag<HardEvent::M_MTE1>(kL0BEventBase);
        SetFlag<HardEvent::M_MTE1>(kL0BEventBase + 1U);
        SetFlag<HardEvent::FIX_M>(0);
        SetFlag<HardEvent::FIX_M>(1);
    }

    __aicore__ inline void LoadA(const GlobalTensor<bfloat16_t>& x2Gm, uint64_t mStart, uint32_t kStart, uint32_t mRows,
                                 uint32_t nzM, uint32_t kCount, uint32_t bufIdx)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(bufIdx + kL1AReuseEventBase);
        LocalTensor<bfloat16_t> destination = aL1_[bufIdx * tiling_->l1ASlotElements];
        Nd2NzParams params;
        params.ndNum = 1;
        params.nValue = mRows;
        params.dValue = kCount;
        params.srcNdMatrixStride = 1;
        params.srcDValue = tiling_->k;
        params.dstNzC0Stride = nzM;
        params.dstNzNStride = 1;
        params.dstNzMatrixStride = 1;
        DataCopy(destination, x2Gm[mStart * tiling_->k + kStart], params);
        SetFlag<HardEvent::MTE2_MTE1>(bufIdx + kL1AReuseEventBase);
        WaitFlag<HardEvent::MTE2_MTE1>(bufIdx + kL1AReuseEventBase);
    }

    __aicore__ inline void LoadB(const GlobalTensor<bfloat16_t>& packedPhiGm, uint32_t kStart, uint32_t kCount,
                                 uint32_t bufIdx)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(bufIdx);
        Nd2NzParams params;
        params.ndNum = 1;
        params.nValue = kProjectionColumns;
        params.dValue = kCount;
        params.srcNdMatrixStride = 1;
        params.srcDValue = tiling_->k;
        params.dstNzC0Stride = tiling_->nzN;
        params.dstNzNStride = 1;
        params.dstNzMatrixStride = 1;
        const uint64_t partPlane = static_cast<uint64_t>(kProjectionColumns) * tiling_->k;
        for (uint32_t part = 0U; part < kPhiParts; ++part) {
            LocalTensor<bfloat16_t> destination = bL1_[(bufIdx * kPhiParts + part) * tiling_->l1BSlotElements];
            DataCopy(destination, packedPhiGm[static_cast<uint64_t>(part) * partPlane + kStart], params);
        }
        SetFlag<HardEvent::MTE2_MTE1>(bufIdx);
        WaitFlag<HardEvent::MTE2_MTE1>(bufIdx);
    }

    __aicore__ inline void ComputeL1Tile(uint32_t mRows, uint32_t nzM, uint32_t l0FullLoops, uint32_t l0Tail,
                                         uint32_t tailLoadKStep, bool firstInPartial, bool lastInPartial,
                                         uint32_t l1BufIdx, const GlobalTensor<float>& partialGm,
                                         uint64_t partialOffset)
    {
        if (firstInPartial) {
            WaitFlag<HardEvent::FIX_M>(cSlot_);
        }
        uint32_t aBufIdx = 0U;
        uint32_t bBufIdx = 0U;
        const uint32_t l0Count = l0FullLoops + static_cast<uint32_t>(l0Tail != 0U);
        for (uint32_t l0Index = 0U; l0Index < l0Count; ++l0Index) {
            const bool l0IsTail = l0Index >= l0FullLoops;
            const uint32_t loadKStep = l0IsTail ? tailLoadKStep : tiling_->fullL0LoadKStep;
            const uint32_t aOffset = l0Index * tiling_->baseK * nzM;
            const uint32_t bOffset = l0Index * tiling_->baseK * tiling_->nzN;

            WaitFlag<HardEvent::M_MTE1>(aBufIdx + kL0AEventBase);
            LoadA2(aL1_[l1BufIdx * tiling_->l1ASlotElements + aOffset], aL0_[aBufIdx], loadKStep);
            SetFlag<HardEvent::MTE1_M>(aBufIdx);
            WaitFlag<HardEvent::MTE1_M>(aBufIdx);

            // Accumulate from smallest (part 2) to largest (part 0) in FP32 L0C while reusing aL0_[aBufIdx].
            for (uint32_t pIdx = 0U; pIdx < kPhiParts; ++pIdx) {
                const uint32_t part = (kPhiParts - 1U) - pIdx;
                WaitFlag<HardEvent::M_MTE1>(bBufIdx + kL0BEventBase);
                LoadB2(bL1_[(l1BufIdx * kPhiParts + part) * tiling_->l1BSlotElements + bOffset], bL0_[bBufIdx],
                       loadKStep);
                SetFlag<HardEvent::MTE1_M>(bBufIdx + kL0BReadyEventBase);
                WaitFlag<HardEvent::MTE1_M>(bBufIdx + kL0BReadyEventBase);

                MmadParams params;
                params.m = nzM;
                params.n = tiling_->nzN;
                params.k = l0IsTail ? l0Tail : tiling_->baseK;
                params.disableGemv = true;
                params.cmatrixInitVal = firstInPartial && l0Index == 0U && pIdx == 0U;
                params.cmatrixSource = false;
                params.unitFlag = 0;
                Mmad(cL0_[cSlot_], aL0_[aBufIdx], bL0_[bBufIdx], params);
                if (tiling_->mmadNeedsBarrier != 0U) {
                    PipeBarrier<PIPE_M>();
                }
                SetFlag<HardEvent::M_MTE1>(bBufIdx + kL0BEventBase);
                bBufIdx ^= 1U;
            }
            SetFlag<HardEvent::M_MTE1>(aBufIdx + kL0AEventBase);
            aBufIdx ^= 1U;
        }
        if (lastInPartial) {
            WritePartial(partialGm[partialOffset], mRows, nzM);
        }
        SetFlag<HardEvent::MTE1_MTE2>(l1BufIdx + kL1AReuseEventBase);
        SetFlag<HardEvent::MTE1_MTE2>(l1BufIdx);
    }

    __aicore__ inline void End()
    {
        WaitFlag<HardEvent::MTE1_MTE2>(kL1BEvent0);
        WaitFlag<HardEvent::MTE1_MTE2>(kL1BEvent1);
        WaitFlag<HardEvent::MTE1_MTE2>(kL1AEvent0);
        WaitFlag<HardEvent::MTE1_MTE2>(kL1AEvent1);
        WaitFlag<HardEvent::M_MTE1>(kL0AEventBase);
        WaitFlag<HardEvent::M_MTE1>(kL0AEventBase + 1U);
        WaitFlag<HardEvent::M_MTE1>(kL0BEventBase);
        WaitFlag<HardEvent::M_MTE1>(kL0BEventBase + 1U);
        WaitFlag<HardEvent::FIX_M>(0);
        WaitFlag<HardEvent::FIX_M>(1);
    }

private:
    __aicore__ inline void LoadA2(const LocalTensor<bfloat16_t>& source, const LocalTensor<bfloat16_t>& destination,
                                  uint32_t loadKStep)
    {
        LoadData2DParamsV2 params;
        params.mStartPosition = 0;
        params.kStartPosition = 0;
        params.mStep = tiling_->loadMStride;
        params.kStep = loadKStep;
        params.srcStride = tiling_->loadMStride;
        params.dstStride = tiling_->loadMStride;
        params.ifTranspose = false;
        LoadData(destination, source, params);
    }

    __aicore__ inline void LoadB2(const LocalTensor<bfloat16_t>& source, const LocalTensor<bfloat16_t>& destination,
                                  uint32_t loadKStep)
    {
        LoadData2DParamsV2 params;
        params.mStartPosition = 0;
        params.kStartPosition = 0;
        params.mStep = tiling_->loadNStride;
        params.kStep = loadKStep;
        params.srcStride = tiling_->loadNStride;
        params.dstStride = tiling_->loadNStride;
        params.ifTranspose = false;
        LoadData(destination, source, params);
    }

    __aicore__ inline void WritePartial(const GlobalTensor<float>& destination, uint32_t mRows, uint32_t nzM)
    {
        SetFlag<HardEvent::M_FIX>(cSlot_);
        WaitFlag<HardEvent::M_FIX>(cSlot_);
        DataCopyCO12DstParams params;
        params.nSize = tiling_->nzN;
        params.mSize = mRows;
        params.dstStride = tiling_->nzN;
        params.srcStride = nzM;
        params.quantPre = QuantMode_t::NoQuant;
        params.nz2ndEn = true;
        params.unitFlag = 0;
        SetFixpipeNz2ndFlag(1, 1, 1);
        DataCopy(destination, cL0_[cSlot_], params);
        SetFlag<HardEvent::FIX_M>(cSlot_);
        cSlot_ ^= 1U;
    }

    const MegaMhcTilingData* tiling_ = nullptr;
    TBuf<TPosition::A1> l1Buffer_;
    LocalTensor<bfloat16_t> aL1_;
    LocalTensor<bfloat16_t> bL1_;
    LocalTensor<bfloat16_t> aL0_[2];
    LocalTensor<bfloat16_t> bL0_[2];
    LocalTensor<float> cL0_[2];
    uint32_t cSlot_ = 0;
};

} // namespace MegaMhc::Cube

#endif // OPS_TRANSFORMER_MHC_MEGA_MHC_PROJECTION_CUBE_H
