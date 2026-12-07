/* *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fia_kernel_hp_decode_arch31.h
 * \brief arch31 高性能 decode kernel（GQA head-pack，S1==1，HeadDim 编译期固定）
 */
#ifndef FIA_KERNEL_HP_DECODE_ARCH31_H
#define FIA_KERNEL_HP_DECODE_ARCH31_H

#include "fia_kernel_base_arch31.h"
#include "fia_block_cube_nonquant_arch31.h"
#include "fia_block_vec_nonquant_arch31.h"

namespace AttentionCommonArch31 {

template <typename FIAT, typename CubeBlockType = FiaBlockCubeNonQuantArch31<FIAT>,
          typename VecBlockType = FiaBlockVecNonQuantArch31<FIAT>>
class FiaKernelHpDecodeArch31 : public FiaKernelBaseArch31<FIAT> {
public:
    using Base = FiaKernelBaseArch31<FIAT>;
    using Q_T = typename FIAT::queryType;
    using KV_T = typename FIAT::kvType;
    using OUT_T = typename FIAT::outputType;

    using Base::attentionOutGm;
    using Base::attenMaskGm;
    using Base::constInfo;
    using Base::HeadDim;
    using Base::keyGm;
    using Base::mm1ResGm;
    using Base::mm2ResGm;
    using Base::queryGm;
    using Base::softmaxPFp16Gm;
    using Base::valueGm;

    __aicore__ inline FiaKernelHpDecodeArch31() {}

    __aicore__ inline void Init(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* value,
                                __gm__ uint8_t* attenMask, __gm__ uint8_t* attentionOut, __gm__ uint8_t* workspace,
                                __gm__ uint8_t* tiling, TPipe* pipe)
    {
        this->InitBase(query, key, value, attenMask, attentionOut, workspace, tiling);
        cubeService.Init(queryGm, keyGm, valueGm, mm1ResGm, softmaxPFp16Gm, mm2ResGm, constInfo, pipe);
        vecService.Init(mm1ResGm, softmaxPFp16Gm, mm2ResGm, attentionOutGm, attenMaskGm, attenMask, constInfo, pipe);
    }

    __aicore__ inline void Process()
    {
        ProcessDecodeHpHeadPack();
    }

private:
    __aicore__ inline void ProcessDecodeHpHeadPack()
    {
        constexpr uint32_t S1_HP = 1U;
        uint32_t B = static_cast<uint32_t>(constInfo.batchSize);
        uint32_t H = static_cast<uint32_t>(constInfo.qHeadNum);
        uint32_t KvH = static_cast<uint32_t>(constInfo.kvHeadNum);
        uint32_t gPack = (KvH > 0U) ? (H / KvH) : 1U;
        uint32_t S2 = static_cast<uint32_t>(constInfo.kvSeqSize);
        uint32_t D = HeadDim();
        uint32_t N_BASE = constInfo.nBaseSize;
        uint32_t dInner = constInfo.dInner;
        uint32_t procIdx = 0U;

        if (this->hasTensorMask_) {
            SetFlag<HardEvent::V_MTE2>(ARCH31_EVENT_ID_MASK);
            SetFlag<HardEvent::V_MTE2>(ARCH31_EVENT_ID_MASK1);
        }
        SetFlag<HardEvent::M_MTE1>(ARCH31_EVENT_ID_L0AB);
        SetFlag<HardEvent::M_MTE1>(ARCH31_EVENT_ID_L0AB_MM1);
        SetFlag<HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_QP);
        SetFlag<HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_Q0);
        SetFlag<HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_K);
        SetFlag<HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_K1);
        SetFlag<HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_V);
        SetFlag<HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_V1);
        SetFlag<HardEvent::FIX_M>(ARCH31_EVENT_ID_L0C);
        SetFlag<HardEvent::FIX_M>(ARCH31_EVENT_ID_L0C_M2);
        SetFlag<HardEvent::MTE1_MTE3>(ARCH31_EVENT_ID_PL1FREE_P0);
        SetFlag<HardEvent::MTE1_MTE3>(ARCH31_EVENT_ID_PL1FREE_P1);
        SetFlag<HardEvent::MTE3_MTE1>(ARCH31_EVENT_ID_MTE3_DRAIN);

        for (uint32_t bIdx = 0; bIdx < B; bIdx++) {
            for (uint32_t kvHeadIdx = 0; kvHeadIdx < KvH; kvHeadIdx++) {
                uint32_t h0 = kvHeadIdx * gPack;
                vecService.InitAccumulators(gPack, dInner);

                // Q（gPack 个 head）在整个 S2 循环内不变，载入一次常驻 L1。
                RunInfoArch31 qInfo;
                qInfo.mDeal = gPack;
                qInfo.qGmOffset = (static_cast<uint64_t>(bIdx) * H + h0) * S1_HP * D;
                cubeService.LoadQToL1(qInfo);
                cubeService.LoadQToL0(qInfo);

                bool firstTile = true;
                bool firstTileV = true;
                if (this->hasTensorMask_) {
                    RunInfoArch31 m0;
                    m0.mDeal = gPack;
                    m0.nDeal = Min(N_BASE, S2);
                    m0.maskSlot = procIdx & 1U;
                    m0.attenMaskGmOffset = static_cast<uint64_t>(bIdx) * constInfo.attenMaskBatchStride;
                    vecService.CopyAttenMaskGmToUb(m0);
                }
                WaitFlag<HardEvent::MTE3_MTE1>(ARCH31_EVENT_ID_MTE3_DRAIN);

                for (uint32_t s2Tile = 0; s2Tile < S2; s2Tile += N_BASE) {
                    uint32_t pp = procIdx & 1U;
                    uint32_t nDeal = Min(N_BASE, S2 - s2Tile);
                    RunInfoArch31 info;
                    info.pOutSlot = pp;
                    info.maskSlot = pp;
                    info.bIdx = bIdx;
                    info.hIdx = h0;
                    info.kvHeadIdx = kvHeadIdx;
                    info.s1Tile = 0;
                    info.mDeal = gPack;
                    info.nDeal = nDeal;
                    info.dInner = dInner;
                    info.s2Stride = (S2 + 15U) & ~15U;
                    info.isFirstS2Loop = firstTile;
                    info.isLastS2Loop = (s2Tile + N_BASE >= S2);
                    info.isGlobalLastTile = (bIdx + 1 == B) && (kvHeadIdx + 1 == KvH) && (s2Tile + N_BASE >= S2);
                    info.qGmOffset = (static_cast<uint64_t>(bIdx) * H + h0) * S1_HP * D;
                    info.mm2ResGmOffset = (static_cast<uint64_t>(bIdx) * H + h0) * S1_HP * D;
                    info.outGmOffset = info.qGmOffset;
                    info.kGmOffset = (static_cast<uint64_t>(bIdx * KvH + kvHeadIdx) * S2 + s2Tile) * D;
                    info.vGmOffset = info.kGmOffset;
                    info.pGmOffset = (static_cast<uint64_t>(bIdx * H + h0) * S1_HP) * info.s2Stride + s2Tile;
                    info.mm1ResGmOffset = info.pGmOffset;
                    if (constInfo.attenMaskTensorFlag) {
                        info.attenMaskGmOffset = static_cast<uint64_t>(bIdx) * constInfo.attenMaskBatchStride + s2Tile;
                    }

                    if (procIdx >= 2U) {
                        // 当前 pOut slot 在 tile-2 的 AccO 中用过，等其释放后再由 Fixpipe 直写。
                        WaitFlag<HardEvent::V_FIX>(pp ? ARCH31_EVENT_ID_MM1FREE_P1 : ARCH31_EVENT_ID_MM1FREE_P0);
                    }
                    cubeService.ComputeMm1HpCoarse(info, pp, true, !firstTile, false, 0U, true,
                                                   vecService.POutTensor(info));
                    SetFlag<HardEvent::FIX_V>(pp ? ARCH31_EVENT_ID_MM1READY_P1 : ARCH31_EVENT_ID_MM1READY_P0);
                    if (s2Tile + N_BASE < S2) {
                        RunInfoArch31 nextK = info;
                        uint32_t nS2 = s2Tile + N_BASE;
                        nextK.kGmOffset = (static_cast<uint64_t>(bIdx * KvH + kvHeadIdx) * S2 + nS2) * D;
                        nextK.nDeal = Min(N_BASE, S2 - nS2);
                        cubeService.LoadKToL1(nextK, pp ^ 1U);
                    }
                    WaitFlag<HardEvent::FIX_V>(pp ? ARCH31_EVENT_ID_MM1READY_P1 : ARCH31_EVENT_ID_MM1READY_P0);
                    vecService.ComputeVec1OnlineSoftmax(info);
                    if (this->hasTensorMask_ && s2Tile + N_BASE < S2) {
                        RunInfoArch31 nm = info;
                        nm.s2Tile = s2Tile + N_BASE;
                        nm.nDeal = Min(N_BASE, S2 - nm.s2Tile);
                        nm.maskSlot = pp ^ 1U;
                        nm.attenMaskGmOffset = info.attenMaskGmOffset + N_BASE;
                        vecService.CopyAttenMaskGmToUb(nm);
                    }
                    SetFlag<HardEvent::V_MTE3>(ARCH31_EVENT_ID_P);
                    WaitFlag<HardEvent::V_MTE3>(ARCH31_EVENT_ID_P);
                    WaitFlag<HardEvent::MTE1_MTE3>(pp ? ARCH31_EVENT_ID_PL1FREE_P1 : ARCH31_EVENT_ID_PL1FREE_P0);
                    vecService.CopyPUbToL1Nd2Nz(info, cubeService.GetPL1Tensor(pp));
                    SetFlag<HardEvent::MTE3_MTE1>(ARCH31_EVENT_ID_PL1RDY);
                    WaitFlag<HardEvent::MTE3_MTE1>(ARCH31_EVENT_ID_PL1RDY);
                    const bool vPre = !firstTileV;
                    cubeService.ComputeMm2OnchipHpCoarse(info, pp, vPre, vPre, true, vecService.POutTensor(info));
                    SetFlag<HardEvent::MTE1_MTE3>(pp ? ARCH31_EVENT_ID_PL1FREE_P1 : ARCH31_EVENT_ID_PL1FREE_P0);
                    if (s2Tile + N_BASE < S2) {
                        RunInfoArch31 nextV = info;
                        uint32_t nS2 = s2Tile + N_BASE;
                        nextV.vGmOffset = (static_cast<uint64_t>(bIdx * KvH + kvHeadIdx) * S2 + nS2) * D;
                        nextV.nDeal = Min(N_BASE, S2 - nS2);
                        cubeService.PrefetchVToL1(nextV, 2U + (pp ^ 1U));
                    }
                    firstTileV = false;
                    SetFlag<HardEvent::FIX_V>(pp ? ARCH31_EVENT_ID_MM2READY_P1 : ARCH31_EVENT_ID_MM2READY_P0);
                    WaitFlag<HardEvent::FIX_V>(pp ? ARCH31_EVENT_ID_MM2READY_P1 : ARCH31_EVENT_ID_MM2READY_P0);

                    vecService.AccumulateO(info);
                    // PV 已由 AccO 消费完，释放当前 pOut slot 供后续 Mm1 直写。
                    SetFlag<HardEvent::V_FIX>(pp ? ARCH31_EVENT_ID_MM1FREE_P1 : ARCH31_EVENT_ID_MM1FREE_P0);
                    procIdx++;
                    firstTile = false;
                }

                RunInfoArch31 info;
                info.bIdx = bIdx;
                info.hIdx = h0;
                info.kvHeadIdx = kvHeadIdx;
                info.s1Tile = 0;
                info.mDeal = gPack;
                info.dInner = dInner;
                info.s2Stride = (S2 + 15U) & ~15U;
                info.outGmOffset = (static_cast<uint64_t>(bIdx) * H + h0) * S1_HP * D;
                vecService.FinalizeAndCopyOut(info);
                SetFlag<HardEvent::V_MTE3>(ARCH31_EVENT_ID_OUT);
                WaitFlag<HardEvent::V_MTE3>(ARCH31_EVENT_ID_OUT);
                vecService.CopyOutFp16UbToGm(info);
                SetFlag<HardEvent::MTE3_MTE2>(ARCH31_EVENT_ID_MTE3_DRAIN);
                WaitFlag<HardEvent::MTE3_MTE2>(ARCH31_EVENT_ID_MTE3_DRAIN);
                SetFlag<HardEvent::MTE3_MTE1>(ARCH31_EVENT_ID_MTE3_DRAIN);
            }
        }

        // pOut slot 释放事件：每 tile 在 AccO 后 Set 一次，统一在此 drain 最后两拍。
        if (procIdx >= 1U) {
            WaitFlag<HardEvent::V_FIX>(ARCH31_EVENT_ID_MM1FREE_P0);
        }
        if (procIdx >= 2U) {
            WaitFlag<HardEvent::V_FIX>(ARCH31_EVENT_ID_MM1FREE_P1);
        }
        WaitFlag<HardEvent::MTE1_MTE3>(ARCH31_EVENT_ID_PL1FREE_P0);
        WaitFlag<HardEvent::MTE1_MTE3>(ARCH31_EVENT_ID_PL1FREE_P1);
        if (this->hasTensorMask_) {
            WaitFlag<HardEvent::V_MTE2>(ARCH31_EVENT_ID_MASK);
            WaitFlag<HardEvent::V_MTE2>(ARCH31_EVENT_ID_MASK1);
        }
        WaitFlag<HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_QP);
        WaitFlag<HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_Q0);
        WaitFlag<HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_K);
        WaitFlag<HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_K1);
        WaitFlag<HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_V);
        WaitFlag<HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_V1);
        WaitFlag<HardEvent::M_MTE1>(ARCH31_EVENT_ID_L0AB_MM1);
        WaitFlag<HardEvent::M_MTE1>(ARCH31_EVENT_ID_L0AB);
        WaitFlag<HardEvent::FIX_M>(ARCH31_EVENT_ID_L0C);
        WaitFlag<HardEvent::FIX_M>(ARCH31_EVENT_ID_L0C_M2);
        WaitFlag<HardEvent::MTE3_MTE1>(ARCH31_EVENT_ID_MTE3_DRAIN);
    }

    CubeBlockType cubeService;
    VecBlockType vecService;
};

} // namespace AttentionCommonArch31

#endif // FIA_KERNEL_HP_DECODE_ARCH31_H
