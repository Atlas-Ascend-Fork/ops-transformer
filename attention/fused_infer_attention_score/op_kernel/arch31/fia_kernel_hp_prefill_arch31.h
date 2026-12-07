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
 * \file fia_kernel_hp_prefill_arch31.h
 * \brief arch31 高性能 prefill kernel（on-chip ping-pong，HeadDim 编译期固定）
 */
#ifndef FIA_KERNEL_HP_PREFILL_ARCH31_H
#define FIA_KERNEL_HP_PREFILL_ARCH31_H

#include "fia_kernel_base_arch31.h"
#include "fia_block_cube_nonquant_arch31.h"
#include "fia_block_vec_nonquant_arch31.h"

namespace AttentionCommonArch31 {

template <typename FIAT, typename CubeBlockType = FiaBlockCubeNonQuantArch31<FIAT>,
          typename VecBlockType = FiaBlockVecNonQuantArch31<FIAT>>
class FiaKernelHpPrefillArch31 : public FiaKernelBaseArch31<FIAT> {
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

    __aicore__ inline FiaKernelHpPrefillArch31() {}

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
        ProcessHpOnchip();
    }

private:
    __aicore__ inline void ProcessHpOnchip()
    {
        uint32_t B = static_cast<uint32_t>(constInfo.batchSize);
        uint32_t H = static_cast<uint32_t>(constInfo.qHeadNum);
        uint32_t KvH = static_cast<uint32_t>(constInfo.kvHeadNum);
        uint32_t group = H / KvH;
        uint32_t S1 = static_cast<uint32_t>(constInfo.qSeqSize);
        uint32_t S2 = static_cast<uint32_t>(constInfo.kvSeqSize);
        uint32_t D = HeadDim();
        uint32_t M_BASE = constInfo.mBaseSize;
        uint32_t N_BASE = constInfo.nBaseSize;
        uint32_t dInner = constInfo.dInner;

        if (this->hasTensorMask_) {
            SetFlag<HardEvent::V_MTE2>(ARCH31_EVENT_ID_MASK);
            SetFlag<HardEvent::V_MTE2>(ARCH31_EVENT_ID_MASK1);
        }
        SetFlag<HardEvent::M_MTE1>(ARCH31_EVENT_ID_L0AB);
        SetFlag<HardEvent::M_MTE1>(ARCH31_EVENT_ID_L0AB_MM1);
        SetFlag<HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_QP);
        SetFlag<HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_Q0);
        SetFlag<HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_Q1);
        SetFlag<HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_K);
        SetFlag<HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_K1);
        SetFlag<HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_V);
        SetFlag<HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_V1);
        SetFlag<HardEvent::FIX_M>(ARCH31_EVENT_ID_L0C);
        SetFlag<HardEvent::FIX_M>(ARCH31_EVENT_ID_L0C_M2);
        SetFlag<HardEvent::MTE3_MTE1>(ARCH31_EVENT_ID_MTE3_DRAIN);

        const uint32_t s2Tiles = (S2 + N_BASE - 1U) / N_BASE;
        // 跨 s1Tile 的 slot 释放用“首个 s1Tile 免等 + 之后每拍前两块 force 等”的方式，避免边界集中 drain。
        bool firstS1 = true;

        for (uint32_t bIdx = 0; bIdx < B; bIdx++) {
            for (uint32_t hIdx = 0; hIdx < H; hIdx++) {
                uint32_t kvHeadIdx = hIdx / group;
                RunInfoArch31 q0;
                q0.mDeal = Min(M_BASE, S1);
                q0.qGmOffset = (static_cast<uint64_t>(bIdx) * H + hIdx) * S1 * D;
                cubeService.LoadQToL1(q0, 0U, false);
                for (uint32_t s1Tile = 0; s1Tile < S1; s1Tile += M_BASE) {
                    uint32_t mDeal = Min(M_BASE, S1 - s1Tile);
                    vecService.InitAccumulators(mDeal, dInner);

                    RunInfoArch31 info;
                    info.bIdx = bIdx;
                    info.hIdx = hIdx;
                    info.kvHeadIdx = kvHeadIdx;
                    info.s1Tile = s1Tile;
                    info.mDeal = mDeal;
                    info.dInner = dInner;
                    info.s2Stride = (S2 + 15U) & ~15U;
                    info.qGmOffset = (static_cast<uint64_t>(bIdx) * H + hIdx) * S1 * D + s1Tile * D;
                    info.mm2ResGmOffset = (static_cast<uint64_t>(bIdx) * H + hIdx) * S1 * D + s1Tile * D;
                    info.outGmOffset = (static_cast<uint64_t>(bIdx) * H + hIdx) * S1 * D + s1Tile * D;

                    // Q 块在整个 S2 循环内不变；双 slot，取当前 slot 下沉 L0A，并预取下一 s1Tile 的 Q。
                    const uint32_t qSlot = (s1Tile / M_BASE) & 1U;
                    WaitFlag<HardEvent::MTE2_MTE1>(qSlot == 0U ? ARCH31_EVENT_ID_L1_Q0 : ARCH31_EVENT_ID_L1_Q1);
                    cubeService.LoadQToL0(info, qSlot);
                    const uint32_t nextS1 = s1Tile + M_BASE;
                    if (nextS1 < S1) {
                        RunInfoArch31 qn;
                        qn.mDeal = Min(M_BASE, S1 - nextS1);
                        qn.qGmOffset =
                            (static_cast<uint64_t>(bIdx) * H + hIdx) * S1 * D + static_cast<uint64_t>(nextS1) * D;
                        cubeService.LoadQToL1(qn, qSlot ^ 1U, false);
                    }
                    // 上一 s1Tile 的 output/AccO 不在边界集中等待：output 由 Consume(tile0) 的 forceOutDrain 等，
                    // pvUb/PL1 的释放由下一 s1Tile 前两拍的 force 等待消费。
                    if (this->hasTensorMask_) {
                        RunInfoArch31 m0 = info;
                        m0.s2Tile = 0;
                        m0.nDeal = Min(N_BASE, S2);
                        m0.maskSlot = 0;
                        m0.attenMaskGmOffset = static_cast<uint64_t>(bIdx) * constInfo.attenMaskBatchStride +
                                               static_cast<uint64_t>(s1Tile) * S2;
                        vecService.CopyAttenMaskGmToUb(m0);
                    }

                    // prologue：tile0 的 MM1 + Softmax + P0，建立一拍流水；循环内做 tile i+1 生产 + tile i 消费。
                    RunInfoArch31 cv0 = info;
                    cv0.s2Tile = 0;
                    cv0.nDeal = Min(N_BASE, S2);
                    cv0.pOutSlot = 0;
                    cv0.mSlot = 0;
                    cv0.maskSlot = 0;
                    cv0.isFirstS2Loop = true;
                    cv0.isLastS2Loop = (s2Tiles == 1U);
                    cv0.isGlobalLastTile =
                        (bIdx + 1 == B) && (hIdx + 1 == H) && (s1Tile + M_BASE >= S1) && cv0.isLastS2Loop;
                    cv0.kGmOffset = static_cast<uint64_t>(bIdx * KvH + kvHeadIdx) * S2 * D;
                    cv0.vGmOffset = cv0.kGmOffset;
                    if (constInfo.attenMaskTensorFlag) {
                        cv0.attenMaskGmOffset = static_cast<uint64_t>(bIdx) * constInfo.attenMaskBatchStride +
                                                static_cast<uint64_t>(s1Tile) * S2;
                    }
                    ProduceTile(cv0, 0U, 0U, qSlot, s2Tiles, !firstS1, s1Tile > 0U);

                    for (uint32_t tile = 0; tile < s2Tiles; tile++) {
                        const uint32_t pp = tile & 1U;

                        if (tile + 1U < s2Tiles) {
                            const uint32_t pong = pp ^ 1U;
                            const uint32_t nextS2Tile = (tile + 1U) * N_BASE;
                            RunInfoArch31 cvNext = info;
                            cvNext.s2Tile = nextS2Tile;
                            cvNext.nDeal = Min(N_BASE, S2 - nextS2Tile);
                            cvNext.pOutSlot = pong;
                            cvNext.mSlot = pong;
                            cvNext.maskSlot = pong;
                            cvNext.isFirstS2Loop = false;
                            cvNext.isLastS2Loop = (tile + 2U == s2Tiles);
                            cvNext.isGlobalLastTile =
                                (bIdx + 1 == B) && (hIdx + 1 == H) && (s1Tile + M_BASE >= S1) && cvNext.isLastS2Loop;
                            cvNext.kGmOffset = (static_cast<uint64_t>(bIdx * KvH + kvHeadIdx) * S2 + nextS2Tile) * D;
                            cvNext.vGmOffset = cvNext.kGmOffset;
                            if (constInfo.attenMaskTensorFlag) {
                                cvNext.attenMaskGmOffset =
                                    static_cast<uint64_t>(bIdx) * constInfo.attenMaskBatchStride +
                                    static_cast<uint64_t>(s1Tile) * S2 + nextS2Tile;
                            }
                            ProduceTile(cvNext, pong, tile + 1U, qSlot, s2Tiles, !firstS1 && (tile + 1U) <= 1U, false);
                        }

                        const uint32_t s2Tile = tile * N_BASE;
                        RunInfoArch31 cv = info;
                        cv.s2Tile = s2Tile;
                        cv.nDeal = Min(N_BASE, S2 - s2Tile);
                        cv.pOutSlot = pp;
                        cv.mSlot = pp;
                        cv.maskSlot = pp;
                        cv.isFirstS2Loop = (tile == 0U);
                        cv.isLastS2Loop = (tile + 1U == s2Tiles);
                        cv.isGlobalLastTile =
                            (bIdx + 1 == B) && (hIdx + 1 == H) && (s1Tile + M_BASE >= S1) && cv.isLastS2Loop;
                        cv.kGmOffset = (static_cast<uint64_t>(bIdx * KvH + kvHeadIdx) * S2 + s2Tile) * D;
                        cv.vGmOffset = cv.kGmOffset;
                        if (constInfo.attenMaskTensorFlag) {
                            cv.attenMaskGmOffset = static_cast<uint64_t>(bIdx) * constInfo.attenMaskBatchStride +
                                                   static_cast<uint64_t>(s1Tile) * S2 + s2Tile;
                        }
                        ConsumeTile(cv, pp, tile, s2Tiles, !firstS1 && tile <= 1U, tile == 0U);
                    }

                    // 跨 s1Tile 预取下一块 s1Tile 的 tile0 K，供下一 prologue Mm1(tile0) 免同步载入。
                    if (nextS1 < S1) {
                        RunInfoArch31 nk = info;
                        nk.s1Tile = nextS1;
                        nk.mDeal = Min(M_BASE, S1 - nextS1);
                        nk.nDeal = Min(N_BASE, S2);
                        nk.kGmOffset = static_cast<uint64_t>(bIdx * KvH + kvHeadIdx) * S2 * D;
                        cubeService.LoadKToL1(nk, 0U, false);
                    }
                    RunInfoArch31 fin = info;
                    fin.mSlot = (s2Tiles - 1U) & 1U;
                    fin.pOutSlot = fin.mSlot;
                    vecService.FinalizeAndCopyOut(fin);
                    SetFlag<HardEvent::V_MTE3>(ARCH31_EVENT_ID_OUT);
                    WaitFlag<HardEvent::V_MTE3>(ARCH31_EVENT_ID_OUT);
                    vecService.CopyOutFp16UbToGm(fin);
                    // output 完成用 MTE3_MTE1 token 推迟到下一 s1Tile 的首个 Mm2 前等待。
                    SetFlag<HardEvent::MTE3_MTE1>(ARCH31_EVENT_ID_MTE3_DRAIN);
                    firstS1 = false;
                }
            }
        }
        // 最后一个 s1Tile 的 pvUb/PL1 slot 释放事件统一 drain。
        if (!firstS1) {
            if (s2Tiles > 0U) {
                WaitFlag<HardEvent::V_FIX>(ARCH31_EVENT_ID_MM1FREE_P0);
                WaitFlag<HardEvent::MTE1_MTE3>(ARCH31_EVENT_ID_PL1FREE_P0);
            }
            if (s2Tiles > 1U) {
                WaitFlag<HardEvent::V_FIX>(ARCH31_EVENT_ID_MM1FREE_P1);
                WaitFlag<HardEvent::MTE1_MTE3>(ARCH31_EVENT_ID_PL1FREE_P1);
            }
        }
        if (this->hasTensorMask_) {
            WaitFlag<HardEvent::V_MTE2>(ARCH31_EVENT_ID_MASK);
            WaitFlag<HardEvent::V_MTE2>(ARCH31_EVENT_ID_MASK1);
        }
        WaitFlag<HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_QP);
        WaitFlag<HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_Q0);
        WaitFlag<HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_Q1);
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

    __aicore__ inline void ProduceTile(const RunInfoArch31& cv, uint32_t pp, uint32_t tile, uint32_t qSlot,
                                       uint32_t s2Tiles, bool forcePl1Free = false, bool forceKPreloaded = false)
    {
        const uint32_t S2 = static_cast<uint32_t>(constInfo.kvSeqSize);
        const uint32_t N_BASE = constInfo.nBaseSize;
        const uint32_t D = HeadDim();
        const uint8_t mm1ReadyId = pp ? ARCH31_EVENT_ID_MM1READY_P1 : ARCH31_EVENT_ID_MM1READY_P0;
        const uint8_t pl1FreeId = pp ? ARCH31_EVENT_ID_PL1FREE_P1 : ARCH31_EVENT_ID_PL1FREE_P0;

        // S/P 独立 UB：S 写 spUb(pp) 只依赖 P(t-2) 已完成 UB->L1（PL1RDY 在 Consume(t-2) 已等过），
        // 不再像共享 pOut 时那样等 AccO(t-2)，因此 Mm1 不再被 PV/AccO 拖住。
        cubeService.ComputeMm1HpCoarse(cv, pp, true, (tile != 0U) || forceKPreloaded, false, qSlot, true,
                                       vecService.SpTensor(cv));
        SetFlag<HardEvent::FIX_V>(mm1ReadyId);
        if (tile + 1U < s2Tiles) {
            RunInfoArch31 nextK = cv;
            nextK.s2Tile = cv.s2Tile + N_BASE;
            nextK.nDeal = Min(N_BASE, S2 - nextK.s2Tile);
            nextK.kGmOffset = (static_cast<uint64_t>(cv.bIdx) * constInfo.kvHeadNum + cv.kvHeadIdx) * S2 * D +
                              static_cast<uint64_t>(nextK.s2Tile) * D;
            cubeService.LoadKToL1(nextK, pp ^ 1U);
        }
        WaitFlag<HardEvent::FIX_V>(mm1ReadyId);
        vecService.ComputeVec1OnlineSoftmax(cv);
        if (this->hasTensorMask_ && tile + 1U < s2Tiles) {
            RunInfoArch31 nm = cv;
            nm.s2Tile = cv.s2Tile + N_BASE;
            nm.nDeal = Min(N_BASE, S2 - nm.s2Tile);
            nm.maskSlot = pp ^ 1U;
            nm.attenMaskGmOffset += N_BASE;
            vecService.CopyAttenMaskGmToUb(nm);
        }
        SetFlag<HardEvent::V_MTE3>(ARCH31_EVENT_ID_P);
        WaitFlag<HardEvent::V_MTE3>(ARCH31_EVENT_ID_P);
        if (tile >= 2U || forcePl1Free) {
            WaitFlag<HardEvent::MTE1_MTE3>(pl1FreeId);
        }
        vecService.CopyPUbToL1Nd2Nz(cv, cubeService.GetPL1Tensor(pp));
        SetFlag<HardEvent::MTE3_MTE1>(pp ? ARCH31_EVENT_ID_PL1RDY_P1 : ARCH31_EVENT_ID_PL1RDY_P0);
    }

    __aicore__ inline void ConsumeTile(const RunInfoArch31& cv, uint32_t pp, uint32_t tile, uint32_t s2Tiles,
                                       bool forcePvFree = false, bool forceOutDrain = false)
    {
        const uint32_t S2 = static_cast<uint32_t>(constInfo.kvSeqSize);
        const uint32_t N_BASE = constInfo.nBaseSize;
        const uint32_t D = HeadDim();
        const uint8_t mm2ReadyId = pp ? ARCH31_EVENT_ID_MM2READY_P1 : ARCH31_EVENT_ID_MM2READY_P0;
        const uint8_t mm1FreeId = pp ? ARCH31_EVENT_ID_MM1FREE_P1 : ARCH31_EVENT_ID_MM1FREE_P0;
        const uint8_t pl1FreeId = pp ? ARCH31_EVENT_ID_PL1FREE_P1 : ARCH31_EVENT_ID_PL1FREE_P0;

        if (forceOutDrain) {
            // 上一 s1Tile 的 output MTE3 完成（O 在 pvUb，首个 Mm2 复用前必须等它）。
            WaitFlag<HardEvent::MTE3_MTE1>(ARCH31_EVENT_ID_MTE3_DRAIN);
        }
        WaitFlag<HardEvent::MTE3_MTE1>(pp ? ARCH31_EVENT_ID_PL1RDY_P1 : ARCH31_EVENT_ID_PL1RDY_P0);
        if (tile >= 2U || forcePvFree) {
            // pvUb slot 在 tile-2（或上一 s1Tile 末拍）的 AccO 中用过，等其释放后再由 PV Fixpipe 直写。
            WaitFlag<HardEvent::V_FIX>(mm1FreeId);
        }
        const bool vPre = (tile != 0U);
        cubeService.ComputeMm2OnchipHpCoarse(cv, pp, vPre, vPre, true, vecService.PvTensor(cv));
        SetFlag<HardEvent::MTE1_MTE3>(pl1FreeId);
        if (tile + 1U < s2Tiles) {
            RunInfoArch31 nextV = cv;
            nextV.s2Tile = cv.s2Tile + N_BASE;
            nextV.nDeal = Min(N_BASE, S2 - nextV.s2Tile);
            nextV.vGmOffset = (static_cast<uint64_t>(cv.bIdx) * constInfo.kvHeadNum + cv.kvHeadIdx) * S2 * D +
                              static_cast<uint64_t>(nextV.s2Tile) * D;
            cubeService.PrefetchVToL1(nextV, 2U + (pp ^ 1U));
        }
        SetFlag<HardEvent::FIX_V>(mm2ReadyId);
        WaitFlag<HardEvent::FIX_V>(mm2ReadyId);
        vecService.AccumulateO(cv);
        // PV 已由 AccO 消费完，释放当前 pvUb slot 供 tile+2 的 PV Fixpipe 直写。
        SetFlag<HardEvent::V_FIX>(mm1FreeId);
    }

    CubeBlockType cubeService;
    VecBlockType vecService;
};

} // namespace AttentionCommonArch31

#endif // FIA_KERNEL_HP_PREFILL_ARCH31_H
