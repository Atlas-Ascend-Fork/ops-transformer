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
 * \file fia_block_cube_nonquant_arch31.h
 * \brief arch31 (KirinX90 / Kirin9030) Cube Stage1/2 实现：Mmad + FixPipe + L1/L0 ping-pong（单核精简版）
 */
#ifndef FIA_BLOCK_CUBE_NONQUANT_ARCH31_H
#define FIA_BLOCK_CUBE_NONQUANT_ARCH31_H

#include "fia_public_define_arch31.h"

using namespace AttentionCommonArch31;
using AttentionCommon::Min;
using AttentionCommon::Max;
using AttentionCommon::CeilDiv;

namespace AttentionCommonArch31 {

template <typename FIAT>
class FiaBlockCubeNonQuantArch31 {
public:
    using T = half;
    using Q_T = typename FIAT::queryType;
    using KV_T = typename FIAT::kvType;
    using OUT_T = typename FIAT::outputType;
    using MM_OUT_T = half;

    __aicore__ inline FiaBlockCubeNonQuantArch31() {}

    __aicore__ inline uint32_t HeadDim() const
    {
        return FIAT::headDim != 0U ? FIAT::headDim : static_cast<uint32_t>(constInfo.headDim);
    }

    __aicore__ inline void Init(GlobalTensor<Q_T> queryGmIn, GlobalTensor<KV_T> keyGmIn, GlobalTensor<KV_T> valueGmIn,
                                GlobalTensor<MM_OUT_T> mm1ResGmIn, GlobalTensor<half> softmaxPFp16GmIn,
                                GlobalTensor<MM_OUT_T> mm2ResGmIn, ConstInfoArch31 constInfoIn, TPipe* pipe)
    {
        queryGm = queryGmIn;
        keyGm = keyGmIn;
        valueGm = valueGmIn;
        mm1ResGm = mm1ResGmIn;
        softmaxPFp16Gm = softmaxPFp16GmIn;
        mm2ResGm = mm2ResGmIn;
        constInfo = constInfoIn;
        InitBuffers(pipe);
    }

    __aicore__ inline void InitBuffers(TPipe* pipe)
    {
        uint32_t mBaseDeal = constInfo.mBaseDeal;
        uint32_t kTileQK = constInfo.kTileQK;
        uint32_t nTileV = constInfo.nTileV;
        uint32_t nDealMax = constInfo.nDealMax;
        uint32_t kTileV = constInfo.kTileV;
        uint32_t D = HeadDim();
        if (mBaseDeal == 0) {
            mBaseDeal = constInfo.mBaseSize;
        }
        if (kTileQK == 0) {
            kTileQK = Max(D / 2, ARCH31_CUBE_K);
        }
        if (nTileV == 0) {
            nTileV = D;
        }
        if (nDealMax == 0) {
            nDealMax = constInfo.nBaseSize;
        }
        if (kTileV == 0) {
            kTileV = nDealMax;
        }

        uint64_t mFragRows = static_cast<uint64_t>(CeilDiv(mBaseDeal, 16U)) * 16U;
        uint64_t dFragCols = static_cast<uint64_t>(CeilDiv(D, 16U)) * 16U;
        uint64_t pFragCols = static_cast<uint64_t>(CeilDiv(nDealMax, 16U)) * 16U;
        uint64_t qpFragCols = Max(dFragCols, pFragCols);
        constexpr bool isHp = FIAT::isHp;
        // Q 双 slot：HP prefill 在 s1Tile 间异步预取下一 Q 块（decode 只用 slot0）
        const uint32_t qpSlots = 2U;
        pipe->InitBuffer(qpBufL1, qpSlots * mFragRows * qpFragCols * sizeof(Q_T));
        uint64_t nFragRows = static_cast<uint64_t>(CeilDiv(nDealMax, 16U)) * 16U;
        const uint32_t kvSlots = isHp ? 4U : 2U;
        pipe->InitBuffer(kvBufL1, kvSlots * nFragRows * dFragCols * sizeof(KV_T));

        if (isHp) {
            // L0A/L0B 按 Br/Bc 粒度双 slot（不拆 D）：L0A[0]=Q、L0A[1]=P；L0B[0]=K、L0B[1]=V
            uint64_t l0aHp = 2ULL * static_cast<uint64_t>(mBaseDeal) * Max(D, nDealMax) * sizeof(Q_T);
            uint64_t l0bHp = 2ULL * static_cast<uint64_t>(Max(nDealMax * D, nDealMax * nTileV)) * sizeof(KV_T);
            // Mm1(S) 与 Mm2(O_tile) 各用一份 L0C，允许下一次 Mmad 与上一次 Fixpipe 重叠。
            uint64_t l0cHpS = static_cast<uint64_t>(mBaseDeal) * Max(nDealMax, ARCH31_CUBE_M) * sizeof(half);
            uint64_t l0cHpO = static_cast<uint64_t>(mBaseDeal) * Max(nTileV, ARCH31_CUBE_M) * sizeof(half);
            pipe->InitBuffer(tmpBufL0A, l0aHp);
            pipe->InitBuffer(tmpBufL0B, l0bHp);
            pipe->InitBuffer(tmpBufL0C, l0cHpS + l0cHpO);
        } else {
            uint64_t l0aSingle = static_cast<uint64_t>(ARCH31_CUBE_M) * Max(kTileQK, kTileV) * sizeof(Q_T);
            uint64_t l0bSingle = static_cast<uint64_t>(Max(nDealMax * kTileQK, kTileV * nTileV)) * sizeof(KV_T);
            uint64_t l0cSingle = static_cast<uint64_t>(ARCH31_CUBE_M) * Max(nDealMax, nTileV) * sizeof(half);
            pipe->InitBuffer(tmpBufL0A, 2 * l0aSingle);
            pipe->InitBuffer(tmpBufL0B, 2 * l0bSingle);
            pipe->InitBuffer(tmpBufL0C, l0cSingle);
        }
        if constexpr (!FIAT::isHp) {
            // HP 路径 nDeal 恒为 16 对齐，无尾块补齐需求。
            pipe->InitBuffer(kvTailPadUb, 16U * dFragCols * sizeof(KV_T));
        }
        uint64_t pFrag1M = CeilDiv(mBaseDeal, 16U);
        uint64_t pFrag1N = CeilDiv(nDealMax, 16U);
        pipe->InitBuffer(pOnchipBufL1, 2 * pFrag1M * pFrag1N * ARCH31_FRAC_HALF_ELEMS * sizeof(half));
    }

    __aicore__ inline LocalTensor<Q_T> GetL0AHpTensor(uint32_t slot)
    {
        uint32_t D = HeadDim();
        uint32_t nDealMax = constInfo.nDealMax != 0 ? constInfo.nDealMax : constInfo.nBaseSize;
        uint32_t mBase = constInfo.mBaseDeal != 0 ? constInfo.mBaseDeal : constInfo.mBaseSize;
        uint64_t slotElems = static_cast<uint64_t>(mBase) * Max(D, nDealMax);
        return tmpBufL0A.Get<Q_T>()[static_cast<uint64_t>(slot) * slotElems];
    }

    __aicore__ inline LocalTensor<KV_T> GetL0BHpTensor(uint32_t slot)
    {
        uint32_t D = HeadDim();
        uint32_t nDealMax = constInfo.nDealMax != 0 ? constInfo.nDealMax : constInfo.nBaseSize;
        uint32_t nTileV = constInfo.nTileV != 0 ? constInfo.nTileV : D;
        uint64_t slotElems = static_cast<uint64_t>(Max(nDealMax * D, nDealMax * nTileV));
        return tmpBufL0B.Get<KV_T>()[static_cast<uint64_t>(slot) * slotElems];
    }

    __aicore__ inline LocalTensor<half> GetL0CHpTensor(uint32_t slot)
    {
        uint32_t mBase = constInfo.mBaseDeal != 0 ? constInfo.mBaseDeal : constInfo.mBaseSize;
        uint32_t nDealMax = constInfo.nDealMax != 0 ? constInfo.nDealMax : constInfo.nBaseSize;
        uint64_t sHalfElems = static_cast<uint64_t>(mBase) * Max(nDealMax, ARCH31_CUBE_M);
        return tmpBufL0C.Get<half>()[static_cast<uint64_t>(slot) * sHalfElems];
    }

    // Cube Stage 1: QK^T
    __aicore__ inline void ComputeMm1(const RunInfoArch31& info, bool writeToUb = false,
                                      LocalTensor<half> dstUb = LocalTensor<half>())
    {
        uint64_t qGmOffset = info.qGmOffset;
        uint64_t kGmOffset = info.kGmOffset;
        uint32_t mDeal = info.mDeal;
        uint32_t nDeal = info.nDeal;
        uint32_t D = static_cast<uint32_t>(constInfo.headDim);
        uint32_t kTileQK = constInfo.kTileQK;
        if (kTileQK == 0) {
            kTileQK = Max(D / 2, ARCH31_CUBE_K);
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_QP);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_K);
        CopyQGmToL1(qGmOffset, mDeal, D);
        CopyKeyToL1(kGmOffset, nDeal, D);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(ARCH31_EVENT_ID_L1_QP);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(ARCH31_EVENT_ID_L1_K);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ARCH31_EVENT_ID_L1_QP);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ARCH31_EVENT_ID_L1_K);

        uint32_t qN1Total = CeilDiv(mDeal, 16U);
        uint32_t kN1Total = CeilDiv(nDeal, 16U);
        LocalTensor<half> cL0Tensor = tmpBufL0C.Get<half>();
        LocalTensor<Q_T> aL0Tensor = tmpBufL0A.Get<Q_T>();
        LocalTensor<KV_T> bL0Tensor = tmpBufL0B.Get<KV_T>();
        LocalTensor<Q_T> aL1Tensor = qpBufL1.Get<Q_T>();
        LocalTensor<KV_T> bL1Tensor = GetKvL1Tensor(0U);
        for (uint32_t mTile = 0; mTile < mDeal; mTile += ARCH31_CUBE_M) {
            uint32_t mActSize = Min(ARCH31_CUBE_M, mDeal - mTile);
            // MMAD 分形要求 m=16，补齐只作用于矩阵乘；Fixpipe的mSize必须用
            // 有效行数：若用于补齐，会把L0C尾部15行零按dstStride写出
            const uint32_t mFixRows = mActSize;
            if (mActSize < ARCH31_CUBE_M) {
                mActSize = ARCH31_CUBE_M;
            }

            uint32_t nDealEff = Arch31NDealPad(nDeal);
            for (uint32_t nTile = 0; nTile < nDealEff; nTile += ARCH31_CUBE_N) {
                uint32_t nActSize = Min(ARCH31_CUBE_N, nDealEff - nTile);
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(ARCH31_EVENT_ID_L0C);
                for (uint32_t kTile = 0; kTile < D; kTile += kTileQK) {
                    uint32_t kActSize = Min(kTileQK, D - kTile);
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ARCH31_EVENT_ID_L0AB);
                    LoadL1ToL0A(aL0Tensor, aL1Tensor, mTile, kTile, mActSize, kActSize, qN1Total);
                    LoadL1ToL0BK(bL0Tensor, bL1Tensor, nTile, kTile, nActSize, kActSize, kN1Total);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(ARCH31_EVENT_ID_L0AB);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(ARCH31_EVENT_ID_L0AB);

                    MmadParams mmadParams;
                    mmadParams.m = mActSize;
                    mmadParams.n = nActSize;
                    mmadParams.k = kActSize;
                    mmadParams.cmatrixSource = false;
                    mmadParams.cmatrixInitVal = (kTile == 0) ? 1 : 0;
                    Mmad(cL0Tensor, aL0Tensor, bL0Tensor, mmadParams);
                    // AscendC::PipeBarrier<PIPE_M>();  // TODO: 临时注掉，验证去掉后置 barrier
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ARCH31_EVENT_ID_L0AB);
                }
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(ARCH31_EVENT_ID_L0C);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(ARCH31_EVENT_ID_L0C);

                FixpipeParamsV220 fixParams;
                fixParams.mSize = mFixRows;
                fixParams.nSize = nActSize;
                fixParams.srcStride = CeilDiv(mActSize, ARCH31_CUBE_M) * ARCH31_CUBE_M;
                fixParams.ndNum = 1;
                if (writeToUb) {
                    // L0C->UB 直写：S 按 [mDeal][nDealEff] 行主序拼装。
                    fixParams.dstStride = static_cast<uint32_t>(nDealEff);
                    Fixpipe(dstUb[static_cast<uint64_t>(mTile) * nDealEff + nTile], cL0Tensor, fixParams);
                } else {
                    uint64_t s2Stride = static_cast<uint64_t>(info.s2Stride);
                    fixParams.dstStride = static_cast<uint32_t>(s2Stride);
                    uint64_t mm1ResGmOffset = info.mm1ResGmOffset + mTile * s2Stride + nTile;
                    Fixpipe(mm1ResGm[mm1ResGmOffset], cL0Tensor, fixParams);
                }
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(ARCH31_EVENT_ID_L0C);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_QP);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_K);
    }

    // Cube Stage 2： attn V
    __aicore__ inline void ComputeMm2(const RunInfoArch31& info, bool writeToUb = false,
                                      LocalTensor<half> dstUb = LocalTensor<half>())
    {
        uint64_t pGmOffset = info.pGmOffset;
        uint64_t vGmOffset = info.vGmOffset;
        uint32_t mDeal = info.mDeal;
        uint32_t nDeal = info.nDeal;
        uint32_t D = static_cast<uint32_t>(constInfo.headDim);
        uint32_t nTileV = constInfo.nTileV;
        uint32_t kTileV = constInfo.kTileV;
        if (nTileV == 0) {
            nTileV = D;
        }
        uint32_t nDealMax = constInfo.nDealMax;
        if (nDealMax == 0) {
            nDealMax = constInfo.nBaseSize;
        }
        if (kTileV == 0) {
            kTileV = nDealMax;
        }

        uint32_t nDealEff = Arch31NDealPad(nDeal);
        if (!writeToUb) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_QP);
            uint64_t pRowStride = static_cast<uint64_t>(info.s2Stride);
            CopyPGmToL1(pGmOffset, mDeal, nDealEff, pRowStride);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(ARCH31_EVENT_ID_L1_QP);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ARCH31_EVENT_ID_L1_QP);
        }

        uint32_t pN1Total = CeilDiv(mDeal, 16U);
        uint32_t vN1Total = CeilDiv(nDeal, 16U);
        LocalTensor<half> cL0Tensor = tmpBufL0C.Get<half>();
        LocalTensor<half> aL0Tensor = tmpBufL0A.Get<half>();
        LocalTensor<KV_T> bL0Tensor = tmpBufL0B.Get<KV_T>();
        // writeToUb 时 P 已由 Vector 通过 CopyPUbToL1Nd2Nz 写入 pOnchipBufL1[0]。
        LocalTensor<half> aL1Tensor = writeToUb ? GetPL1Tensor(0U) : GetQP1L1Tensor(1U);
        LocalTensor<KV_T> bL1Tensor = GetKvL1Tensor(1U);
        for (uint32_t nTileIdx = 0; nTileIdx < D; nTileIdx += nTileV) {
            uint32_t nAct = Min(nTileV, D - nTileIdx);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_V);
            CopyValueToL1(vGmOffset + nTileIdx, nDeal, nAct);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(ARCH31_EVENT_ID_L1_V);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ARCH31_EVENT_ID_L1_V);

            for (uint32_t mTile = 0; mTile < mDeal; mTile += ARCH31_CUBE_M) {
                uint32_t mActSize = Min(ARCH31_CUBE_M, mDeal - mTile);
                const uint32_t mFixRows = mActSize;
                if (mActSize < ARCH31_CUBE_M) {
                    mActSize = ARCH31_CUBE_M;
                }
                for (uint32_t nTile = 0; nTile < nAct; nTile += ARCH31_CUBE_N) {
                    uint32_t nActSize = Min(ARCH31_CUBE_N, nAct - nTile);
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(ARCH31_EVENT_ID_L0C);
                    for (uint32_t kTile = 0; kTile < nDealEff; kTile += kTileV) {
                        uint32_t kActSize = Min(kTileV, nDealEff - kTile);
                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ARCH31_EVENT_ID_L0AB);
                        LoadL1ToL0A(aL0Tensor, aL1Tensor, mTile, kTile, mActSize, kActSize, pN1Total);
                        LoadL1ToL0BV(bL0Tensor, bL1Tensor, kTile, nTile, kActSize, nActSize, vN1Total);
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(ARCH31_EVENT_ID_L0AB);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(ARCH31_EVENT_ID_L0AB);

                        MmadParams mmadParams;
                        mmadParams.m = mActSize;
                        mmadParams.n = nActSize;
                        mmadParams.k = kActSize;
                        mmadParams.cmatrixSource = false;
                        mmadParams.cmatrixInitVal = (kTile == 0) ? 1 : 0;
                        uint32_t bHalfOffset = (nTile % 16U) / 8U * (ARCH31_FRAC_HALF_ELEMS / 2U);
                        Mmad(cL0Tensor, aL0Tensor, bL0Tensor[bHalfOffset], mmadParams);
                        // AscendC::PipeBarrier<PIPE_M>();  // TODO: 临时注掉，验证去掉后置 barrier
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ARCH31_EVENT_ID_L0AB);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(ARCH31_EVENT_ID_L0C);
                    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(ARCH31_EVENT_ID_L0C);

                    FixpipeParamsV220 fixParams;
                    fixParams.mSize = mFixRows;
                    fixParams.nSize = nActSize;
                    fixParams.srcStride = CeilDiv(mActSize, ARCH31_CUBE_M) * ARCH31_CUBE_M;
                    fixParams.ndNum = 1;
                    fixParams.dstStride = D;
                    if (writeToUb) {
                        // L0C->UB 直写：PV 按 [mDeal][D] 行主序拼装。
                        Fixpipe(dstUb[static_cast<uint64_t>(mTile) * D + nTileIdx + nTile], cL0Tensor, fixParams);
                    } else {
                        uint64_t mm2ResGmOffset = info.mm2ResGmOffset + mTile * D + nTileIdx + nTile;
                        Fixpipe(mm2ResGm[mm2ResGmOffset], cL0Tensor, fixParams);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(ARCH31_EVENT_ID_L0C);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_V);
        }
        if (!writeToUb) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_QP);
        }
    }

    __aicore__ inline LocalTensor<half> GetPL1Tensor(uint32_t slot)
    {
        LocalTensor<half> ts = pOnchipBufL1.Get<half>();
        uint32_t mFrag1 = CeilDiv(constInfo.mBaseSize, 16U);
        uint32_t nFrag1 = CeilDiv(constInfo.nDealMax, 16U);
        return ts[slot * static_cast<uint64_t>(mFrag1) * nFrag1 * ARCH31_FRAC_HALF_ELEMS];
    }

    __aicore__ inline LocalTensor<Q_T> GetQP1QTensor(uint32_t slot)
    {
        LocalTensor<Q_T> ts = qpBufL1.Get<Q_T>();
        uint32_t nDealMax = constInfo.nDealMax != 0 ? constInfo.nDealMax : constInfo.nBaseSize;
        uint64_t mFragRows =
            static_cast<uint64_t>(CeilDiv(constInfo.mBaseDeal != 0 ? constInfo.mBaseDeal : constInfo.mBaseSize, 16U)) *
            16U;
        uint64_t pFragCols = static_cast<uint64_t>(CeilDiv(nDealMax, 16U)) * 16U;
        uint64_t dFragCols = static_cast<uint64_t>(CeilDiv(HeadDim(), 16U)) * 16U;
        uint64_t qpFragCols = Max(dFragCols, pFragCols);
        return ts[static_cast<uint64_t>(slot) * mFragRows * qpFragCols];
    }

    // kvBufL1 拆成两个 slot：K 用 slot 0，V 用 slot 1，避免 V 覆盖 K。
    __aicore__ inline LocalTensor<KV_T> GetKvL1Tensor(uint32_t slot)
    {
        LocalTensor<KV_T> ts = kvBufL1.Get<KV_T>();
        uint32_t nDealMax = constInfo.nDealMax != 0 ? constInfo.nDealMax : constInfo.nBaseSize;
        uint64_t nFragRows = static_cast<uint64_t>(CeilDiv(nDealMax, 16U)) * 16U;
        uint64_t dFragCols = static_cast<uint64_t>(CeilDiv(HeadDim(), 16U)) * 16U;
        return ts[static_cast<uint64_t>(slot) * nFragRows * dFragCols];
    }

    // qpBufL1 拆成两个 slot：slot0 常驻 Q，slot1 给 GM 版本的 P（decode/legacy）。
    __aicore__ inline LocalTensor<half> GetQP1L1Tensor(uint32_t slot)
    {
        LocalTensor<half> ts = qpBufL1.Get<half>();
        uint32_t nDealMax = constInfo.nDealMax != 0 ? constInfo.nDealMax : constInfo.nBaseSize;
        uint64_t mFragRows =
            static_cast<uint64_t>(CeilDiv(constInfo.mBaseDeal != 0 ? constInfo.mBaseDeal : constInfo.mBaseSize, 16U)) *
            16U;
        uint64_t pFragCols = static_cast<uint64_t>(CeilDiv(nDealMax, 16U)) * 16U;
        uint64_t dFragCols = static_cast<uint64_t>(CeilDiv(HeadDim(), 16U)) * 16U;
        uint64_t qpFragCols = Max(dFragCols, pFragCols);
        return ts[static_cast<uint64_t>(slot) * mFragRows * qpFragCols];
    }

    __aicore__ inline void LoadL1ToL0BKHpCoarse(LocalTensor<KV_T>& bL0, LocalTensor<KV_T>& bL1, uint32_t nTile,
                                                uint32_t kStart, uint32_t nActSize, uint32_t kActSize,
                                                uint32_t n1TotalSrc)
    {
        uint32_t nStep = CeilDiv(nActSize, 16U);
        uint32_t kStep = CeilDiv(kActSize, 16U);
        uint64_t srcFracBase = static_cast<uint64_t>(kStart / 16U) * n1TotalSrc + nTile / 16U;
#if (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003))
        for (uint32_t k1 = 0; k1 < kStep; ++k1) {
            LoadData2DParams loadData2DParams;
            loadData2DParams.startIndex = 0;
            loadData2DParams.repeatTimes = static_cast<uint8_t>(nStep);
            loadData2DParams.srcStride = 1;
            loadData2DParams.dstGap = 0;
            loadData2DParams.ifTranspose = false;
            uint64_t srcOff = static_cast<uint64_t>(kStart / 16U + k1) * n1TotalSrc + nTile / 16U;
            LoadData(bL0[k1 * nStep * ARCH31_FRAC_HALF_ELEMS], bL1[srcOff * ARCH31_FRAC_HALF_ELEMS], loadData2DParams);
        }
#elif (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3113))
        LoadData2DParamsV2 loadData2DParams;
        loadData2DParams.mStartPosition = 0;
        loadData2DParams.kStartPosition = 0;
        loadData2DParams.mStep = static_cast<uint16_t>(nStep);
        loadData2DParams.kStep = static_cast<uint16_t>(kStep);
        loadData2DParams.srcStride = static_cast<int32_t>(n1TotalSrc);
        loadData2DParams.dstStride = static_cast<uint16_t>(nStep);
        loadData2DParams.ifTranspose = false;
        LoadData(bL0, bL1[srcFracBase * ARCH31_FRAC_HALF_ELEMS], loadData2DParams);
#endif
    }

    __aicore__ inline void LoadL1ToL0BVHpCoarse(LocalTensor<KV_T>& bL0, LocalTensor<KV_T>& bL1, uint32_t kStart,
                                                uint32_t nTile, uint32_t kActSize, uint32_t nActSize,
                                                uint32_t n1TotalSrc)
    {
        uint32_t mStep = CeilDiv(kActSize, 16U);
        uint32_t nStep = CeilDiv(nActSize, 16U);
#if (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003))
        for (uint32_t n1 = 0; n1 < nStep; ++n1) {
            LoadData2dTransposeParams loadData2DParams;
            loadData2DParams.startIndex = 0;
            loadData2DParams.repeatTimes = static_cast<uint8_t>(mStep);
            loadData2DParams.srcStride = 1;
            loadData2DParams.dstGap = static_cast<uint16_t>(nStep - 1U);
            loadData2DParams.dstFracGap = 0;
            loadData2DParams.addrMode = 0;
            uint64_t srcOff = (static_cast<uint64_t>(nTile / 16U + n1) * n1TotalSrc) + (kStart / 16U);
            LoadDataWithTranspose(bL0[n1 * ARCH31_FRAC_HALF_ELEMS], bL1[srcOff * ARCH31_FRAC_HALF_ELEMS],
                                  loadData2DParams);
        }
#elif (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3113))
        LoadData2DParamsV2 loadData2DParams;
        loadData2DParams.mStartPosition = 0;
        loadData2DParams.kStartPosition = 0;
        loadData2DParams.mStep = static_cast<uint16_t>(mStep);
        loadData2DParams.kStep = static_cast<uint16_t>(nStep);
        loadData2DParams.srcStride = static_cast<int32_t>(n1TotalSrc);
        loadData2DParams.dstStride = static_cast<uint16_t>(nStep);
        loadData2DParams.ifTranspose = true;
        uint64_t srcFracBase = static_cast<uint64_t>(nTile / 16U) * n1TotalSrc + kStart / 16U;
        LoadData(bL0, bL1[srcFracBase * ARCH31_FRAC_HALF_ELEMS], loadData2DParams);
#else
        (void)bL0;
        (void)bL1;
        (void)kStart;
        (void)nTile;
        (void)kActSize;
        (void)nActSize;
        (void)n1TotalSrc;
#endif
    }

    // qResident=true 表示 Q 已由 LoadQToL1 常驻 L1（同一 Q 块内复用），本次只搬 K。
    // S 由 Fixpipe 直接写 UB（dstUb 指向 softmax 的 pOut slot），省去 L0C->L1->UB 往返。
    __aicore__ inline void ComputeMm1HpCoarse(const RunInfoArch31& info, uint32_t slot, bool qResident, bool kPreloaded,
                                              bool kResident = false, uint32_t qSlot = 0U, bool qInL0 = false,
                                              LocalTensor<half> dstUb = LocalTensor<half>())
    {
        uint64_t qGmOffset = info.qGmOffset;
        uint64_t kGmOffset = info.kGmOffset;
        uint32_t mDeal = info.mDeal;
        uint32_t nDeal = info.nDeal;
        uint32_t D = HeadDim();
        const uint8_t kId = (slot == 0U) ? ARCH31_EVENT_ID_L1_K : ARCH31_EVENT_ID_L1_K1;

        if (!qResident) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_QP);
        }
        if (!kResident && !kPreloaded) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(kId);
        }
        if (!qResident) {
            CopyQGmToL1(qGmOffset, mDeal, D);
        }
        if (!kResident && !kPreloaded) {
            CopyKeyToL1(kGmOffset, nDeal, D, slot);
        }
        if (!qResident) {
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(ARCH31_EVENT_ID_L1_QP);
        }
        if (!kResident && !kPreloaded) {
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(kId);
        }
        if (!qResident) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ARCH31_EVENT_ID_L1_QP);
        }
        if (!kResident) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(kId);
        }

        uint32_t qN1Total = CeilDiv(mDeal, 16U);
        uint32_t kN1Total = CeilDiv(nDeal, 16U);
        uint32_t nDealEff = Arch31NDealPad(nDeal);
        uint32_t mPad = Arch31NDealPad(mDeal);

        LocalTensor<half> cL0Tensor = GetL0CHpTensor(0U);
        LocalTensor<Q_T> aL0Tensor = GetL0AHpTensor(0U);
        LocalTensor<KV_T> bL0Tensor = GetL0BHpTensor(0U);
        LocalTensor<Q_T> aL1Tensor = GetQP1QTensor(qSlot);
        LocalTensor<KV_T> bL1Tensor = GetKvL1Tensor(slot);

        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(ARCH31_EVENT_ID_L0C);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ARCH31_EVENT_ID_L0AB_MM1);
        if (!qInL0) {
            LoadL1ToL0A(aL0Tensor, aL1Tensor, 0U, 0U, mPad, D, qN1Total);
        }
        LoadL1ToL0BKHpCoarse(bL0Tensor, bL1Tensor, 0U, 0U, nDealEff, D, kN1Total);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(ARCH31_EVENT_ID_L0AB_MM1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(ARCH31_EVENT_ID_L0AB_MM1);

        MmadParams mmadParams;
        mmadParams.m = mPad;
        mmadParams.n = nDealEff;
        mmadParams.k = D;
        mmadParams.cmatrixSource = false;
        mmadParams.cmatrixInitVal = 1;
        Mmad(cL0Tensor, aL0Tensor, bL0Tensor, mmadParams);
        // AscendC::PipeBarrier<PIPE_M>();  // TODO: 临时注掉，验证去掉后置 barrier
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ARCH31_EVENT_ID_L0AB_MM1);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(ARCH31_EVENT_ID_L0C);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(ARCH31_EVENT_ID_L0C);

        FixpipeParamsV220 fixParams;
        fixParams.mSize = mDeal;
        fixParams.nSize = nDealEff;
        fixParams.srcStride = mPad;
        fixParams.ndNum = 1;
        // L0C->UB 直写：行主序，行间距 nDealEff，与 softmax 读取布局一致。
        fixParams.dstStride = static_cast<uint32_t>(nDealEff);
        Fixpipe(dstUb, cL0Tensor, fixParams);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(ARCH31_EVENT_ID_L0C);
        if (!qResident) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_QP);
        }
        if (!kResident) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(kId);
        }
    }

    // K 预取：搬 K 到指定 L1 slot，供下一次 Mm1 使用（与 softmax/Mm2 重叠）。
    __aicore__ inline void LoadKToL1(const RunInfoArch31& info, uint32_t slot = 0U, bool waitComplete = false)
    {
        const uint8_t kId = (slot == 0U) ? ARCH31_EVENT_ID_L1_K : ARCH31_EVENT_ID_L1_K1;
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(kId);
        CopyKeyToL1(info.kGmOffset, info.nDeal, HeadDim(), slot);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(kId);
        if (waitComplete) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(kId);
        }
    }

    // 异步 V 预取：搬完即返回，由下一次 Mm2 等待 MTE2_MTE1。
    __aicore__ inline void PrefetchVToL1(const RunInfoArch31& info, uint32_t slot = 2U)
    {
        const uint8_t vId = (slot == 2U) ? ARCH31_EVENT_ID_L1_V : ARCH31_EVENT_ID_L1_V1;
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(vId);
        CopyValueToL1(info.vGmOffset, info.nDeal, HeadDim(), slot);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(vId);
    }

    // 同一 Q 块只调用一次：把 Q 常驻到 qpBufL1[0]，事件 token 与 Process 的初末 Set/Wait 平衡。
    __aicore__ inline void LoadQToL1(const RunInfoArch31& info, uint32_t slot = 0U, bool waitComplete = true)
    {
        if (slot == 0U) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_Q0);
            CopyQGmToL1(info.qGmOffset, info.mDeal, HeadDim(), slot);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(ARCH31_EVENT_ID_L1_Q0);
            if (waitComplete) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ARCH31_EVENT_ID_L1_Q0);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_Q0);
        } else {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_Q1);
            CopyQGmToL1(info.qGmOffset, info.mDeal, HeadDim(), slot);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(ARCH31_EVENT_ID_L1_Q1);
            if (waitComplete) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ARCH31_EVENT_ID_L1_Q1);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_Q1);
        }
    }

    // Q 常驻 L0A slot0：每个 Q 块只做一次 L1->L0，后续 Mm1 用 qInL0=true 跳过。
    __aicore__ inline void LoadQToL0(const RunInfoArch31& info, uint32_t qSlot = 0U)
    {
        uint32_t D = HeadDim();
        uint32_t mPad = Arch31NDealPad(info.mDeal);
        uint32_t qN1Total = CeilDiv(info.mDeal, 16U);
        LocalTensor<Q_T> aL0 = GetL0AHpTensor(0U);
        LocalTensor<Q_T> aL1 = GetQP1QTensor(qSlot);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ARCH31_EVENT_ID_L0AB_MM1);
        LoadL1ToL0A(aL0, aL1, 0U, 0U, mPad, D, qN1Total);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ARCH31_EVENT_ID_L0AB_MM1);
    }

    // PV 由 Fixpipe 直接写 UB（dstUb 指向 O 累积的 pOut slot），省去 L0C->L1->UB 往返。
    __aicore__ inline void ComputeMm2OnchipHpCoarse(const RunInfoArch31& info, uint32_t slot, bool vResident = false,
                                                    bool vPrefetched = false, bool vRelease = true,
                                                    LocalTensor<half> dstUb = LocalTensor<half>())
    {
        const uint32_t vSlot = 2U + slot;
        const uint8_t vId = (slot == 0U) ? ARCH31_EVENT_ID_L1_V : ARCH31_EVENT_ID_L1_V1;
        uint32_t mDeal = info.mDeal;
        uint32_t nDeal = info.nDeal;
        uint64_t vGmOffset = info.vGmOffset;
        uint32_t D = HeadDim();
        uint32_t nTileV = constInfo.nTileV;
        if (nTileV == 0) {
            nTileV = D;
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_QP);
        uint32_t nDealEff = Arch31NDealPad(nDeal);
        uint32_t mPad = Arch31NDealPad(mDeal);
        uint32_t pN1Total = CeilDiv(mDeal, 16U);
        uint32_t vN1Total = CeilDiv(nDeal, 16U);

        LocalTensor<half> cL0Tensor = GetL0CHpTensor(1U);
        LocalTensor<half> aL0Tensor = GetL0AHpTensor(1U);
        LocalTensor<KV_T> bL0Tensor = GetL0BHpTensor(1U);
        LocalTensor<half> aL1Tensor = GetPL1Tensor(slot);
        LocalTensor<KV_T> bL1Tensor = GetKvL1Tensor(vSlot);

        if (vPrefetched) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(vId);
        }
        for (uint32_t nTileIdx = 0; nTileIdx < D; nTileIdx += nTileV) {
            uint32_t nAct = Min(nTileV, D - nTileIdx);
            if (!vResident) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(vId);
                CopyValueToL1(vGmOffset + nTileIdx, nDeal, nAct, vSlot);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(vId);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(vId);
            }

            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(ARCH31_EVENT_ID_L0C_M2);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ARCH31_EVENT_ID_L0AB);
            LoadL1ToL0A(aL0Tensor, aL1Tensor, 0U, 0U, mPad, nDealEff, pN1Total);
            LoadL1ToL0BVHpCoarse(bL0Tensor, bL1Tensor, 0U, 0U, nDealEff, nAct, vN1Total);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(ARCH31_EVENT_ID_L0AB);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(ARCH31_EVENT_ID_L0AB);

            MmadParams mmadParams;
            mmadParams.m = mPad;
            mmadParams.n = nAct;
            mmadParams.k = nDealEff;
            mmadParams.cmatrixSource = false;
            mmadParams.cmatrixInitVal = 1;
            Mmad(cL0Tensor, aL0Tensor, bL0Tensor, mmadParams);
            // AscendC::PipeBarrier<PIPE_M>();  // TODO: 临时注掉，验证去掉后置 barrier
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ARCH31_EVENT_ID_L0AB);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(ARCH31_EVENT_ID_L0C_M2);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(ARCH31_EVENT_ID_L0C_M2);

            FixpipeParamsV220 fixParams;
            fixParams.mSize = mDeal;
            fixParams.nSize = nAct;
            fixParams.srcStride = mPad;
            fixParams.ndNum = 1;
            // L0C->UB 直写：行主序，行间距 D，与 O 累积读取布局一致。
            fixParams.dstStride = static_cast<uint32_t>(D);
            Fixpipe(dstUb[nTileIdx], cL0Tensor, fixParams);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(ARCH31_EVENT_ID_L0C_M2);
            if (!vResident) {
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(vId);
            }
        }
        // 常驻 V 由最后一个消费者释放，避免 G 个 head 共享时过早置位。
        if (vResident && vRelease) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(vId);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_QP);
    }

    static __simd_vf__ inline void ZeroPadRowsVf(__ubuf__ KV_T* pad, uint32_t rowBegin, uint32_t rowEnd, uint32_t cols)
    {
        constexpr uint32_t lanes = ARCH31_PER_VEG_NUM_FP16;
        Reg::RegTensor<KV_T> zeroReg;
        Reg::Duplicate<KV_T>(zeroReg, static_cast<KV_T>(0));
        uint16_t chunks = static_cast<uint16_t>((cols + lanes - 1U) / lanes);
        for (uint32_t r = rowBegin; r < rowEnd; r++) {
            for (uint16_t c = 0; c < chunks; c++) {
                uint32_t cnt = cols - static_cast<uint32_t>(c) * lanes;
                if (cnt > lanes) {
                    cnt = lanes;
                }
                Reg::MaskReg preg = Reg::UpdateMask<KV_T>(cnt);
                Reg::DataCopy(pad + static_cast<uint64_t>(r) * cols + static_cast<uint32_t>(c) * lanes, zeroReg, preg);
            }
        }
    }

protected:
    __aicore__ inline void CopyNd2NzHelper(LocalTensor<half>& l1Tensor, GlobalTensor<half>& srcGm, uint64_t gmOffset,
                                           uint32_t rows, uint32_t cols, uint64_t gmRowStride)
    {
        Nd2NzParams nd2nzParams;
        nd2nzParams.ndNum = 1;
        nd2nzParams.nValue = rows;
        nd2nzParams.dValue = cols;
        nd2nzParams.srcNdMatrixStride = 0;
        nd2nzParams.srcDValue = gmRowStride;
        nd2nzParams.dstNzC0Stride = CeilDiv(rows, 16U) * 16U;
        nd2nzParams.dstNzNStride = 1;
        nd2nzParams.dstNzMatrixStride = 0;
        DataCopy(l1Tensor, srcGm[gmOffset], nd2nzParams);
    }

    __aicore__ inline void CopyQGmToL1(uint64_t qGmOffset, uint32_t mDeal, uint32_t dInner, uint32_t slot = 0U)
    {
        constexpr bool isBnsdLayout = (FIAT::layout == FIA_LAYOUT_ARCH31::BNSD);
        uint64_t qRowStride = isBnsdLayout ? static_cast<uint64_t>(dInner) : constInfo.qHeadNum * constInfo.headDim;
        LocalTensor<Q_T> qpL1 = GetQP1QTensor(slot);
        CopyNd2NzHelper(qpL1, queryGm, qGmOffset, mDeal, dInner, qRowStride);
    }

    __aicore__ inline void CopyTailFracPadToL1(GlobalTensor<KV_T>& srcGm, uint64_t gmOffset, uint32_t nDeal,
                                               uint32_t cols, uint64_t gmRowStride, LocalTensor<KV_T>& l1Tensor)
    {
        uint32_t nDealPad = Arch31NDealPad(nDeal);
        uint32_t nDealWhole = nDeal & ~15U;
        uint32_t nDealRem = nDeal - nDealWhole;
        uint32_t n1Total = CeilDiv(nDeal, 16U);
        LocalTensor<KV_T> padUb = kvTailPadUb.Get<KV_T>();
        if (nDealWhole > 0) {
            Nd2NzParams nd2nzParams;
            nd2nzParams.ndNum = 1;
            nd2nzParams.nValue = nDealWhole;
            nd2nzParams.dValue = cols;
            nd2nzParams.srcNdMatrixStride = 0;
            nd2nzParams.srcDValue = gmRowStride;
            nd2nzParams.dstNzC0Stride = n1Total * 16U;
            nd2nzParams.dstNzNStride = 1;
            nd2nzParams.dstNzMatrixStride = 0;
            DataCopy(l1Tensor, srcGm[gmOffset], nd2nzParams);
        }
        DataCopyExtParams extParams;
        extParams.blockCount = static_cast<uint16_t>(nDealRem);
        extParams.blockLen = cols * sizeof(KV_T);
        extParams.srcStride = static_cast<uint32_t>((gmRowStride - cols) * sizeof(KV_T));
        extParams.dstStride = 0;
        DataCopyPadExtParams<KV_T> padExtParams(false, 0, 0, 0);
        DataCopyPad(padUb, srcGm[gmOffset + nDealWhole * gmRowStride], extParams, padExtParams);
        SetFlag<HardEvent::MTE2_V>(ARCH31_EVENT_ID_KV_TAIL);
        WaitFlag<HardEvent::MTE2_V>(ARCH31_EVENT_ID_KV_TAIL);

        ZeroPadRowsVf(reinterpret_cast<__ubuf__ KV_T*>(padUb.GetPhyAddr()), nDealRem, nDealPad, cols);
        SetFlag<HardEvent::V_MTE3>(ARCH31_EVENT_ID_KV_TAIL);
        WaitFlag<HardEvent::V_MTE3>(ARCH31_EVENT_ID_KV_TAIL);
        uint32_t k1Total = cols / 16U;
        DataCopyParams cpyParams;
        cpyParams.blockCount = 16U;
        cpyParams.blockLen = 1U;
        cpyParams.srcStride = (cols - 16U) * sizeof(KV_T) / ONE_BLOCK_SIZE;
        cpyParams.dstStride = 0;
        for (uint32_t g = 0; g < k1Total; g++) {
            uint64_t l1Dst = (static_cast<uint64_t>(g) * n1Total + (n1Total - 1)) * ARCH31_FRAC_HALF_ELEMS;
            DataCopy(l1Tensor[l1Dst], padUb[g * 16U], cpyParams);
        }
        SetFlag<HardEvent::MTE3_MTE1>(ARCH31_EVENT_ID_KV_TAIL);
        WaitFlag<HardEvent::MTE3_MTE1>(ARCH31_EVENT_ID_KV_TAIL);
    }

    __aicore__ inline void CopyKeyToL1(uint64_t kGmOffset, uint32_t nDeal, uint32_t dInner, uint32_t slot = 0U)
    {
        constexpr bool isBnsdLayout = (FIAT::layout == FIA_LAYOUT_ARCH31::BNSD);
        uint64_t kRowStride = isBnsdLayout ? static_cast<uint64_t>(dInner) : constInfo.kvHeadNum * constInfo.headDim;
        LocalTensor<KV_T> kvL1 = GetKvL1Tensor(slot);
        if (nDeal % 16U != 0) {
            CopyTailFracPadToL1(keyGm, kGmOffset, nDeal, dInner, kRowStride, kvL1);
            return;
        }
        CopyNd2NzHelper(kvL1, keyGm, kGmOffset, nDeal, dInner, kRowStride);
    }

    __aicore__ inline void CopyValueToL1(uint64_t vGmOffset, uint32_t nDeal, uint32_t dInner, uint32_t slot = 1U)
    {
        constexpr bool isBnsdLayout = (FIAT::layout == FIA_LAYOUT_ARCH31::BNSD);
        uint64_t vRowStride =
            isBnsdLayout ? static_cast<uint64_t>(constInfo.headDim) : constInfo.kvHeadNum * constInfo.headDim;
        LocalTensor<KV_T> kvL1 = GetKvL1Tensor(slot);
        if (nDeal % 16U != 0) {
            CopyTailFracPadToL1(valueGm, vGmOffset, nDeal, dInner, vRowStride, kvL1);
            return;
        }
        CopyNd2NzHelper(kvL1, valueGm, vGmOffset, nDeal, dInner, vRowStride);
    }

    __aicore__ inline void CopyPGmToL1(uint64_t pGmOffset, uint32_t mDeal, uint32_t nDeal, uint64_t pRowStride)
    {
        LocalTensor<half> qpL1 = GetQP1L1Tensor(1U);
        CopyNd2NzHelper(qpL1, softmaxPFp16Gm, pGmOffset, mDeal, nDeal, pRowStride);
    }

    static constexpr uint32_t ARCH31_FRAC_HALF_ELEMS = 256; // 16*16

    __aicore__ inline void LoadL1ToL0A(LocalTensor<Q_T>& aL0, LocalTensor<Q_T>& aL1, uint32_t mTile, uint32_t kStart,
                                       uint32_t mActSize, uint32_t kActSize, uint32_t n1TotalSrc)
    {
        uint32_t mStep = CeilDiv(mActSize, 16U);
        uint32_t kStep = CeilDiv(kActSize, 16U);
        uint64_t srcFracBase = static_cast<uint64_t>(kStart / 16U) * n1TotalSrc + mTile / 16U;
#if (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003))
        for (uint32_t m1 = 0; m1 < mStep; ++m1) {
            LoadData2DParams loadData2DParams;
            loadData2DParams.startIndex = 0;
            loadData2DParams.repeatTimes = static_cast<uint8_t>(kStep);
            loadData2DParams.srcStride = static_cast<uint16_t>(n1TotalSrc);
            loadData2DParams.dstGap = 0;
            loadData2DParams.ifTranspose = false;
            LoadData(aL0[m1 * kStep * ARCH31_FRAC_HALF_ELEMS], aL1[(srcFracBase + m1) * ARCH31_FRAC_HALF_ELEMS],
                     loadData2DParams);
        }
#elif (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3113))
        LoadData2DParamsV2 loadData2DParams;
        loadData2DParams.mStartPosition = 0;
        loadData2DParams.kStartPosition = 0;
        loadData2DParams.mStep = static_cast<uint16_t>(mStep);
        loadData2DParams.kStep = static_cast<uint16_t>(kStep);
        loadData2DParams.srcStride = static_cast<int32_t>(n1TotalSrc);
        loadData2DParams.dstStride = static_cast<uint16_t>(mStep);
        loadData2DParams.ifTranspose = false;
        LoadData(aL0, aL1[srcFracBase * ARCH31_FRAC_HALF_ELEMS], loadData2DParams);
#endif
    }

    __aicore__ inline void LoadL1ToL0BK(LocalTensor<KV_T>& bL0, LocalTensor<KV_T>& bL1, uint32_t nTile, uint32_t kStart,
                                        uint32_t nActSize, uint32_t kActSize, uint32_t n1TotalSrc)
    {
        uint32_t mStep = CeilDiv(nActSize, 16U);
        uint32_t kStep = CeilDiv(kActSize, 16U);
        uint32_t nHalf = (nTile % 16U) / 8U;
        uint64_t srcFracBase = static_cast<uint64_t>(kStart / 16U) * n1TotalSrc + nTile / 16U;
        uint64_t srcHalfOffset = static_cast<uint64_t>(nHalf) * (ARCH31_FRAC_HALF_ELEMS / 2U);
#if (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003))
        for (uint32_t m1 = 0; m1 < mStep; ++m1) {
            LoadData2DParams loadData2DParams;
            loadData2DParams.startIndex = 0;
            loadData2DParams.repeatTimes = static_cast<uint8_t>(kStep);
            loadData2DParams.srcStride = static_cast<uint16_t>(n1TotalSrc);
            loadData2DParams.dstGap = 0;
            loadData2DParams.ifTranspose = false;
            LoadData(bL0[m1 * kStep * ARCH31_FRAC_HALF_ELEMS],
                     bL1[(srcFracBase + m1) * ARCH31_FRAC_HALF_ELEMS + srcHalfOffset], loadData2DParams);
        }
#elif (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3113))
        LoadData2DParamsV2 loadData2DParams;
        loadData2DParams.mStartPosition = 0;
        loadData2DParams.kStartPosition = 0;
        loadData2DParams.mStep = static_cast<uint16_t>(mStep);
        loadData2DParams.kStep = static_cast<uint16_t>(kStep);
        loadData2DParams.srcStride = static_cast<int32_t>(n1TotalSrc);
        loadData2DParams.dstStride = static_cast<uint16_t>(mStep);
        loadData2DParams.ifTranspose = false;
        LoadData(bL0, bL1[srcFracBase * ARCH31_FRAC_HALF_ELEMS], loadData2DParams);
#endif
    }

    __aicore__ inline void LoadL1ToL0BV(LocalTensor<KV_T>& bL0, LocalTensor<KV_T>& bL1, uint32_t kStart, uint32_t nTile,
                                        uint32_t kActSize, uint32_t nActSize, uint32_t n1TotalSrc)
    {
        uint32_t mStep = CeilDiv(kActSize, 16U);
        uint32_t kStep = CeilDiv(nActSize, 16U);
        uint32_t dstStrideFrags = CeilDiv(nActSize, 16U);
        uint64_t srcFracBase = static_cast<uint64_t>(nTile / 16U) * n1TotalSrc + kStart / 16U;
#if (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003))
        for (uint32_t k1 = 0; k1 < kStep; ++k1) {
            LoadData2dTransposeParams loadData2DParams;
            loadData2DParams.startIndex = 0;
            loadData2DParams.repeatTimes = static_cast<uint8_t>(mStep);
            loadData2DParams.srcStride = 1;
            loadData2DParams.dstGap = 0;
            loadData2DParams.dstFracGap = 0;
            loadData2DParams.addrMode = 0;
            LoadDataWithTranspose(bL0[k1 * dstStrideFrags * ARCH31_FRAC_HALF_ELEMS],
                                  bL1[(srcFracBase + k1 * n1TotalSrc) * ARCH31_FRAC_HALF_ELEMS], loadData2DParams);
        }
#elif (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3113))
        LoadData2DParamsV2 loadData2DParams;
        loadData2DParams.mStartPosition = 0;
        loadData2DParams.kStartPosition = 0;
        loadData2DParams.mStep = static_cast<uint16_t>(mStep);
        loadData2DParams.kStep = static_cast<uint16_t>(kStep);
        loadData2DParams.srcStride = static_cast<int32_t>(n1TotalSrc);
        loadData2DParams.dstStride = static_cast<uint16_t>(dstStrideFrags);
        loadData2DParams.ifTranspose = true;
        LoadData(bL0, bL1[srcFracBase * ARCH31_FRAC_HALF_ELEMS], loadData2DParams);
#endif
    }

protected:
    GlobalTensor<Q_T> queryGm;
    GlobalTensor<KV_T> keyGm;
    GlobalTensor<KV_T> valueGm;
    GlobalTensor<MM_OUT_T> mm1ResGm;   // Cube QK^T 输出
    GlobalTensor<half> softmaxPFp16Gm; // softmaxP FP16
    GlobalTensor<MM_OUT_T> mm2ResGm;   // Cube attn V 输出

    TBuf<TPosition::A1> qpBufL1;
    TBuf<TPosition::A1> kvBufL1;
    TBuf<TPosition::A1> pOnchipBufL1;
    TBuf<TPosition::A2> tmpBufL0A;
    TBuf<TPosition::B2> tmpBufL0B;
    TBuf<TPosition::CO1> tmpBufL0C;
    TBuf<TPosition::VECCALC> kvTailPadUb;

    ConstInfoArch31 constInfo{};
};

} // namespace AttentionCommonArch31

#endif // FIA_BLOCK_CUBE_NONQUANT_ARCH31_H
