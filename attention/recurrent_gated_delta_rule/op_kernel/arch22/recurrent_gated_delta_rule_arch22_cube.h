/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file recurrent_gated_delta_rule_arch22_cube.h
 * \brief Vector + cube (1 AIC : 2 AIV) decode path using chunked WY formulation.
 *  Enabled only for Ascend910B, gk absent, dk=dv=128, 0<nv<=16 (see host tiling).
 *  Each batch head runs as one chunk of at most MAX_MTP (8) tokens.
 */

#ifndef RECURRENT_GATED_DELTA_RULE_ARCH22_CUBE_H
#define RECURRENT_GATED_DELTA_RULE_ARCH22_CUBE_H

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "../recurrent_gated_delta_rule_tiling_data.h"
#include "recurrent_gated_delta_rule_arch22.h"

namespace RecurrentGatedDeltaRule {
using namespace AscendC;
using namespace matmul;

constexpr uint32_t CUBE_ROWS = 64; // v-rows per AIV (full Dv=128 split over 2 AIVs)
constexpr uint32_t CUBE_DIM = 128; // Dk == Dv == 128
constexpr uint32_t CUBE_MAX_NV = 16;
constexpr uint64_t CUBE_WS_S0_BYTES = 32768;  // one [128,128] half slot
constexpr uint64_t CUBE_WS_KQ_BYTES = 4096;   // one [16,128] half slot
constexpr uint64_t CUBE_WS_X_BYTES = 8192;    // one [16,128] float slot
constexpr uint64_t CUBE_WS_GRAM_BYTES = 1024; // one [16,16] float slot
constexpr uint64_t CUBE_WS_S0_OFF = 0;
constexpr uint64_t CUBE_WS_KQ_OFF = CUBE_WS_S0_OFF + 2 * CUBE_WS_S0_BYTES; // 65536
constexpr uint64_t CUBE_WS_X_OFF = CUBE_WS_KQ_OFF + 2 * CUBE_WS_KQ_BYTES;  // 73728
constexpr uint64_t CUBE_WS_GRAM_OFF = CUBE_WS_X_OFF + 2 * CUBE_WS_X_BYTES; // 90112
constexpr uint64_t CUBE_WS_BLOCK_BYTES = 92160;
constexpr uint16_t CUBE_FLAG_AIV2AIC0 = 2;
constexpr uint16_t CUBE_FLAG_AIC2AIV0 = 3;
constexpr uint16_t CUBE_FLAG_AIV2AIC1 = 4;
constexpr uint16_t CUBE_FLAG_AIC2AIV1 = 5;

using CubeInT = MatmulType<TPosition::GM, CubeFormat::ND, half>;
using CubeCT = MatmulType<TPosition::GM, CubeFormat::ND, float>;
using CubeMT = matmul::MatmulImpl<CubeInT, CubeInT, CubeCT>;

struct CubeTaskDesc {
    int32_t seq0 = 0;
    int32_t seqLen = 0;
    uint32_t head = 0;
    uint32_t rowBase = 0;
    uint64_t stateSlot = 0;
    uint64_t stateOutSlots[MAX_MTP];
};

__aicore__ inline float ScalarExp(float x)
{
    if (x < -87.0f) {
        return 0.0f;
    }
    if (x > 88.0f) {
        x = 88.0f;
    }
    constexpr float invLn2 = 1.4426950408889634f;
    constexpr float ln2Hi = 0.693145751953125f;
    constexpr float ln2Lo = 1.428606765330187e-6f;
    float fx = x * invLn2;
    int32_t n = static_cast<int32_t>(fx + (fx >= 0.0f ? 0.5f : -0.5f));
    float r = x - static_cast<float>(n) * ln2Hi - static_cast<float>(n) * ln2Lo;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.1666666716337204f +
                                                  r * (0.0416666679084301f +
                                                       r * (0.008333333767950535f + r * 0.0013888889225199819f)))));
    int32_t e = n + 127;
    if (e <= 0) {
        return 0.0f;
    }
    if (e > 254) {
        e = 254;
    }
    union {
        uint32_t u;
        float f;
    } s;
    s.u = static_cast<uint32_t>(e) << 23;
    return p * s.f;
}

template <typename inType, typename outType, typename stateType>
class RGDRCube {
public:
    __aicore__ inline RGDRCube(const RecurrentGatedDeltaRuleTilingData* tilingData, GM_ADDR wsUser)
    {
        tiling_ = tilingData;
        wsUser_ = wsUser;
        B_ = tilingData->b;
        T_ = tilingData->t;
        NK_ = tilingData->nk;
        NV_ = tilingData->nv;
        realK_ = tilingData->dk;
        realV_ = tilingData->dv;
        scale_ = tilingData->scale;
        hasAcceptedTokens_ = (tilingData->hasAcceptedTokens == 1);
        hasGama_ = (tilingData->hasGama == 1);
        vStep_ = tilingData->vStep;
        nChunks_ = 1;
        stateStride0_ = tilingData->stateStride0;
        stateStride1_ = tilingData->stateStride1;
        cubeGroupNum_ = tilingData->cubeGroupNum;
    }

    __aicore__ inline void Init(const RGDRInitParams& initParams, TPipe* pipe)
    {
        pipe_ = pipe;
        SetGlobalTensors(initParams);
        if ASCEND_IS_AIV {
            groupIdx_ = static_cast<uint64_t>(GetBlockIdx()) / 2;
            subIdx_ = static_cast<uint32_t>(GetSubBlockIdx());
        } else {
            groupIdx_ = static_cast<uint64_t>(GetBlockIdx());
            subIdx_ = 0;
        }
        const uint64_t totalTasks = static_cast<uint64_t>(B_) * NV_ * nChunks_;
        const uint64_t groups = (cubeGroupNum_ == 0) ? 1 : static_cast<uint64_t>(cubeGroupNum_);
        tStart_ = (totalTasks * groupIdx_) / groups;
        tEnd_ = (totalTasks * (groupIdx_ + 1)) / groups;

        const uint64_t wsBase = groupIdx_ * CUBE_WS_BLOCK_BYTES;
        wsS0_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(wsUser_ + wsBase + CUBE_WS_S0_OFF), 2 * 128 * 128);
        wsKQ_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(wsUser_ + wsBase + CUBE_WS_KQ_OFF), 2 * 16 * 128);
        wsX_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsUser_ + wsBase + CUBE_WS_X_OFF), 2 * 16 * 128);
        wsGram_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsUser_ + wsBase + CUBE_WS_GRAM_OFF), 2 * 16 * 16);

        if ASCEND_IS_AIC {
            xMT_.Init(&tiling_->matmulTilingCube, pipe_);
            gMT_.Init(&tiling_->matmulTilingCube, pipe_);
        }
        if ASCEND_IS_AIV {
            InitLocalBuffers();
        }
    }

    __aicore__ inline void Process()
    {
        if ASCEND_IS_AIC {
            ProcessAIC();
        }
        if ASCEND_IS_AIV {
            ProcessAIV();
        }
    }

private:
    __aicore__ inline void SetGlobalTensors(const RGDRInitParams& p)
    {
        queryGm_.SetGlobalBuffer((__gm__ inType*)p.query);
        keyGm_.SetGlobalBuffer((__gm__ inType*)p.key);
        valueGm_.SetGlobalBuffer((__gm__ inType*)p.value);
        gamaGm_.SetGlobalBuffer((__gm__ float*)p.gama);
        betaGm_.SetGlobalBuffer((__gm__ inType*)p.beta);
        initStateGm_.SetGlobalBuffer((__gm__ stateType*)p.initState);
        cuSeqlensGm_.SetGlobalBuffer((__gm__ int32_t*)p.cuSeqlens);
        ssmStateIndicesGm_.SetGlobalBuffer((__gm__ int32_t*)p.ssmStateIndices);
        numAcceptedTokensGm_.SetGlobalBuffer((__gm__ int32_t*)p.numAcceptedTokens);
        finalStateGm_.SetGlobalBuffer((__gm__ stateType*)p.finalState);
        attnOutGm_.SetGlobalBuffer((__gm__ outType*)p.attnOut);
    }

    // ---------------------------------------------------------------- AIC
    __aicore__ inline void AicWaitAiv(uint32_t buf)
    {
        if (buf == 0) {
            AscendC::CrossCoreWaitFlag(CUBE_FLAG_AIV2AIC0);
        } else {
            AscendC::CrossCoreWaitFlag(CUBE_FLAG_AIV2AIC1);
        }
    }

    __aicore__ inline void AicSignalAiv(uint32_t buf)
    {
        if (buf == 0) {
            AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(CUBE_FLAG_AIC2AIV0);
        } else {
            AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(CUBE_FLAG_AIC2AIV1);
        }
    }

    __aicore__ inline void AivSignalAic(uint32_t buf)
    {
        if (buf == 0) {
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(CUBE_FLAG_AIV2AIC0);
        } else {
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(CUBE_FLAG_AIV2AIC1);
        }
    }

    __aicore__ inline void AivWaitAic(uint32_t buf)
    {
        if (buf == 0) {
            AscendC::CrossCoreWaitFlag(CUBE_FLAG_AIC2AIV0);
        } else {
            AscendC::CrossCoreWaitFlag(CUBE_FLAG_AIC2AIV1);
        }
    }

    __aicore__ inline void ProcessAIC()
    {
        const uint64_t taskNum = tEnd_ - tStart_;
        for (uint64_t idx = 0; idx < taskNum; ++idx) {
            const uint32_t buf = static_cast<uint32_t>(idx & 1);
            AicWaitAiv(buf);
            // X^T = KQ[16,128] * S0^T[128,128] -> [16,128] fp32
            RunMatmul(xMT_, 16, 128, 128, wsKQ_[buf * 16 * 128], wsS0_[buf * 128 * 128], wsX_[buf * 16 * 128], true);
            // Gram = KQ[16,128] * KQ^T[128,16] -> [16,16] fp32
            RunMatmul(gMT_, 16, 16, 128, wsKQ_[buf * 16 * 128], wsKQ_[buf * 16 * 128], wsGram_[buf * 16 * 16], true);
            AicSignalAiv(buf);
        }
    }

    __aicore__ inline void RunMatmul(CubeMT& mm, int32_t M, int32_t N, int32_t K, const GlobalTensor<half>& a,
                                     const GlobalTensor<half>& b, const GlobalTensor<float>& c, bool transB)
    {
        mm.SetOrgShape(M, N, K);
        mm.SetSingleShape(M, N, K);
        mm.SetTensorA(a, false);
        mm.SetTensorB(b, transB);
        mm.IterateAll(c);
        mm.End();
    }

    // ---------------------------------------------------------------- AIV buffers
    __aicore__ inline void InitLocalBuffers()
    {
        // UB layout (bytes, 32B aligned), double-buffered per-task state sets
        pipe_->InitBuffer(ubBuf_, 189 * 1024);
        uint32_t off = 0;
        for (uint32_t b = 0; b < 2; ++b) {
            offStateIn_[b] = off;
            off += (CUBE_ROWS * CUBE_DIM * sizeof(float) + 31U) / 32U * 32U;
        }
        for (uint32_t b = 0; b < 2; ++b) {
            offKF32_[b] = off;
            off += (MAX_MTP * CUBE_DIM * sizeof(float) + 31U) / 32U * 32U;
        }
        offQF32_ = off;
        off += (MAX_MTP * CUBE_DIM * sizeof(float) + 31U) / 32U * 32U;
        for (uint32_t b = 0; b < 2; ++b) {
            offVF32_[b] = off;
            off += (MAX_MTP * CUBE_ROWS * sizeof(float) + 31U) / 32U * 32U;
        }
        offX_ = off;
        off += (16 * CUBE_DIM * sizeof(float) + 31U) / 32U * 32U;
        offGram_ = off;
        off += (16 * 16 * sizeof(float) + 31U) / 32U * 32U;
        offY_ = off;
        off += (MAX_MTP * CUBE_ROWS * sizeof(float) + 31U) / 32U * 32U;
        offBroad_ = off;
        off += (CUBE_ROWS * 8 * sizeof(float) + 31U) / 32U * 32U;
        offStateHalf_ = off;
        off += (CUBE_ROWS * CUBE_DIM * sizeof(half) + 31U) / 32U * 32U;
        offKQHalf_ = off;
        off += (16 * CUBE_DIM * sizeof(half) + 31U) / 32U * 32U;
        offQRaw_ = off;
        off += (MAX_MTP * CUBE_DIM * sizeof(inType) + 31U) / 32U * 32U;
        offKRaw_ = off;
        off += (MAX_MTP * CUBE_DIM * sizeof(inType) + 31U) / 32U * 32U;
        offVRaw_ = off;
        off += (MAX_MTP * CUBE_ROWS * sizeof(inType) + 31U) / 32U * 32U;
        offOutBf16_ = off;
        off += (MAX_MTP * CUBE_ROWS * sizeof(outType) + 31U) / 32U * 32U;
        offStateRaw_ = off;
        off += (CUBE_ROWS * CUBE_DIM * sizeof(stateType) + 31U) / 32U * 32U;
        offStateOut_ = off;
        off += (CUBE_ROWS * CUBE_DIM * sizeof(stateType) + 31U) / 32U * 32U;

        for (uint32_t b = 0; b < 2; ++b) {
            stateInUb_[b] = ubBuf_.GetWithOffset<float>(CUBE_ROWS * CUBE_DIM, offStateIn_[b]);
            kF32Ub_[b] = ubBuf_.GetWithOffset<float>(MAX_MTP * CUBE_DIM, offKF32_[b]);
            vF32Ub_[b] = ubBuf_.GetWithOffset<float>(MAX_MTP * CUBE_ROWS, offVF32_[b]);
        }
        qF32Ub_ = ubBuf_.GetWithOffset<float>(MAX_MTP * CUBE_DIM, offQF32_);
        xUb_ = ubBuf_.GetWithOffset<float>(16 * CUBE_DIM, offX_);
        gramUb_ = ubBuf_.GetWithOffset<float>(16 * 16, offGram_);
        yUb_ = ubBuf_.GetWithOffset<float>(MAX_MTP * CUBE_ROWS, offY_);
        broadUb_ = ubBuf_.GetWithOffset<float>(CUBE_ROWS * 8, offBroad_);
        stateHalfUb_ = ubBuf_.GetWithOffset<half>(CUBE_ROWS * CUBE_DIM, offStateHalf_);
        kqHalfUb_ = ubBuf_.GetWithOffset<half>(16 * CUBE_DIM, offKQHalf_);
        qRawUb_ = ubBuf_.GetWithOffset<inType>(MAX_MTP * CUBE_DIM, offQRaw_);
        kRawUb_ = ubBuf_.GetWithOffset<inType>(MAX_MTP * CUBE_DIM, offKRaw_);
        vRawUb_ = ubBuf_.GetWithOffset<inType>(MAX_MTP * CUBE_ROWS, offVRaw_);
        outBf16Ub_ = ubBuf_.GetWithOffset<outType>(MAX_MTP * CUBE_ROWS, offOutBf16_);
        stateRawUb_ = ubBuf_.GetWithOffset<stateType>(CUBE_ROWS * CUBE_DIM, offStateRaw_);
        stateOutUb_ = ubBuf_.GetWithOffset<stateType>(CUBE_ROWS * CUBE_DIM, offStateOut_);

        evtMte2ToVRaw_ = GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>();
        evtMte2ToVX_ = GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>();
        evtVtoMte3_ = GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>();
        evtMte3ToV_ = GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>();
        evtWsMte3ToV_ = GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>();
        evtAWork_[0] = GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>();
        evtVtoMte2Raw_ = GetTPipePtr()->AllocEventID<HardEvent::V_MTE2>();
        evtVtoMte2X_ = GetTPipePtr()->AllocEventID<HardEvent::V_MTE2>();
        evtXGramToS_ = GetTPipePtr()->AllocEventID<HardEvent::MTE2_S>();
        SetFlag<HardEvent::V_MTE2>(evtVtoMte2Raw_);
        SetFlag<HardEvent::V_MTE2>(evtVtoMte2X_);
        SetFlag<HardEvent::MTE3_V>(evtMte3ToV_);
        SetFlag<HardEvent::MTE3_V>(evtWsMte3ToV_);
        SetFlag<HardEvent::MTE3_V>(evtAWork_[0]);
        initialized_ = true;
    }

    // ---------------------------------------------------------------- AIV main
    __aicore__ inline void BuildDesc(uint64_t ti, CubeTaskDesc& d)
    {
        const uint64_t c = ti % nChunks_;
        const uint64_t rem = ti / nChunks_;
        const uint64_t h = rem % NV_;
        const uint64_t b = rem / NV_;
        if (b != prepBatch_) {
            int32_t start = 0;
            if (prepBatch_ != static_cast<uint64_t>(-1) && b == prepBatch_ + 1) {
                start = prepSeq0_ + prepSeqLen_;
            } else {
                for (uint64_t bb = 0; bb < b; ++bb) {
                    start += cuSeqlensGm_.GetValue(bb);
                }
            }
            prepBatch_ = b;
            prepSeq0_ = start;
            prepSeqLen_ = cuSeqlensGm_.GetValue(b);
            if (hasAcceptedTokens_) {
                prepStateSlot_ =
                    static_cast<uint64_t>(ssmStateIndicesGm_.GetValue(start + numAcceptedTokensGm_.GetValue(b) - 1));
            } else {
                prepStateSlot_ = static_cast<uint64_t>(ssmStateIndicesGm_.GetValue(start));
            }
            const int32_t cnt =
                (prepSeqLen_ < static_cast<int32_t>(MAX_MTP)) ? prepSeqLen_ : static_cast<int32_t>(MAX_MTP);
            for (int32_t t = 0; t < cnt; ++t) {
                prepOutSlots_[t] = static_cast<uint64_t>(ssmStateIndicesGm_.GetValue(start + t));
            }
        }
        d.seq0 = prepSeq0_;
        d.seqLen = prepSeqLen_;
        d.head = static_cast<uint32_t>(h);
        d.rowBase = static_cast<uint32_t>(static_cast<uint64_t>(subIdx_) * CUBE_ROWS);
        d.stateSlot = prepStateSlot_;
        const int32_t cnt = (prepSeqLen_ < static_cast<int32_t>(MAX_MTP)) ? prepSeqLen_ : static_cast<int32_t>(MAX_MTP);
        for (int32_t t = 0; t < cnt; ++t) {
            d.stateOutSlots[t] = prepOutSlots_[t];
        }
    }

    __aicore__ inline void LoadRawInputs(const CubeTaskDesc& d)
    {
        const uint32_t C = static_cast<uint32_t>(d.seqLen);
        if (d.seqLen <= 0) {
            return;
        }
        const uint64_t dLen = CUBE_DIM;
        const uint32_t kHead = d.head / (NV_ / NK_);
        const uint64_t stateInOff =
            d.stateSlot * stateStride0_ + static_cast<uint64_t>(d.head) * stateStride1_ + d.rowBase * dLen;
        const uint64_t qkOff = (static_cast<uint64_t>(d.seq0) * NK_ + kHead) * realK_;
        const uint64_t vOff = (static_cast<uint64_t>(d.seq0) * NV_ + d.head) * realV_ + d.rowBase;
        {
            DataCopyExtParams stParams{1, static_cast<uint32_t>(CUBE_ROWS * dLen * sizeof(stateType)), 0, 0, 0};
            DataCopyPadExtParams<stateType> stPad{false, 0, 0, 0};
            DataCopyPad(stateRawUb_, initStateGm_[stateInOff], stParams, stPad);
        }
        {
            DataCopyExtParams qkParams{static_cast<uint16_t>(C), static_cast<uint32_t>(realK_ * sizeof(inType)),
                                       static_cast<uint32_t>((NK_ - 1) * realK_ * sizeof(inType)), 0, 0};
            DataCopyPadExtParams<inType> qkPad{false, 0, 0, 0};
            DataCopyPad(kRawUb_, keyGm_[qkOff], qkParams, qkPad);
            if (subIdx_ == 0) {
                DataCopyPad(qRawUb_, queryGm_[qkOff], qkParams, qkPad);
            }
        }
        {
            DataCopyExtParams vParams{static_cast<uint16_t>(C), static_cast<uint32_t>(CUBE_ROWS * sizeof(inType)),
                                      static_cast<uint32_t>((NV_ * realV_ - CUBE_ROWS) * sizeof(inType)), 0, 0};
            DataCopyPadExtParams<inType> vPad{false, 0, 0, 0};
            DataCopyPad(vRawUb_, valueGm_[vOff], vParams, vPad);
        }
    }

    __aicore__ inline void IssueReadXGram(uint32_t buf)
    {
        DataCopyExtParams xParams{1, static_cast<uint32_t>(16 * CUBE_DIM * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> xPad{false, 0, 0, 0};
        DataCopyPad(xUb_, wsX_[buf * 16 * CUBE_DIM], xParams, xPad);
        DataCopyExtParams gParams{1, static_cast<uint32_t>(16 * 16 * sizeof(float)), 0, 0, 0};
        DataCopyPad(gramUb_, wsGram_[buf * 16 * 16], gParams, xPad);
    }

    __aicore__ inline void PreprocessV(uint32_t buf, const CubeTaskDesc& d)
    {
        const uint32_t C = static_cast<uint32_t>(d.seqLen);
        if (C > 0) {
            const uint64_t gBase = static_cast<uint64_t>(d.seq0) * NV_ + d.head;
            if (C == 4) {
                const uint64_t g1 = gBase + NV_;
                const uint64_t g2 = gBase + 2 * static_cast<uint64_t>(NV_);
                const uint64_t g3 = gBase + 3 * static_cast<uint64_t>(NV_);
                const float gv0 = hasGama_ ? gamaGm_.GetValue(gBase) : 0.0f;
                const float gv1 = hasGama_ ? gamaGm_.GetValue(g1) : 0.0f;
                const float gv2 = hasGama_ ? gamaGm_.GetValue(g2) : 0.0f;
                const float gv3 = hasGama_ ? gamaGm_.GetValue(g3) : 0.0f;
                const bfloat16_t bv0 = betaGm_.GetValue(gBase);
                const bfloat16_t bv1 = betaGm_.GetValue(g1);
                const bfloat16_t bv2 = betaGm_.GetValue(g2);
                const bfloat16_t bv3 = betaGm_.GetValue(g3);
                gammaA_[buf][0] = hasGama_ ? ScalarExp(gv0) : 1.0f;
                gammaA_[buf][1] = hasGama_ ? ScalarExp(gv1) : 1.0f;
                gammaA_[buf][2] = hasGama_ ? ScalarExp(gv2) : 1.0f;
                gammaA_[buf][3] = hasGama_ ? ScalarExp(gv3) : 1.0f;
                betaA_[buf][0] = AscendC::Cast(bv0);
                betaA_[buf][1] = AscendC::Cast(bv1);
                betaA_[buf][2] = AscendC::Cast(bv2);
                betaA_[buf][3] = AscendC::Cast(bv3);
            } else {
                for (uint32_t t = 0; t < C; ++t) {
                    const uint64_t gIdx = gBase + static_cast<uint64_t>(t) * NV_;
                    gammaA_[buf][t] = hasGama_ ? ScalarExp(gamaGm_.GetValue(gIdx)) : 1.0f;
                    bfloat16_t bv = betaGm_.GetValue(gIdx);
                    betaA_[buf][t] = AscendC::Cast(bv);
                }
            }
        }
        WaitFlag<HardEvent::MTE2_V>(evtMte2ToVRaw_);
        WaitFlag<HardEvent::MTE3_V>(evtWsMte3ToV_);
        if (C > 0) {
            if constexpr (std::is_same_v<stateType, float>) {
                DataCopy(stateInUb_[buf], stateRawUb_, CUBE_ROWS * CUBE_DIM);
            } else {
                Cast(stateInUb_[buf], stateRawUb_, RoundMode::CAST_NONE, CUBE_ROWS * CUBE_DIM);
            }
            Cast(stateHalfUb_, stateInUb_[buf], RoundMode::CAST_NONE, CUBE_ROWS * CUBE_DIM);
            Cast(kF32Ub_[buf], kRawUb_, RoundMode::CAST_NONE, C * CUBE_DIM);
            Cast(vF32Ub_[buf], vRawUb_, RoundMode::CAST_NONE, C * CUBE_ROWS);
            if (subIdx_ == 0) {
                Cast(qF32Ub_, qRawUb_, RoundMode::CAST_NONE, C * CUBE_DIM);
                if (lastKqC_ != C) {
                    Duplicate<half>(kqHalfUb_, (half)0, 16 * CUBE_DIM);
                    lastKqC_ = C;
                }
                Cast(kqHalfUb_, kF32Ub_[buf], RoundMode::CAST_NONE, C * CUBE_DIM);
                Cast(kqHalfUb_[8 * CUBE_DIM], qF32Ub_, RoundMode::CAST_NONE, C * CUBE_DIM);
            }
        }
        SetFlag<HardEvent::V_MTE2>(evtVtoMte2Raw_);
        SetFlag<HardEvent::V_MTE3>(evtVtoMte3_);
        WaitFlag<HardEvent::V_MTE3>(evtVtoMte3_);
        if (C > 0) {
            DataCopyParams s0Params{1, static_cast<uint16_t>(CUBE_ROWS * CUBE_DIM * sizeof(half)), 0, 0};
            DataCopyPad(wsS0_[buf * 128 * 128 + static_cast<uint64_t>(subIdx_) * CUBE_ROWS * CUBE_DIM], stateHalfUb_,
                        s0Params);
            if (subIdx_ == 0) {
                DataCopyParams kqParams{1, static_cast<uint16_t>(16 * CUBE_DIM * sizeof(half)), 0, 0};
                DataCopyPad(wsKQ_[buf * 16 * 128], kqHalfUb_, kqParams);
            }
        }
        AivSignalAic(buf);
        SetFlag<HardEvent::MTE3_V>(evtWsMte3ToV_);
    }

    __aicore__ inline void ProcessAIV()
    {
        const uint64_t taskNum = tEnd_ - tStart_;
        if (taskNum == 0) {
            WaitFlag<HardEvent::V_MTE2>(evtVtoMte2Raw_);
            WaitFlag<HardEvent::V_MTE2>(evtVtoMte2X_);
            WaitMte3Events();
            ReleaseEvents();
            return;
        }
        CubeTaskDesc dPrev;
        CubeTaskDesc dCur;
        CubeTaskDesc dNext;
        BuildDesc(tStart_, dCur);
        WaitFlag<HardEvent::V_MTE2>(evtVtoMte2Raw_);
        LoadRawInputs(dCur);
        SetFlag<HardEvent::MTE2_V>(evtMte2ToVRaw_);

        for (uint64_t idx = 0; idx < taskNum; ++idx) {
            const uint32_t buf = static_cast<uint32_t>(idx & 1);
            PreprocessV(buf, dCur);
            if (idx + 1 < taskNum) {
                BuildDesc(tStart_ + idx + 1, dNext);
                WaitFlag<HardEvent::V_MTE2>(evtVtoMte2Raw_);
                LoadRawInputs(dNext);
                SetFlag<HardEvent::MTE2_V>(evtMte2ToVRaw_);
            }
            if (idx > 0) {
                const uint32_t prevBuf = static_cast<uint32_t>((idx - 1) & 1);
                AivWaitAic(prevBuf);
                WaitFlag<HardEvent::V_MTE2>(evtVtoMte2X_);
                IssueReadXGram(prevBuf);
                SetFlag<HardEvent::MTE2_V>(evtMte2ToVX_);
                SetFlag<HardEvent::MTE2_S>(evtXGramToS_);
                FinishTask(prevBuf, dPrev);
            } else {
            }
            dPrev = dCur;
            if (idx + 1 < taskNum) {
                dCur = dNext;
            }
        }
        {
            const uint32_t lastBuf = static_cast<uint32_t>((taskNum - 1) & 1);
            AivWaitAic(lastBuf);
            WaitFlag<HardEvent::V_MTE2>(evtVtoMte2X_);
            IssueReadXGram(lastBuf);
            SetFlag<HardEvent::MTE2_V>(evtMte2ToVX_);
            SetFlag<HardEvent::MTE2_S>(evtXGramToS_);
            FinishTask(lastBuf, dPrev);
        }
        WaitFlag<HardEvent::V_MTE2>(evtVtoMte2Raw_);
        WaitFlag<HardEvent::V_MTE2>(evtVtoMte2X_);
        WaitMte3Events();
        ReleaseEvents();
    }

    __aicore__ inline void WaitMte3Events()
    {
        WaitFlag<HardEvent::MTE3_V>(evtMte3ToV_);
        WaitFlag<HardEvent::MTE3_V>(evtWsMte3ToV_);
        WaitFlag<HardEvent::MTE3_V>(evtAWork_[0]);
    }

    __aicore__ inline void ReleaseEvents()
    {
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(evtMte2ToVRaw_);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(evtMte2ToVX_);
        GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE3>(evtVtoMte3_);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_V>(evtMte3ToV_);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_V>(evtWsMte3ToV_);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_V>(evtAWork_[0]);
        GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(evtVtoMte2Raw_);
        GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(evtVtoMte2X_);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_S>(evtXGramToS_);
    }

    __aicore__ inline void FinishTask(uint32_t buf, const CubeTaskDesc& d)
    {
        const uint32_t C = static_cast<uint32_t>(d.seqLen);
        WaitFlag<HardEvent::MTE2_V>(evtMte2ToVX_);
        if (C == 0) {
            WaitFlag<HardEvent::MTE2_S>(evtXGramToS_);
            WaitFlag<HardEvent::MTE3_V>(evtMte3ToV_);
            SetFlag<HardEvent::MTE3_V>(evtMte3ToV_);
            SetFlag<HardEvent::V_MTE2>(evtVtoMte2X_);
            return;
        }
        // ---- scalar coefficients (gamma/beta extracted from raw inputs in PreprocessV)
        const uint32_t base = subIdx_ * CUBE_ROWS;
        if (C == 4) {
            const float g0 = gammaA_[buf][0];
            const float g1 = gammaA_[buf][1];
            const float g2 = gammaA_[buf][2];
            const float g3 = gammaA_[buf][3];
            const float b0 = betaA_[buf][0];
            const float b1 = betaA_[buf][1];
            const float b2 = betaA_[buf][2];
            const float b3 = betaA_[buf][3];
            const float p0 = g0;
            const float p1 = p0 * g1;
            const float p2 = p1 * g2;
            const float p3 = p2 * g3;
            const float r10 = g1;
            const float r20 = g2 * g1;
            const float r21 = g2;
            const float r30 = g3 * g2 * g1;
            const float r31 = g3 * g2;
            const float r32 = g3;
            Muls(yUb_[0 * CUBE_ROWS], vF32Ub_[buf][0 * CUBE_ROWS], b0, CUBE_ROWS);
            Muls(yUb_[1 * CUBE_ROWS], vF32Ub_[buf][1 * CUBE_ROWS], b1, CUBE_ROWS);
            Muls(yUb_[2 * CUBE_ROWS], vF32Ub_[buf][2 * CUBE_ROWS], b2, CUBE_ROWS);
            Muls(yUb_[3 * CUBE_ROWS], vF32Ub_[buf][3 * CUBE_ROWS], b3, CUBE_ROWS);
            WaitFlag<HardEvent::MTE2_S>(evtXGramToS_);
            Axpy<float, float>(yUb_[0 * CUBE_ROWS], xUb_[0 * CUBE_DIM + base], -b0 * p0, CUBE_ROWS);
            Axpy<float, float>(yUb_[1 * CUBE_ROWS], xUb_[1 * CUBE_DIM + base], -b1 * p1, CUBE_ROWS);
            Axpy<float, float>(yUb_[2 * CUBE_ROWS], xUb_[2 * CUBE_DIM + base], -b2 * p2, CUBE_ROWS);
            Axpy<float, float>(yUb_[3 * CUBE_ROWS], xUb_[3 * CUBE_DIM + base], -b3 * p3, CUBE_ROWS);
            const float k01 = gramUb_.GetValue(0 * 16 + 1);
            const float k02 = gramUb_.GetValue(0 * 16 + 2);
            const float k03 = gramUb_.GetValue(0 * 16 + 3);
            const float k12 = gramUb_.GetValue(1 * 16 + 2);
            const float k13 = gramUb_.GetValue(1 * 16 + 3);
            const float k23 = gramUb_.GetValue(2 * 16 + 3);
            const float sc = scale_;
            const float q00 = gramUb_.GetValue(0 * 16 + 8) * sc;
            const float q01 = gramUb_.GetValue(0 * 16 + 9) * sc;
            const float q11 = gramUb_.GetValue(1 * 16 + 9) * sc;
            const float q02 = gramUb_.GetValue(0 * 16 + 10) * sc;
            const float q12 = gramUb_.GetValue(1 * 16 + 10) * sc;
            const float q22 = gramUb_.GetValue(2 * 16 + 10) * sc;
            const float q03 = gramUb_.GetValue(0 * 16 + 11) * sc;
            const float q13 = gramUb_.GetValue(1 * 16 + 11) * sc;
            const float q23 = gramUb_.GetValue(2 * 16 + 11) * sc;
            const float q33 = gramUb_.GetValue(3 * 16 + 11) * sc;
            Axpy<float, float>(yUb_[1 * CUBE_ROWS], yUb_[0 * CUBE_ROWS], -b1 * r10 * k01, CUBE_ROWS);
            Axpy<float, float>(yUb_[2 * CUBE_ROWS], yUb_[0 * CUBE_ROWS], -b2 * r20 * k02, CUBE_ROWS);
            Axpy<float, float>(yUb_[2 * CUBE_ROWS], yUb_[1 * CUBE_ROWS], -b2 * r21 * k12, CUBE_ROWS);
            Axpy<float, float>(yUb_[3 * CUBE_ROWS], yUb_[0 * CUBE_ROWS], -b3 * r30 * k03, CUBE_ROWS);
            Axpy<float, float>(yUb_[3 * CUBE_ROWS], yUb_[1 * CUBE_ROWS], -b3 * r31 * k13, CUBE_ROWS);
            Axpy<float, float>(yUb_[3 * CUBE_ROWS], yUb_[2 * CUBE_ROWS], -b3 * r32 * k23, CUBE_ROWS);
            const float p0s = p0 * sc;
            const float p1s = p1 * sc;
            const float p2s = p2 * sc;
            const float p3s = p3 * sc;
            Muls(vF32Ub_[buf][0 * CUBE_ROWS], xUb_[8 * CUBE_DIM + base], p0s, CUBE_ROWS);
            Muls(vF32Ub_[buf][1 * CUBE_ROWS], xUb_[9 * CUBE_DIM + base], p1s, CUBE_ROWS);
            Muls(vF32Ub_[buf][2 * CUBE_ROWS], xUb_[10 * CUBE_DIM + base], p2s, CUBE_ROWS);
            Muls(vF32Ub_[buf][3 * CUBE_ROWS], xUb_[11 * CUBE_DIM + base], p3s, CUBE_ROWS);
            Axpy<float, float>(vF32Ub_[buf][0 * CUBE_ROWS], yUb_[0 * CUBE_ROWS], q00, CUBE_ROWS);
            Axpy<float, float>(vF32Ub_[buf][1 * CUBE_ROWS], yUb_[0 * CUBE_ROWS], r10 * q01, CUBE_ROWS);
            Axpy<float, float>(vF32Ub_[buf][1 * CUBE_ROWS], yUb_[1 * CUBE_ROWS], q11, CUBE_ROWS);
            Axpy<float, float>(vF32Ub_[buf][2 * CUBE_ROWS], yUb_[0 * CUBE_ROWS], r20 * q02, CUBE_ROWS);
            Axpy<float, float>(vF32Ub_[buf][2 * CUBE_ROWS], yUb_[1 * CUBE_ROWS], r21 * q12, CUBE_ROWS);
            Axpy<float, float>(vF32Ub_[buf][2 * CUBE_ROWS], yUb_[2 * CUBE_ROWS], q22, CUBE_ROWS);
            Axpy<float, float>(vF32Ub_[buf][3 * CUBE_ROWS], yUb_[0 * CUBE_ROWS], r30 * q03, CUBE_ROWS);
            Axpy<float, float>(vF32Ub_[buf][3 * CUBE_ROWS], yUb_[1 * CUBE_ROWS], r31 * q13, CUBE_ROWS);
            Axpy<float, float>(vF32Ub_[buf][3 * CUBE_ROWS], yUb_[2 * CUBE_ROWS], r32 * q23, CUBE_ROWS);
            Axpy<float, float>(vF32Ub_[buf][3 * CUBE_ROWS], yUb_[3 * CUBE_ROWS], q33, CUBE_ROWS);
        } else {
            float gammaA[MAX_MTP];
            float betaA[MAX_MTP];
            float ratio[MAX_MTP][MAX_MTP];
            float pCum[MAX_MTP];
            for (uint32_t t = 0; t < C; ++t) {
                gammaA[t] = gammaA_[buf][t];
                betaA[t] = betaA_[buf][t];
            }
            pCum[0] = gammaA[0];
            for (uint32_t t = 1; t < C; ++t) {
                pCum[t] = pCum[t - 1] * gammaA[t];
            }
            for (uint32_t t = 0; t < C; ++t) {
                ratio[t][t] = 1.0f;
                for (int32_t s = static_cast<int32_t>(t) - 1; s >= 0; --s) {
                    ratio[t][s] = ratio[t][s + 1] * gammaA[s + 1];
                }
            }
            for (uint32_t t = 0; t < C; ++t) {
                Muls(yUb_[t * CUBE_ROWS], vF32Ub_[buf][t * CUBE_ROWS], betaA[t], CUBE_ROWS);
            }
            WaitFlag<HardEvent::MTE2_S>(evtXGramToS_);
            for (uint32_t t = 0; t < C; ++t) {
                const float coef = -betaA[t] * pCum[t];
                Axpy<float, float>(yUb_[t * CUBE_ROWS], xUb_[t * CUBE_DIM + base], coef, CUBE_ROWS);
            }
            for (uint32_t t = 0; t < C; ++t) {
                for (uint32_t s = 0; s < t; ++s) {
                    const float gkk = gramUb_.GetValue(s * 16 + t);
                    const float coef = -betaA[t] * ratio[t][s] * gkk;
                    Axpy<float, float>(yUb_[t * CUBE_ROWS], yUb_[s * CUBE_ROWS], coef, CUBE_ROWS);
                }
                if (t + 1 < C) {
                }
            }
            for (uint32_t t = 0; t < C; ++t) {
                Muls(vF32Ub_[buf][t * CUBE_ROWS], xUb_[(8 + t) * CUBE_DIM + base], pCum[t] * scale_, CUBE_ROWS);
            }
            for (uint32_t t = 0; t < C; ++t) {
                for (uint32_t s = 0; s <= t; ++s) {
                    const float gkq = gramUb_.GetValue(s * 16 + 8 + t);
                    const float coef = ratio[t][s] * gkq * scale_;
                    Axpy<float, float>(vF32Ub_[buf][t * CUBE_ROWS], yUb_[s * CUBE_ROWS], coef, CUBE_ROWS);
                }
            }
        }
        SetFlag<HardEvent::V_MTE2>(evtVtoMte2X_);
        // wait previous task's output MTE3, then cast out & prepare state loop
        WaitFlag<HardEvent::MTE3_V>(evtMte3ToV_);
        Cast(outBf16Ub_, vF32Ub_[buf], RoundMode::CAST_RINT, C * CUBE_ROWS);

        // ---- per-token state update + write state/out
        WriteTokens(buf, d, C);
    }

    __aicore__ inline void WriteTokens(uint32_t buf, const CubeTaskDesc& d, uint32_t C)
    {
        if constexpr (std::is_same_v<stateType, float>) {
            float pCumArr[MAX_MTP];
            pCumArr[0] = gammaA_[buf][0];
            bool useUnscaled = true;
            if (pCumArr[0] < 1.0e-15f || pCumArr[0] > 1.0e15f) {
                useUnscaled = false;
            }
            for (uint32_t t = 1; t < C; ++t) {
                pCumArr[t] = pCumArr[t - 1] * gammaA_[buf][t];
                if (pCumArr[t] < 1.0e-15f || pCumArr[t] > 1.0e15f) {
                    useUnscaled = false;
                }
            }
            WaitFlag<HardEvent::MTE3_V>(evtAWork_[0]);
            if (useUnscaled) {
                for (uint32_t t = 0; t < C; ++t) {
                    const float invPt = 1.0f / pCumArr[t];
                    Muls(kF32Ub_[buf][t * CUBE_DIM], kF32Ub_[buf][t * CUBE_DIM], invPt, CUBE_DIM);
                    Brcb(broadUb_, yUb_[t * CUBE_ROWS], static_cast<uint8_t>(CUBE_ROWS / 8), BrcbRepeatParams(1, 8));
                    MulAddDst(stateInUb_[buf], kF32Ub_[buf][t * CUBE_DIM], broadUb_, 64, CUBE_ROWS,
                              {1, 1, 0, 16, 0, 1});
                    MulAddDst(stateInUb_[buf][64], kF32Ub_[buf][t * CUBE_DIM + 64], broadUb_, 64, CUBE_ROWS,
                              {1, 1, 0, 16, 0, 1});
                    if (t > 0) {
                        WaitFlag<HardEvent::MTE3_V>(evtAWork_[0]);
                    }
                    Muls(stateOutUb_, stateInUb_[buf], pCumArr[t], CUBE_ROWS * CUBE_DIM);
                    SetFlag<HardEvent::V_MTE3>(evtVtoMte3_);
                    WaitFlag<HardEvent::V_MTE3>(evtVtoMte3_);
                    const uint64_t stateOutOff = d.stateOutSlots[t] * stateStride0_ +
                                                 static_cast<uint64_t>(d.head) * stateStride1_ + d.rowBase * CUBE_DIM;
                    DataCopyParams stOutParams{1, static_cast<uint16_t>(CUBE_ROWS * CUBE_DIM * sizeof(stateType)), 0,
                                               0};
                    DataCopyPad(finalStateGm_[stateOutOff], stateOutUb_, stOutParams);
                    SetFlag<HardEvent::MTE3_V>(evtAWork_[0]);
                }
            } else {
                for (uint32_t t = 0; t < C; ++t) {
                    const float gt = gammaA_[buf][t];
                    if (gt != 1.0f) {
                        Muls(stateInUb_[buf], stateInUb_[buf], gt, CUBE_ROWS * CUBE_DIM);
                    }
                    Brcb(broadUb_, yUb_[t * CUBE_ROWS], static_cast<uint8_t>(CUBE_ROWS / 8), BrcbRepeatParams(1, 8));
                    MulAddDst(stateInUb_[buf], kF32Ub_[buf][t * CUBE_DIM], broadUb_, 64, CUBE_ROWS,
                              {1, 1, 0, 16, 0, 1});
                    MulAddDst(stateInUb_[buf][64], kF32Ub_[buf][t * CUBE_DIM + 64], broadUb_, 64, CUBE_ROWS,
                              {1, 1, 0, 16, 0, 1});
                    if (t > 0) {
                        WaitFlag<HardEvent::MTE3_V>(evtAWork_[0]);
                    }
                    DataCopy(stateOutUb_, stateInUb_[buf], CUBE_ROWS * CUBE_DIM);
                    SetFlag<HardEvent::V_MTE3>(evtVtoMte3_);
                    WaitFlag<HardEvent::V_MTE3>(evtVtoMte3_);
                    const uint64_t stateOutOff = d.stateOutSlots[t] * stateStride0_ +
                                                 static_cast<uint64_t>(d.head) * stateStride1_ + d.rowBase * CUBE_DIM;
                    DataCopyParams stOutParams{1, static_cast<uint16_t>(CUBE_ROWS * CUBE_DIM * sizeof(stateType)), 0,
                                               0};
                    DataCopyPad(finalStateGm_[stateOutOff], stateOutUb_, stOutParams);
                    SetFlag<HardEvent::MTE3_V>(evtAWork_[0]);
                }
            }
        } else {
            WaitFlag<HardEvent::MTE3_V>(evtAWork_[0]);
            for (uint32_t t = 0; t < C; ++t) {
                const float gt = gammaA_[buf][t];
                if (gt != 1.0f) {
                    Muls(stateInUb_[buf], stateInUb_[buf], gt, CUBE_ROWS * CUBE_DIM);
                }
                Brcb(broadUb_, yUb_[t * CUBE_ROWS], static_cast<uint8_t>(CUBE_ROWS / 8), BrcbRepeatParams(1, 8));
                MulAddDst(stateInUb_[buf], kF32Ub_[buf][t * CUBE_DIM], broadUb_, 64, CUBE_ROWS, {1, 1, 0, 16, 0, 1});
                MulAddDst(stateInUb_[buf][64], kF32Ub_[buf][t * CUBE_DIM + 64], broadUb_, 64, CUBE_ROWS,
                          {1, 1, 0, 16, 0, 1});
                if (t > 0) {
                    WaitFlag<HardEvent::MTE3_V>(evtAWork_[0]);
                }
                Cast(stateOutUb_, stateInUb_[buf], RoundMode::CAST_RINT, CUBE_ROWS * CUBE_DIM);
                SetFlag<HardEvent::V_MTE3>(evtVtoMte3_);
                WaitFlag<HardEvent::V_MTE3>(evtVtoMte3_);
                const uint64_t stateOutOff = d.stateOutSlots[t] * stateStride0_ +
                                             static_cast<uint64_t>(d.head) * stateStride1_ + d.rowBase * CUBE_DIM;
                DataCopyParams stOutParams{1, static_cast<uint16_t>(CUBE_ROWS * CUBE_DIM * sizeof(stateType)), 0, 0};
                DataCopyPad(finalStateGm_[stateOutOff], stateOutUb_, stOutParams);
                SetFlag<HardEvent::MTE3_V>(evtAWork_[0]);
            }
        }
        const uint64_t attnBase = (static_cast<uint64_t>(d.seq0) * NV_ + d.head) * realV_ + d.rowBase;
        DataCopyExtParams attnParams{static_cast<uint16_t>(C), static_cast<uint32_t>(CUBE_ROWS * sizeof(outType)), 0,
                                     static_cast<uint32_t>((NV_ * realV_ - CUBE_ROWS) * sizeof(outType)), 0};
        DataCopyPad(attnOutGm_[attnBase], outBf16Ub_, attnParams);
        SetFlag<HardEvent::MTE3_V>(evtMte3ToV_);
    }

private:
    const RecurrentGatedDeltaRuleTilingData* tiling_ = nullptr;
    GM_ADDR wsUser_ = nullptr;
    TPipe* pipe_ = nullptr;
    GlobalTensor<inType> queryGm_;
    GlobalTensor<inType> keyGm_;
    GlobalTensor<inType> valueGm_;
    GlobalTensor<float> gamaGm_;
    GlobalTensor<inType> betaGm_;
    GlobalTensor<stateType> initStateGm_;
    GlobalTensor<int32_t> cuSeqlensGm_;
    GlobalTensor<int32_t> ssmStateIndicesGm_;
    GlobalTensor<int32_t> numAcceptedTokensGm_;
    GlobalTensor<stateType> finalStateGm_;
    GlobalTensor<outType> attnOutGm_;
    GlobalTensor<half> wsS0_;
    GlobalTensor<half> wsKQ_;
    GlobalTensor<float> wsX_;
    GlobalTensor<float> wsGram_;
    TBuf<TPosition::VECCALC> ubBuf_;
    LocalTensor<float> stateInUb_[2];
    LocalTensor<float> kF32Ub_[2];
    LocalTensor<float> qF32Ub_;
    LocalTensor<float> vF32Ub_[2];
    LocalTensor<float> xUb_;
    LocalTensor<float> gramUb_;
    LocalTensor<float> yUb_;
    LocalTensor<float> broadUb_;
    LocalTensor<half> stateHalfUb_;
    LocalTensor<half> kqHalfUb_;
    LocalTensor<inType> qRawUb_;
    LocalTensor<inType> kRawUb_;
    LocalTensor<inType> vRawUb_;
    LocalTensor<outType> outBf16Ub_;
    LocalTensor<stateType> stateRawUb_;
    LocalTensor<stateType> stateOutUb_;
    CubeMT xMT_;
    CubeMT gMT_;
    uint32_t offStateIn_[2] = {0, 0};
    uint32_t offKF32_[2] = {0, 0};
    uint32_t offQF32_ = 0;
    uint32_t offVF32_[2] = {0, 0};
    uint32_t offX_ = 0;
    uint32_t offGram_ = 0;
    uint32_t offY_ = 0;
    uint32_t offBroad_ = 0;
    uint32_t offStateHalf_ = 0;
    uint32_t offKQHalf_ = 0;
    uint32_t offQRaw_ = 0;
    uint32_t offKRaw_ = 0;
    uint32_t offVRaw_ = 0;
    uint32_t offOutBf16_ = 0;
    uint32_t offStateRaw_ = 0;
    uint32_t offStateOut_ = 0;
    TEventID evtMte2ToVRaw_ = 0;
    TEventID evtMte2ToVX_ = 0;
    TEventID evtVtoMte3_ = 0;
    TEventID evtMte3ToV_ = 0;
    TEventID evtWsMte3ToV_ = 0;
    TEventID evtAWork_[2] = {0, 0};
    TEventID evtVtoMte2Raw_ = 0;
    TEventID evtVtoMte2X_ = 0;
    TEventID evtXGramToS_ = 0;
    bool initialized_ = false;
    uint32_t B_ = 0;
    uint32_t T_ = 0;
    uint32_t NK_ = 0;
    uint32_t NV_ = 0;
    uint32_t realK_ = 0;
    uint32_t realV_ = 0;
    uint32_t vStep_ = 0;
    uint32_t nChunks_ = 0;
    uint64_t stateStride0_ = 0;
    uint64_t stateStride1_ = 0;
    uint32_t cubeGroupNum_ = 0;
    float scale_ = 0.0f;
    bool hasAcceptedTokens_ = false;
    bool hasGama_ = false;
    uint64_t groupIdx_ = 0;
    uint32_t subIdx_ = 0;
    uint64_t tStart_ = 0;
    uint64_t tEnd_ = 0;
    // sequential batch cursor for descriptor building
    uint64_t prepBatch_ = static_cast<uint64_t>(-1);
    int32_t prepSeq0_ = 0;
    int32_t prepSeqLen_ = 0;
    uint64_t prepStateSlot_ = 0;
    uint64_t prepOutSlots_[MAX_MTP];
    float gammaA_[2][MAX_MTP];
    float betaA_[2][MAX_MTP];
    uint32_t lastKqC_ = 0;
};
} // namespace RecurrentGatedDeltaRule

#endif // RECURRENT_GATED_DELTA_RULE_ARCH22_CUBE_H
