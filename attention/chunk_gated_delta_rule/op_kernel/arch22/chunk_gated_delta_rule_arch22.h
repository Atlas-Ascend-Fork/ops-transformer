/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
  */

/*!
 * \file chunk_gated_delta_rule_arch22.h
 * \brief
 */
#ifndef CHUNK_GATED_DELTA_RULE_ARCH22_H
#define CHUNK_GATED_DELTA_RULE_ARCH22_H

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../chunk_gated_delta_rule_tiling_data.h"
#include "chunk_gated_delta_rule_stage1_arch22.h"
#include "chunk_gated_delta_rule_stage2_arch22.h"
#include "chunk_gated_delta_rule_stage3_arch22.h"
#include "chunk_gated_delta_rule_utils.h"

namespace ChunkGatedDeltaRule {

using namespace AscendC;

struct CGDRInitParams {
    GM_ADDR query;
    GM_ADDR key;
    GM_ADDR value;
    GM_ADDR beta;
    GM_ADDR initState;
    GM_ADDR seqlens;
    GM_ADDR gOptional;
    GM_ADDR attnOut;
    GM_ADDR finalState;
};

template <typename srcType, typename dstType>
__aicore__ inline void CopyCast(const GlobalTensor<srcType>& src, const GlobalTensor<dstType>& dst, TPipe* pipe,
                                const int64_t totalDataCount, const RoundMode& roundMode)
{
    if ASCEND_IS_AIV {
        int64_t blkNum = GetBlockNum();
        int64_t blkId = GetBlockIdx();
        int64_t dataPerCore = (totalDataCount + blkNum - 1) / blkNum;
        int64_t startPos = dataPerCore * blkId;
        int64_t endPos = startPos + dataPerCore;
        if (startPos >= totalDataCount) {
            return;
        }
        if (endPos > totalDataCount) {
            endPos = totalDataCount;
        }
        TQue<QuePosition::VECIN, TQUE_DEPTH_TWO> inQueue;
        TQue<QuePosition::VECOUT, TQUE_DEPTH_TWO> outQueue;
        pipe->InitBuffer(inQueue, BUFFER_NUM_TWO, TILE_LEN * sizeof(srcType));  // use 2 buffer
        pipe->InitBuffer(outQueue, BUFFER_NUM_TWO, TILE_LEN * sizeof(dstType)); // use 2 buffer
        for (int64_t i = startPos; i < endPos; i += TILE_LEN) {
            uint32_t blockLen = i + TILE_LEN > endPos ? endPos - i : TILE_LEN;
            // copy in
            DataCopyExtParams inParams{1, static_cast<uint32_t>(blockLen * sizeof(srcType)), 0, 0, 0};
            DataCopyPadExtParams<srcType> inPadParams{false, 0, 0, 0};
            auto inLocal = inQueue.AllocTensor<srcType>();
            DataCopyPad(inLocal, src[i], inParams, inPadParams);
            inQueue.EnQue(inLocal);
            // cast
            auto stateIn = inQueue.DeQue<srcType>();
            auto stateOut = outQueue.AllocTensor<dstType>();
            Cast(stateOut, stateIn, roundMode, blockLen);
            outQueue.EnQue(stateOut);
            inQueue.FreeTensor(stateIn);
            // copy out
            auto outLocal = outQueue.DeQue<dstType>();
            DataCopyExtParams outParams{1, static_cast<uint32_t>(blockLen * sizeof(dstType)), 0, 0, 0};
            DataCopyPad(dst[i], outLocal, outParams);
            outQueue.FreeTensor(outLocal);
        }
        PipeBarrier<PIPE_V>();
    }
}

template <typename lowType, typename highType, typename stateType = lowType>
class CGDR {
public:
    static constexpr bool kStateIsFp32 = std::is_same_v<stateType, float>;

    __aicore__ inline CGDR(TPipe* pipe, const ChunkGatedDeltaRuleTilingData* tilingData)
        : stageOneOp_(stage1MT_)
    {
        pipe_ = pipe;
        tiling_ = tilingData;
    };

    __aicore__ inline void InitMatmul()
    {
        if ASCEND_IS_AIC {
            // 使用 tiling 中的 matmul tiling 数据初始化
            stage1MT_.Init(&tiling_->matmulTilingFp32, pipe_);
            stage2MT_.Init(&tiling_->matmulTilingFp32, pipe_);
            stage3MT_.Init(&tiling_->matmulTilingFp32, pipe_);
            if constexpr (kStateIsFp32) {
                stage2MTFp32_.Init(&tiling_->matmulTilingFp32C, pipe_);
            }
        }
    }

    __aicore__ inline void InitMask()
    {
        // 所有 AIV 共用第一份 mask（块内地址 0），只需一个 AIV 生成一次，初始 SyncAll 保证可见
        if ASCEND_IS_AIV {
            if (GetBlockIdx() == 0) {
                const uint32_t c = static_cast<uint32_t>(tiling_->chunkSize);
                // 行列下标用 2 的幂移位拆分；chunkSize 目前固定为 64，这里按 c 推导移位量，
                // 非 2 的幂时退回标量掩码生成，避免依赖写死的 6。
                uint32_t cShift = 0;
                uint32_t cTmp = c;
                while (cTmp > 1 && (cTmp & 1U) == 0U) {
                    cTmp >>= 1;
                    ++cShift;
                }
                const bool vectorMask = ((1U << cShift) == c);
                const uint32_t cBlockSize = c * c;
                pipe_->InitBuffer(tmpBuff_, 2 * cBlockSize * sizeof(float));
                LocalTensor<float> strictMask = tmpBuff_.GetWithOffset<float>(cBlockSize, 0);
                LocalTensor<float> inclMask = tmpBuff_.GetWithOffset<float>(cBlockSize, cBlockSize * sizeof(float));
                if (vectorMask) {
                    // 用行列下标差值向量生成下三角掩码：diff = col - row
                    LocalTensor<int32_t> diff = inclMask.ReinterpretCast<int32_t>();
                    LocalTensor<int32_t> rowIdx = strictMask.ReinterpretCast<int32_t>();
                    CreateVecIndex<int32_t>(diff, static_cast<int32_t>(0), cBlockSize);
                    PipeBarrier<PIPE_V>();
                    ShiftRight<int32_t, int32_t>(rowIdx, diff, static_cast<int32_t>(cShift), cBlockSize);
                    PipeBarrier<PIPE_V>();
                    ShiftLeft<int32_t, int32_t>(rowIdx, rowIdx, static_cast<int32_t>(cShift), cBlockSize);
                    PipeBarrier<PIPE_V>();
                    Sub(diff, diff, rowIdx, cBlockSize); // col
                    PipeBarrier<PIPE_V>();
                    ShiftRight<int32_t, int32_t>(rowIdx, rowIdx, static_cast<int32_t>(cShift), cBlockSize);
                    PipeBarrier<PIPE_V>();
                    Sub(diff, diff, rowIdx, cBlockSize); // col - row
                    PipeBarrier<PIPE_V>();
                    Cast(strictMask, diff, RoundMode::CAST_NONE, cBlockSize);
                    PipeBarrier<PIPE_V>();
                    // strict: 1 if diff < 0 else 0 = -max(min(diff, 0), -1)
                    Mins(strictMask, strictMask, static_cast<float>(0.0f), cBlockSize);
                    PipeBarrier<PIPE_V>();
                    Maxs(strictMask, strictMask, static_cast<float>(-1.0f), cBlockSize);
                    PipeBarrier<PIPE_V>();
                    Muls(strictMask, strictMask, static_cast<float>(-1.0f), cBlockSize);
                    PipeBarrier<PIPE_V>();
                    // incl = strict + (diff == 0)
                    Cast(inclMask, diff, RoundMode::CAST_NONE, cBlockSize);
                    PipeBarrier<PIPE_V>();
                    Abs(inclMask, inclMask, cBlockSize);
                    PipeBarrier<PIPE_V>();
                    Mins(inclMask, inclMask, static_cast<float>(1.0f), cBlockSize);
                    PipeBarrier<PIPE_V>();
                    Muls(inclMask, inclMask, static_cast<float>(-1.0f), cBlockSize);
                    PipeBarrier<PIPE_V>();
                    Adds(inclMask, inclMask, static_cast<float>(1.0f), cBlockSize);
                    PipeBarrier<PIPE_V>();
                    Add(inclMask, inclMask, strictMask, cBlockSize);
                    PipeBarrier<PIPE_V>();
                } else {
                    for (uint32_t row = 0; row < c; ++row) {
                        for (uint32_t col = 0; col < c; ++col) {
                            strictMask.SetValue(row * c + col, col < row ? 1.0f : 0.0f);
                            inclMask.SetValue(row * c + col, col <= row ? 1.0f : 0.0f);
                        }
                    }
                }
                if (vectorMask) {
                    int32_t eventID = static_cast<int32_t>(pipe_->FetchEventID(HardEvent::V_MTE3));
                    SetFlag<HardEvent::V_MTE3>(eventID);
                    WaitFlag<HardEvent::V_MTE3>(eventID);
                } else {
                    int32_t eventID = static_cast<int32_t>(pipe_->FetchEventID(HardEvent::S_MTE3));
                    SetFlag<HardEvent::S_MTE3>(eventID);
                    WaitFlag<HardEvent::S_MTE3>(eventID);
                }
                DataCopyExtParams copyParams{static_cast<uint16_t>(1),
                                             static_cast<uint32_t>(cBlockSize * sizeof(float)), 0, 0, 0};
                DataCopyPad(stageOneMask_[0], strictMask, copyParams);
                DataCopyPad(stageThreeMask_[0], inclMask, copyParams);
                int32_t eventID = static_cast<int32_t>(pipe_->FetchEventID(HardEvent::MTE3_S));
                SetFlag<HardEvent::MTE3_S>(eventID);
                WaitFlag<HardEvent::MTE3_S>(eventID);
                pipe_->Reset();
            }
        }
    }

    __aicore__ inline void Init(const CGDRInitParams& initParams, GM_ADDR user)
    {
        uint64_t dataSize = tiling_->t * tiling_->nk * tiling_->dk;
        query_.SetGlobalBuffer(reinterpret_cast<__gm__ lowType*>(initParams.query), dataSize);
        key_.SetGlobalBuffer(reinterpret_cast<__gm__ lowType*>(initParams.key), dataSize);

        dataSize = tiling_->t * tiling_->nv * tiling_->dv;
        value_.SetGlobalBuffer(reinterpret_cast<__gm__ lowType*>(initParams.value), dataSize);
        out_.SetGlobalBuffer(reinterpret_cast<__gm__ lowType*>(initParams.attnOut), dataSize);

        dataSize = tiling_->t * tiling_->nv;
        beta_.SetGlobalBuffer(reinterpret_cast<__gm__ lowType*>(initParams.beta), dataSize);
        if (initParams.gOptional != nullptr) {
            g_.SetGlobalBuffer(reinterpret_cast<__gm__ highType*>(initParams.gOptional), dataSize);
            gFlag_ = true;
        }

        dataSize = tiling_->b * tiling_->nv * tiling_->dv * tiling_->dk;
        initState_.SetGlobalBuffer(reinterpret_cast<__gm__ stateType*>(initParams.initState), dataSize);
        finalState_.SetGlobalBuffer(reinterpret_cast<__gm__ stateType*>(initParams.finalState), dataSize);

        actualSeqLens_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(initParams.seqlens), tiling_->b);

        uint64_t offset = 0;
        gCum_.SetGlobalBuffer(reinterpret_cast<__gm__ highType*>(user + offset));
        offset += sizeof(highType) * tiling_->nv * tiling_->maxGroupLength;

        kCumDecay_.SetGlobalBuffer(reinterpret_cast<__gm__ lowType*>(user + offset));
        offset += sizeof(lowType) * tiling_->nv * tiling_->maxGroupLength * tiling_->dk;

        vInner_.SetGlobalBuffer(reinterpret_cast<__gm__ lowType*>(user + offset));
        offset += sizeof(lowType) * tiling_->nv * tiling_->maxGroupLength * tiling_->dv;

        qPrime_.SetGlobalBuffer(reinterpret_cast<__gm__ lowType*>(user + offset));
        offset += sizeof(lowType) * tiling_->nv * tiling_->maxGroupLength * tiling_->dk;

        attnInter_.SetGlobalBuffer(reinterpret_cast<__gm__ lowType*>(user + offset));
        // arch22 不再使用 attnInter_ 工作区；复用它存放本 chunk group 的转置 g/beta：
        //   betaTrans: (Nv, Sp) bf16 位于起始处，gTrans: (Nv, Sp) fp32 紧随其后。
        // 需要 sizeof(lowType)*Nv*Sp*Dv >= (sizeof(lowType)+sizeof(highType))*Nv*Sp，即 Dv >= 3 时始终成立。
        gbTransOk_ = (tiling_->dv >= 3);
        tPad_ = (tiling_->t + tiling_->chunkSize - 1) / tiling_->chunkSize * tiling_->chunkSize;
        const int64_t attnBytes =
            static_cast<int64_t>(sizeof(lowType)) * tiling_->nv * tiling_->maxGroupLength * tiling_->dv;
        const int64_t fullGBBytes = static_cast<int64_t>(sizeof(lowType) + sizeof(highType)) * tiling_->nv * tPad_;
        fullGBFit_ = (tiling_->b == 1) && gbTransOk_ && (fullGBBytes <= attnBytes);
        // 仅当 stage2 所用核数不超过总核数一半时才启用流水线（profile 场景 Nv=6 < 20/24），
        // 避免 Nv 接近核数时 stage1 可用核过少导致性能回退。
        pipelineMode_ = fullGBFit_ && (tiling_->nv >= 1) && (tiling_->nv * 2 <= tiling_->aiCoreNum);
        const int64_t qkBytes = static_cast<int64_t>(2 * sizeof(lowType)) * tiling_->nk * tPad_ * tiling_->dk;
        qkTransOk_ =
            pipelineMode_ && gFlag_ && (tiling_->dk >= 2 * tiling_->chunkSize) && (qkBytes <= 16LL * 1024 * 1024);
        if (gbTransOk_) {
            betaTrans_.SetGlobalBuffer(reinterpret_cast<__gm__ lowType*>(user + offset),
                                       tiling_->nv * tiling_->maxGroupLength);
            gTrans_.SetGlobalBuffer(reinterpret_cast<__gm__ highType*>(
                                        user + offset + sizeof(lowType) * tiling_->nv * tiling_->maxGroupLength),
                                    tiling_->nv * tiling_->maxGroupLength);
        }
        if (fullGBFit_) {
            betaFull_.SetGlobalBuffer(reinterpret_cast<__gm__ lowType*>(user + offset), tiling_->nv * tPad_);
            gFull_.SetGlobalBuffer(
                reinterpret_cast<__gm__ highType*>(user + offset + sizeof(lowType) * tiling_->nv * tPad_),
                tiling_->nv * tPad_);
        }
        offset += sizeof(lowType) * tiling_->nv * tiling_->maxGroupLength * tiling_->dv;

        kg_.SetGlobalBuffer(reinterpret_cast<__gm__ lowType*>(user + offset));
        offset += sizeof(lowType) * tiling_->nv * tiling_->maxGroupLength * tiling_->dk;

        qkt_.SetGlobalBuffer(reinterpret_cast<__gm__ lowType*>(user + offset));
        offset += sizeof(lowType) * tiling_->nv * tiling_->maxGroupLength * tiling_->chunkSize;

        if constexpr (kStateIsFp32) {
            // 双缓冲 curStateBf16，按 chunk 奇偶交替使用，允许 AIV 发布下一块状态与 AIC 当前块 matmul 重叠
            curStateBf16_.SetGlobalBuffer(reinterpret_cast<__gm__ lowType*>(user + offset),
                                          2 * tiling_->nv * tiling_->dv * tiling_->dk);
            offset += 2 * sizeof(lowType) * tiling_->nv * tiling_->dv * tiling_->dk;
        } else {
            highState_.SetGlobalBuffer(reinterpret_cast<__gm__ highType*>(user + offset));
            stateAlt_.SetGlobalBuffer(reinterpret_cast<__gm__ lowType*>(user + offset),
                                      tiling_->nv * tiling_->dv * tiling_->dk);
            offset += sizeof(highType) * tiling_->b * tiling_->nv * tiling_->dv * tiling_->dk;
        }

        stageOneMask_.SetGlobalBuffer(reinterpret_cast<__gm__ highType*>(user + offset));
        offset += sizeof(highType) * tiling_->chunkSize * tiling_->chunkSize * tiling_->aiCoreNum * TASK_RATIO;

        stageThreeMask_.SetGlobalBuffer(reinterpret_cast<__gm__ highType*>(user + offset));
        offset += sizeof(highType) * tiling_->chunkSize * tiling_->chunkSize * tiling_->aiCoreNum * TASK_RATIO;

        // 第二套 stage1 输出缓冲（chunk-group 流水线，host tiling 同步申请）
        gCumAlt_.SetGlobalBuffer(reinterpret_cast<__gm__ highType*>(user + offset));
        offset += sizeof(highType) * tiling_->nv * tiling_->maxGroupLength;

        kCumDecayAlt_.SetGlobalBuffer(reinterpret_cast<__gm__ lowType*>(user + offset));
        offset += sizeof(lowType) * tiling_->nv * tiling_->maxGroupLength * tiling_->dk;

        vInnerAlt_.SetGlobalBuffer(reinterpret_cast<__gm__ lowType*>(user + offset));
        offset += sizeof(lowType) * tiling_->nv * tiling_->maxGroupLength * tiling_->dv;

        qPrimeAlt_.SetGlobalBuffer(reinterpret_cast<__gm__ lowType*>(user + offset));
        offset += sizeof(lowType) * tiling_->nv * tiling_->maxGroupLength * tiling_->dk;

        kgAlt_.SetGlobalBuffer(reinterpret_cast<__gm__ lowType*>(user + offset));
        offset += sizeof(lowType) * tiling_->nv * tiling_->maxGroupLength * tiling_->dk;

        qktAlt_.SetGlobalBuffer(reinterpret_cast<__gm__ lowType*>(user + offset));
        offset += sizeof(lowType) * tiling_->nv * tiling_->maxGroupLength * tiling_->chunkSize;

        if constexpr (kStateIsFp32) {
            // 三缓冲 qkt/vInner：去掉 allCoreStage3 的第二个 SyncAll 后，下一组 stage1 可与上一组 stage3 重叠
            vInnerBis_.SetGlobalBuffer(reinterpret_cast<__gm__ lowType*>(user + offset),
                                       tiling_->nv * tiling_->maxGroupLength * tiling_->dv);
            offset += sizeof(lowType) * tiling_->nv * tiling_->maxGroupLength * tiling_->dv;

            qktBis_.SetGlobalBuffer(reinterpret_cast<__gm__ lowType*>(user + offset),
                                    tiling_->nv * tiling_->maxGroupLength * tiling_->chunkSize);
            offset += sizeof(lowType) * tiling_->nv * tiling_->maxGroupLength * tiling_->chunkSize;
        }

        if (qkTransOk_) {
            // 合并布局：[Nk, 2*Tpad, Dk]，每个 chunk 的 64 行 Q 后紧跟 64 行 K，
            // 使 Q@K^T 与 K@K^T 可合并成一次 [128, Dk] @ [Dk, 64] 矩阵乘
            const uint64_t qkElems = static_cast<uint64_t>(2) * tiling_->nk * tPad_ * tiling_->dk;
            qFull_.SetGlobalBuffer(reinterpret_cast<__gm__ lowType*>(user + offset), qkElems);
            kFull_.SetGlobalBuffer(reinterpret_cast<__gm__ lowType*>(user + offset), qkElems);
            offset += sizeof(lowType) * qkElems;
        }

        stageWsAddr_ = user + offset;

        InitMatmul();
        InitMask();
    }

    __aicore__ inline void Process()
    {
        if (pipelineMode_) {
            int32_t seqLen = actualSeqLens_.GetValue(0);
            if (seqLen > 0) {
                ProcessPipelined(seqLen);
                return;
            }
        }
        // 首组 g/beta 的转置在初始 SyncAll 之前由全部 AIV 完成；后续组在 stage2 的空闲核上预转置。
        if ASCEND_IS_AIV {
            for (int64_t bid = 0; bid < tiling_->b; bid++) {
                int32_t length = actualSeqLens_.GetValue(bid);
                if (length > 0) {
                    ChunkGroup firstCg;
                    firstCg.chunkSize = tiling_->chunkSize;
                    firstCg.startPos = 0;
                    firstCg.length = length > tiling_->maxGroupLength ? tiling_->maxGroupLength : (int64_t)length;
                    PreprocessGBeta(firstCg, static_cast<uint32_t>(GetBlockIdx()),
                                    static_cast<uint32_t>(tiling_->aiCoreNum * TASK_RATIO));
                    break;
                }
            }
        }
        SyncAll<false>();
        int64_t seqStart = 0;
        int64_t seqEnd = 0;
        ChunkGroup cg;
        cg.chunkSize = tiling_->chunkSize;
        const int64_t nvPerCore = (tiling_->nv + tiling_->aiCoreNum - 1) / tiling_->aiCoreNum;
        const int64_t activeStage2CoresRaw = (tiling_->nv + nvPerCore - 1) / nvPerCore;
        const int64_t activeStage2Cores =
            activeStage2CoresRaw > tiling_->aiCoreNum ? tiling_->aiCoreNum : activeStage2CoresRaw;
        const int64_t idleCores = tiling_->aiCoreNum - activeStage2Cores;
        for (int64_t bid = 0; bid < tiling_->b; bid++) {
            int32_t length = actualSeqLens_.GetValue(bid);
            seqStart = seqEnd;
            seqEnd = seqStart + (int64_t)length;
            for (int64_t pos = seqStart; pos < seqEnd; pos += tiling_->maxGroupLength) {
                // set chunk group
                cg.startPos = pos;
                if (pos + tiling_->maxGroupLength > seqEnd) {
                    cg.length = seqEnd - pos;
                } else {
                    cg.length = tiling_->maxGroupLength;
                }
                auto curState = (pos == seqStart) ? initState_[bid * tiling_->nv * tiling_->dv * tiling_->dk] :
                                                    finalState_[bid * tiling_->nv * tiling_->dv * tiling_->dk];
                ChunkGroup nextCg;
                bool hasNext = false;
                if ASCEND_IS_AIV {
                    hasNext = GetNextChunkGroup(bid, pos, seqEnd, nextCg);
                }
                // compute this chunk group
                RunStage1(cg, 0, 0, static_cast<int32_t>(tiling_->aiCoreNum));
                SyncAll<false>();

                RunStage2(cg, curState, finalState_[bid * tiling_->nv * tiling_->dv * tiling_->dk], 0);
                // stage2 只有前 activeStage2Cores 个核工作；其余核的 AIV 提前返回，在此预转置下一组 g/beta
                if ASCEND_IS_AIV {
                    const uint32_t aid = static_cast<uint32_t>(GetBlockIdx());
                    const uint32_t firstIdleAiv = static_cast<uint32_t>(activeStage2Cores * TASK_RATIO);
                    if (hasNext && idleCores > 0 && aid >= firstIdleAiv) {
                        PreprocessGBeta(nextCg, aid - firstIdleAiv, static_cast<uint32_t>(idleCores * TASK_RATIO));
                    }
                }
                SyncAll<false>();

                RunStage3(cg, 0, static_cast<int32_t>(tiling_->aiCoreNum));
                // 若 stage2 占满全部核（无空闲核），则退化为在 stage3 的 AIC 期间由全部 AIV 预转置下一组
                if ASCEND_IS_AIV {
                    if (hasNext && idleCores == 0) {
                        PreprocessGBeta(nextCg, static_cast<uint32_t>(GetBlockIdx()),
                                        static_cast<uint32_t>(tiling_->aiCoreNum * TASK_RATIO));
                    }
                }
                SyncAll<false>();
            }
        }
    }

    __aicore__ inline void PreprocessQKFull(uint32_t actualLen)
    {
        if (!qkTransOk_) {
            return;
        }
        const uint32_t nk = static_cast<uint32_t>(tiling_->nk);
        const uint32_t dk = static_cast<uint32_t>(tiling_->dk);
        const uint32_t dkAligned = (dk + ALIGN_SIZE - 1) / ALIGN_SIZE * ALIGN_SIZE;
        const uint32_t c = static_cast<uint32_t>(tiling_->chunkSize);
        const uint32_t aid = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t numAiv = static_cast<uint32_t>(tiling_->aiCoreNum * TASK_RATIO);
        // 选尽量均衡的 tile 行数：最小化关键核搬运的总行数（优先较大 tile，减少任务开销）
        const uint32_t padRows = static_cast<uint32_t>(tPad_);
        uint32_t tileRows = 256;
        uint64_t bestCost = ~0ULL;
        for (uint32_t cand = 256; cand >= 16; cand -= 16) {
            const uint32_t nTilesCand = (padRows + cand - 1) / cand;
            const uint32_t tasksCand = 2 * nk * nTilesCand;
            const uint32_t maxTasksPerCore = (tasksCand + numAiv - 1) / numAiv;
            const uint64_t cost = static_cast<uint64_t>(maxTasksPerCore) * cand;
            if (cost < bestCost) {
                bestCost = cost;
                tileRows = cand;
            }
        }
        const uint32_t nTiles = static_cast<uint32_t>((tPad_ + tileRows - 1) / tileRows);
        const uint32_t totalTasks = 2 * nk * nTiles;
        if (aid >= totalTasks) {
            return;
        }
        TQue<QuePosition::VECIN, BUFFER_NUM_ONE> inQ;
        TQue<QuePosition::VECOUT, BUFFER_NUM_ONE> outQ;
        const uint32_t bufBytes = tileRows * dkAligned * sizeof(bfloat16_t);
        pipe_->InitBuffer(inQ, BUFFER_NUM_ONE, bufBytes);
        pipe_->InitBuffer(outQ, BUFFER_NUM_ONE, bufBytes);
        for (uint32_t task = aid; task < totalTasks; task += numAiv) {
            const uint32_t tensorIdx = task % 2;
            const uint32_t head = (task / 2) % nk;
            const uint32_t tileIdx = task / (2 * nk);
            const uint32_t r0 = tileIdx * tileRows;
            const uint32_t rows =
                (r0 + tileRows <= static_cast<uint32_t>(tPad_)) ? tileRows : static_cast<uint32_t>(tPad_) - r0;
            uint32_t valid = 0;
            if (actualLen > r0) {
                valid = actualLen - r0 > rows ? rows : actualLen - r0;
            }
            const GlobalTensor<bfloat16_t>& src = (tensorIdx == 0) ? query_ : key_;
            auto inLocal = inQ.AllocTensor<bfloat16_t>();
            if (valid < rows) {
                Duplicate(inLocal, static_cast<bfloat16_t>(0.0f), rows * dkAligned);
                // Duplicate 在 V 流水，DataCopyPad 在 MTE2 流水，需显式同步避免清零与有效行搬运乱序
                const int32_t zeroEvent = static_cast<int32_t>(pipe_->FetchEventID(HardEvent::V_MTE2));
                SetFlag<HardEvent::V_MTE2>(zeroEvent);
                WaitFlag<HardEvent::V_MTE2>(zeroEvent);
            }
            if (valid > 0) {
                uint32_t srcGap = (nk - 1) * dk * sizeof(bfloat16_t);
                DataCopyExtParams inParams{static_cast<uint16_t>(valid), static_cast<uint32_t>(dk * sizeof(bfloat16_t)),
                                           srcGap, 0, 0};
                DataCopyPadExtParams<bfloat16_t> padParams{false, 0, 0, 0};
                DataCopyPad(inLocal, src[(static_cast<uint64_t>(r0) * nk + head) * dk], inParams, padParams);
            }
            inQ.EnQue(inLocal);
            inLocal = inQ.DeQue<bfloat16_t>();
            auto outLocal = outQ.AllocTensor<bfloat16_t>();
            DataCopy(outLocal, inLocal, rows * dkAligned);
            outQ.EnQue(outLocal);
            outLocal = outQ.DeQue<bfloat16_t>();
            uint32_t srcStride = (dkAligned - dk) * sizeof(bfloat16_t) / BLOCK_SIZE;
            // 按 chunk 边界切段写入合并布局（tileRows 不要求是 chunkSize 的倍数）
            uint32_t done = 0;
            while (done < rows) {
                const uint64_t globalRow = static_cast<uint64_t>(r0) + done;
                const uint32_t chunkIdx = static_cast<uint32_t>(globalRow / c);
                const uint32_t rowInChunk = static_cast<uint32_t>(globalRow % c);
                const uint32_t segRows = AscendC::Std::min(rows - done, c - rowInChunk);
                const uint64_t dstRow =
                    static_cast<uint64_t>(head) * 2 * tPad_ + 2 * chunkIdx * c + (tensorIdx == 1 ? c : 0) + rowInChunk;
                if (dkAligned == dk) {
                    // 源块与目的块都按行连续，合并成一次大块搬运
                    DataCopyExtParams segParams{static_cast<uint16_t>(1),
                                                static_cast<uint32_t>(segRows * dk * sizeof(bfloat16_t)), 0, 0, 0};
                    DataCopyPad(qFull_[dstRow * dk], outLocal[done * dkAligned], segParams);
                } else {
                    DataCopyExtParams segParams{static_cast<uint16_t>(segRows),
                                                static_cast<uint32_t>(dk * sizeof(bfloat16_t)), srcStride, 0, 0};
                    DataCopyPad(qFull_[dstRow * dk], outLocal[done * dkAligned], segParams);
                }
                done += segRows;
            }
            outQ.FreeTensor(outLocal);
            if (valid > 0) {
                PipeBarrier<PIPE_V>();
            }
            inQ.FreeTensor(inLocal);
        }
        const int32_t mte3Event = static_cast<int32_t>(pipe_->FetchEventID(HardEvent::MTE3_S));
        SetFlag<HardEvent::MTE3_S>(mte3Event);
        WaitFlag<HardEvent::MTE3_S>(mte3Event);
        pipe_->Reset();
    }

    __aicore__ inline void FillGroup(int64_t g, int64_t seqLen, ChunkGroup& out) const
    {
        out.chunkSize = tiling_->chunkSize;
        out.startPos = g * tiling_->maxGroupLength;
        int64_t rem = seqLen - out.startPos;
        out.length = rem > tiling_->maxGroupLength ? tiling_->maxGroupLength : rem;
    }

    template <typename T>
    __aicore__ inline void TransposeGBetaFullTile(const GlobalTensor<T>& src, GlobalTensor<T>& dst, uint32_t actualLen,
                                                  int64_t tPad, uint32_t pageIdx, uint32_t tileRows, uint32_t nv,
                                                  TQue<QuePosition::VECIN, BUFFER_NUM_ONE>& inQ,
                                                  TQue<QuePosition::VECOUT, BUFFER_NUM_ONE>& outQ,
                                                  const LocalTensor<uint32_t>& offsets)
    {
        const uint32_t r0 = pageIdx * tileRows;
        const uint32_t rows =
            (r0 + tileRows <= static_cast<uint32_t>(tPad)) ? tileRows : static_cast<uint32_t>(tPad) - r0;
        uint32_t valid = 0;
        if (actualLen > r0) {
            valid = actualLen - r0 > rows ? rows : actualLen - r0;
        }
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        auto inLocal = inQ.AllocTensor<T>();
        if (valid > 0) {
            DataCopyExtParams inParams{static_cast<uint16_t>(1), static_cast<uint32_t>(valid * nv * sizeof(T)), 0, 0,
                                       0};
            DataCopyPad(inLocal, src[static_cast<uint64_t>(r0) * nv], inParams, padParams);
            inQ.EnQue(inLocal);
            inLocal = inQ.DeQue<T>();
        }
        auto outAll = outQ.AllocTensor<T>();
        if (valid < rows) {
            Duplicate(outAll, static_cast<T>(0.0f), nv * rows);
            PipeBarrier<PIPE_V>();
        }
        if (valid > 0) {
            for (uint32_t h = 0; h < nv; ++h) {
                Gather(outAll[h * rows], inLocal, offsets, h * static_cast<uint32_t>(sizeof(T)), valid);
            }
            PipeBarrier<PIPE_V>();
        }
        outQ.EnQue(outAll);
        outAll = outQ.DeQue<T>();
        DataCopyExtParams outParams{static_cast<uint16_t>(1), static_cast<uint32_t>(rows * sizeof(T)), 0, 0, 0};
        for (uint32_t h = 0; h < nv; ++h) {
            DataCopyPad(dst[static_cast<uint64_t>(h) * tPad + r0], outAll[h * rows], outParams);
        }
        outQ.FreeTensor(outAll);
        if (valid > 0) {
            PipeBarrier<PIPE_V>();
        }
        inQ.FreeTensor(inLocal);
    }

    __aicore__ inline void PreprocessGBetaFull(uint32_t actualLen)
    {
        if (!fullGBFit_) {
            return;
        }
        const uint32_t nv = static_cast<uint32_t>(tiling_->nv);
        const uint32_t aid = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t numAiv = static_cast<uint32_t>(tiling_->aiCoreNum * TASK_RATIO);
        // tile 行数按 AIV 数均衡：尽量让每个 AIV 只处理一个 tile
        uint32_t tileRows = (nv <= 16) ? 256u : 128u;
        if (nv <= 16) {
            const uint32_t padRows = static_cast<uint32_t>(tPad_);
            const uint32_t target = (padRows + numAiv - 1) / numAiv;
            const uint32_t rounded = ((target + 15) / 16) * 16;
            if (rounded >= 16 && rounded < tileRows) {
                tileRows = rounded;
            }
        }
        const uint32_t nTiles = static_cast<uint32_t>((tPad_ + tileRows - 1) / tileRows);
        if (aid >= nTiles) {
            return;
        }
        TQue<QuePosition::VECIN, BUFFER_NUM_ONE> inQ;
        TQue<QuePosition::VECOUT, BUFFER_NUM_ONE> outQ;
        TBuf<TPosition::VECCALC> offBuf;
        pipe_->InitBuffer(inQ, BUFFER_NUM_ONE, tileRows * nv * sizeof(float));
        pipe_->InitBuffer(outQ, BUFFER_NUM_ONE, tileRows * nv * sizeof(float));
        pipe_->InitBuffer(offBuf, 2 * tileRows * sizeof(uint32_t));
        LocalTensor<uint32_t> gOffsets = offBuf.GetWithOffset<uint32_t>(tileRows, 0);
        LocalTensor<uint32_t> bOffsets = offBuf.GetWithOffset<uint32_t>(tileRows, tileRows * sizeof(uint32_t));
        for (uint32_t i = 0; i < tileRows; ++i) {
            gOffsets.SetValue(i, i * nv * static_cast<uint32_t>(sizeof(float)));
            bOffsets.SetValue(i, i * nv * static_cast<uint32_t>(sizeof(bfloat16_t)));
        }
        const int32_t eventID = static_cast<int32_t>(pipe_->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(eventID);
        WaitFlag<HardEvent::S_V>(eventID);
        for (uint32_t t = aid; t < nTiles; t += numAiv) {
            TransposeGBetaFullTile<bfloat16_t>(beta_, betaFull_, actualLen, tPad_, t, tileRows, nv, inQ, outQ,
                                               bOffsets);
            if (gFlag_) {
                TransposeGBetaFullTile<highType>(g_, gFull_, actualLen, tPad_, t, tileRows, nv, inQ, outQ, gOffsets);
            }
        }
        const int32_t mte3Event = static_cast<int32_t>(pipe_->FetchEventID(HardEvent::MTE3_S));
        SetFlag<HardEvent::MTE3_S>(mte3Event);
        WaitFlag<HardEvent::MTE3_S>(mte3Event);
        pipe_->Reset();
    }

    __aicore__ inline void ProcessPipelined(int32_t seqLen)
    {
        if ASCEND_IS_AIV {
            PreprocessGBetaFull(static_cast<uint32_t>(seqLen));
            if (qkTransOk_) {
                PreprocessQKFull(static_cast<uint32_t>(seqLen));
            }
        }
        SyncAll<false>();
        const int64_t aiCores = tiling_->aiCoreNum;
        const int64_t activeS2 = tiling_->nv;
        const int64_t s1Cores = aiCores - activeS2;
        const int64_t ngroups = (static_cast<int64_t>(seqLen) + tiling_->maxGroupLength - 1) / tiling_->maxGroupLength;
        ChunkGroup firstCg;
        FillGroup(0, seqLen, firstCg);
        RunStage1(firstCg, 0, 0, static_cast<int32_t>(aiCores));
        SyncAll<false>();
        for (int64_t g = 0; g < ngroups; ++g) {
            int64_t physCore = GetBlockIdx();
            if ASCEND_IS_AIV {
                physCore /= AIC_AIV_1_1;
            }
            const int set = static_cast<int>(g & 1);
            if constexpr (kStateIsFp32) {
                // fp32 state 路径：stage3(g-1) 与 stage2(g) 在不同核上重叠；stage1(g+1) 随后在 stage3 核上执行。
                // qkt/vInner 三缓冲保证相邻三组数据互不冲突；每组仅一次 SyncAll。
                const int vSetCur = static_cast<int>(g % 3);
                const int vSetNext = static_cast<int>((g + 1) % 3);
                if (physCore >= activeS2) {
                    if (g > 0) {
                        ChunkGroup prevCg;
                        FillGroup(g - 1, seqLen, prevCg);
                        const int vSetPrev = static_cast<int>((g - 1) % 3);
                        RunStage3(prevCg, static_cast<int>((g - 1) & 1), static_cast<int32_t>(s1Cores), vSetPrev,
                                  activeS2);
                    }
                    if (g + 1 < ngroups) {
                        ChunkGroup nextCg;
                        FillGroup(g + 1, seqLen, nextCg);
                        RunStage1(nextCg, set ^ 1, static_cast<int32_t>(activeS2), static_cast<int32_t>(s1Cores),
                                  vSetNext);
                    }
                } else {
                    ChunkGroup curCg;
                    FillGroup(g, seqLen, curCg);
                    auto curState = (g == 0) ? initState_[0] : finalState_[0];
                    RunStage2(curCg, curState, finalState_[0], set, vSetCur);
                }
                SyncAll<false>();
            } else {
                const int64_t chunkSize = tiling_->chunkSize;
                const int64_t curLen = (g * tiling_->maxGroupLength + tiling_->maxGroupLength <= seqLen) ?
                                           tiling_->maxGroupLength :
                                           (seqLen - g * tiling_->maxGroupLength);
                const int64_t xCur = (curLen + chunkSize - 1) / chunkSize;
                int64_t xNext = 0;
                if (g + 1 < ngroups) {
                    const int64_t nextStart = (g + 1) * tiling_->maxGroupLength;
                    const int64_t nextLen = (nextStart + tiling_->maxGroupLength <= seqLen) ? tiling_->maxGroupLength :
                                                                                              (seqLen - nextStart);
                    xNext = (nextLen + chunkSize - 1) / chunkSize;
                }
                // 估算：若下一组 stage1 较短，先同步再做全核 stage3 更划算
                const int64_t nextTasks = (g + 1 < ngroups) ? activeS2 * xNext : 0;
                const int64_t t1 = ((nextTasks + s1Cores - 1) / s1Cores) * 540;
                const int64_t t2 = xCur * 140;
                const int64_t t3S2 = xCur * 63;
                const int64_t t3All = ((activeS2 * xCur + aiCores - 1) / aiCores) * 63;
                const int64_t durA = (t1 > t2 + t3S2) ? t1 : (t2 + t3S2);
                const int64_t t12 = (t1 > t2) ? t1 : t2;
                const int64_t durB = t12 + t3All + 150;
                const bool allCoreStage3 = (durB < durA);
                if (allCoreStage3) {
                    if (physCore >= activeS2) {
                        if (g + 1 < ngroups) {
                            ChunkGroup nextCg;
                            FillGroup(g + 1, seqLen, nextCg);
                            RunStage1(nextCg, set ^ 1, static_cast<int32_t>(activeS2), static_cast<int32_t>(s1Cores));
                        }
                    } else {
                        ChunkGroup curCg;
                        FillGroup(g, seqLen, curCg);
                        auto curState = (g == 0) ? initState_[0] : finalState_[0];
                        RunStage2(curCg, curState, finalState_[0], set);
                    }
                    SyncAll<false>();
                    ChunkGroup curCg;
                    FillGroup(g, seqLen, curCg);
                    RunStage3(curCg, set, static_cast<int32_t>(aiCores));
                    SyncAll<false>();
                } else {
                    if (physCore >= activeS2) {
                        if (g + 1 < ngroups) {
                            ChunkGroup nextCg;
                            FillGroup(g + 1, seqLen, nextCg);
                            RunStage1(nextCg, set ^ 1, static_cast<int32_t>(activeS2), static_cast<int32_t>(s1Cores));
                        }
                    } else {
                        ChunkGroup curCg;
                        FillGroup(g, seqLen, curCg);
                        auto curState = (g == 0) ? initState_[0] : finalState_[0];
                        RunStage2(curCg, curState, finalState_[0], set);
                        RunStage3(curCg, set, static_cast<int32_t>(activeS2));
                    }
                    SyncAll<false>();
                }
            }
        }
        if constexpr (kStateIsFp32) {
            ChunkGroup lastCg;
            FillGroup(ngroups - 1, seqLen, lastCg);
            RunStage3(lastCg, static_cast<int>((ngroups - 1) & 1), static_cast<int32_t>(aiCores),
                      static_cast<int>((ngroups - 1) % 3), 0);
        }
    }

    __aicore__ inline bool GetNextChunkGroup(int64_t bid, int64_t pos, int64_t seqEnd, ChunkGroup& nextCg)
    {
        bool hasNext = false;
        int64_t nextPos = 0;
        int64_t nextLen = 0;
        if (pos + tiling_->maxGroupLength < seqEnd) {
            hasNext = true;
            nextPos = pos + tiling_->maxGroupLength;
            int64_t rem = seqEnd - nextPos;
            nextLen = rem > tiling_->maxGroupLength ? tiling_->maxGroupLength : rem;
        } else {
            int64_t scanPos = seqEnd;
            for (int64_t nb = bid + 1; nb < tiling_->b; nb++) {
                int32_t nlen = actualSeqLens_.GetValue(nb);
                if (nlen > 0) {
                    hasNext = true;
                    nextPos = scanPos;
                    nextLen = nlen > tiling_->maxGroupLength ? tiling_->maxGroupLength : (int64_t)nlen;
                    break;
                }
            }
        }
        if (hasNext) {
            nextCg.chunkSize = tiling_->chunkSize;
            nextCg.startPos = nextPos;
            nextCg.length = nextLen;
        }
        return hasNext;
    }

    template <typename T>
    __aicore__ inline void TransposeGBetaTile(const GlobalTensor<T>& src, GlobalTensor<T>& dst, const ChunkGroup& cg,
                                              int64_t Sp, uint32_t tileIdx, uint32_t tileRows, uint32_t nv,
                                              TQue<QuePosition::VECIN, BUFFER_NUM_ONE>& inQ,
                                              TQue<QuePosition::VECOUT, BUFFER_NUM_ONE>& outQ,
                                              const LocalTensor<uint32_t>& offsets)
    {
        const uint32_t r0 = tileIdx * tileRows;
        const uint32_t valid =
            static_cast<uint32_t>(cg.length > r0 ? (cg.length - r0 > tileRows ? tileRows : cg.length - r0) : 0);
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        uint64_t srcOffset = static_cast<uint64_t>(cg.startPos + r0) * nv;
        auto inLocal = inQ.AllocTensor<T>();
        if (valid > 0) {
            // 源数据按行连续存放（每行 nv 个元素），整块连续搬入 UB，再用 Gather 按列取各 head
            DataCopyExtParams inParams{static_cast<uint16_t>(1), static_cast<uint32_t>(valid * nv * sizeof(T)), 0, 0,
                                       0};
            DataCopyPad(inLocal, src[srcOffset], inParams, padParams);
            inQ.EnQue(inLocal);
            inLocal = inQ.DeQue<T>();
        }
        auto outAll = outQ.AllocTensor<T>();
        if (valid < tileRows) {
            Duplicate(outAll, static_cast<T>(0.0f), nv * tileRows);
            PipeBarrier<PIPE_V>();
        }
        if (valid > 0) {
            for (uint32_t h = 0; h < nv; ++h) {
                Gather(outAll[h * tileRows], inLocal, offsets, h * static_cast<uint32_t>(sizeof(T)), valid);
            }
            PipeBarrier<PIPE_V>();
        }
        outQ.EnQue(outAll);
        outAll = outQ.DeQue<T>();
        DataCopyExtParams outParams{static_cast<uint16_t>(1), static_cast<uint32_t>(tileRows * sizeof(T)), 0, 0, 0};
        for (uint32_t h = 0; h < nv; ++h) {
            DataCopyPad(dst[static_cast<uint64_t>(h) * Sp + r0], outAll[h * tileRows], outParams);
        }
        outQ.FreeTensor(outAll);
        if (valid > 0) {
            PipeBarrier<PIPE_V>();
            inQ.FreeTensor(inLocal);
        }
    }

    __aicore__ inline void PreprocessGBeta(const ChunkGroup& cg, uint32_t workerIdx, uint32_t numWorkers)
    {
        if (!gbTransOk_ || numWorkers == 0) {
            return;
        }
        const uint32_t nv = static_cast<uint32_t>(tiling_->nv);
        const int64_t Sp = (cg.length + tiling_->chunkSize - 1) / tiling_->chunkSize * tiling_->chunkSize;
        const uint32_t tileRows = static_cast<uint32_t>(tiling_->chunkSize);
        const uint32_t nTiles = static_cast<uint32_t>(Sp / tileRows);
        if (workerIdx >= nTiles) {
            return;
        }
        TQue<QuePosition::VECIN, BUFFER_NUM_ONE> inQ;
        TQue<QuePosition::VECOUT, BUFFER_NUM_ONE> outQ;
        TBuf<TPosition::VECCALC> offBuf;
        pipe_->InitBuffer(inQ, BUFFER_NUM_ONE, tileRows * nv * sizeof(float));
        pipe_->InitBuffer(outQ, BUFFER_NUM_ONE, nv * tileRows * sizeof(float));
        pipe_->InitBuffer(offBuf, 2 * tileRows * sizeof(uint32_t));
        LocalTensor<uint32_t> gOffsets = offBuf.GetWithOffset<uint32_t>(tileRows, 0);
        LocalTensor<uint32_t> bOffsets = offBuf.GetWithOffset<uint32_t>(tileRows, tileRows * sizeof(uint32_t));
        for (uint32_t i = 0; i < tileRows; ++i) {
            gOffsets.SetValue(i, i * nv * static_cast<uint32_t>(sizeof(float)));
            bOffsets.SetValue(i, i * nv * static_cast<uint32_t>(sizeof(bfloat16_t)));
        }
        const int32_t eventID = static_cast<int32_t>(pipe_->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(eventID);
        WaitFlag<HardEvent::S_V>(eventID);
        for (uint32_t t = workerIdx; t < nTiles; t += numWorkers) {
            TransposeGBetaTile<bfloat16_t>(beta_, betaTrans_, cg, Sp, t, tileRows, nv, inQ, outQ, bOffsets);
            if (gFlag_) {
                TransposeGBetaTile<highType>(g_, gTrans_, cg, Sp, t, tileRows, nv, inQ, outQ, gOffsets);
            }
        }
        const int32_t mte3Event = static_cast<int32_t>(pipe_->FetchEventID(HardEvent::MTE3_S));
        SetFlag<HardEvent::MTE3_S>(mte3Event);
        WaitFlag<HardEvent::MTE3_S>(mte3Event);
        pipe_->Reset();
    }

    __aicore__ inline GlobalTensor<lowType> SelectVInner(int vSet) const
    {
        if constexpr (kStateIsFp32) {
            if (vSet == 2) {
                return vInnerBis_;
            }
        }
        return (vSet == 0) ? vInner_ : vInnerAlt_;
    }

    __aicore__ inline GlobalTensor<lowType> SelectQkt(int vSet) const
    {
        if constexpr (kStateIsFp32) {
            if (vSet == 2) {
                return qktBis_;
            }
        }
        return (vSet == 0) ? qkt_ : qktAlt_;
    }

    __aicore__ inline void RunStage1(const ChunkGroup& cg, int set, int32_t coreStart, int32_t coreNum, int vSet = -1)
    {
        if (vSet < 0) {
            vSet = set;
        }
        bool keepUb = false;
        if ASCEND_IS_AIV {
            const int64_t physCore = GetBlockIdx() / AIC_AIV_1_1;
            keepUb = pipelineMode_ && physCore >= tiling_->nv;
        }
        GDRStageOneInitParams initStageOneParams{query_,
                                                 key_,
                                                 value_,
                                                 beta_,
                                                 g_,
                                                 (set == 0) ? gCum_ : gCumAlt_,
                                                 (set == 0) ? kCumDecay_ : kCumDecayAlt_,
                                                 SelectVInner(vSet),
                                                 (set == 0) ? qPrime_ : qPrimeAlt_,
                                                 (set == 0) ? kg_ : kgAlt_,
                                                 SelectQkt(vSet),
                                                 stageWsAddr_,
                                                 stageOneMask_,
                                                 stageThreeMask_,
                                                 cg,
                                                 gFlag_,
                                                 pipelineMode_ ? gFull_ : gTrans_,
                                                 pipelineMode_ ? betaFull_ : betaTrans_,
                                                 gbTransOk_,
                                                 coreStart,
                                                 coreNum,
                                                 pipelineMode_,
                                                 tPad_,
                                                 qFull_,
                                                 kFull_,
                                                 qkTransOk_,
                                                 keepUb};
        stageOneOp_.Init(initStageOneParams, pipe_, tiling_);
        stageOneOp_.Process();
        if (!keepUb) {
            pipe_->Reset();
        }
    }

    __aicore__ inline void RunStage2(ChunkGroup& cg, GlobalTensor<stateType> stateIn, GlobalTensor<stateType> stateOut,
                                     int set, int vSet = -1)
    {
        if (vSet < 0) {
            vSet = set;
        }
        Stage2<stateType> stageTwoOp;
        StageTwoParams<stateType> initStageTwoParams;
        initStageTwoParams.qPrime = (set == 0) ? qPrime_ : qPrimeAlt_;
        initStageTwoParams.vInner = SelectVInner(vSet);
        if constexpr (kStateIsFp32) {
            initStageTwoParams.curStateBf16 = curStateBf16_;
        }
        initStageTwoParams.gCum = (set == 0) ? gCum_ : gCumAlt_;
        initStageTwoParams.kCumdecay = (set == 0) ? kCumDecay_ : kCumDecayAlt_;
        initStageTwoParams.curState = stateIn;
        initStageTwoParams.finalState = stateOut;
        initStageTwoParams.stateAlt = stateAlt_;
        initStageTwoParams.kg = (set == 0) ? kg_ : kgAlt_;
        initStageTwoParams.out = out_[cg.startPos * tiling_->nv * tiling_->dv];
        initStageTwoParams.ws = stageWsAddr_;
        initStageTwoParams.mm1 = &stage2MT_;
        initStageTwoParams.mm1Fp32 = &stage2MTFp32_;
        initStageTwoParams.pipe = pipe_;
        initStageTwoParams.cg = &cg;
        initStageTwoParams.Nv = tiling_->nv;
        initStageTwoParams.Nk = tiling_->nk;
        initStageTwoParams.Dv = tiling_->dv;
        initStageTwoParams.Dk = tiling_->dk;
        initStageTwoParams.gOptional = gFlag_;
        stageTwoOp.Init(&initStageTwoParams, tiling_->aiCoreNum);
        stageTwoOp.Process();
        pipe_->Reset();
    }

    __aicore__ inline void RunStage3(ChunkGroup& cg, int set, int32_t coreNum, int vSet = -1, int64_t coreStart = 0)
    {
        if (vSet < 0) {
            vSet = set;
        }
        Stage3 stageThreeOp;
        StageThreeParams initStageThreeParams{SelectQkt(vSet),
                                              SelectVInner(vSet),
                                              out_[cg.startPos * tiling_->nv * tiling_->dv],
                                              &stage3MT_,
                                              &cg,
                                              tiling_->nv,
                                              tiling_->dv,
                                              coreStart};
        stageThreeOp.Init(&initStageThreeParams, coreNum);
        stageThreeOp.Process();
        if ASCEND_IS_AIC {
            pipe_->Reset();
        }
    }

private:
    TPipe* pipe_;
    const ChunkGatedDeltaRuleTilingData* tiling_;
    GlobalTensor<lowType> query_;
    GlobalTensor<lowType> key_;
    GlobalTensor<lowType> value_;
    GlobalTensor<lowType> beta_;
    GlobalTensor<highType> g_;
    GlobalTensor<lowType> out_;
    float scale_;
    GlobalTensor<stateType> finalState_;
    GlobalTensor<stateType> initState_;
    GlobalTensor<int32_t> actualSeqLens_;

    GlobalTensor<highType> gCum_;     // (Nv, maxGroupLength)
    GlobalTensor<lowType> kCumDecay_; // (Nv, maxGroupLength, Dk)
    GlobalTensor<lowType> vInner_;    // (Nv, maxGroupLength, Dv)
    GlobalTensor<lowType> qPrime_;    // (Nv, maxGroupLength, Dk)
    GlobalTensor<lowType> attnInter_; // (Nv, maxGroupLength, Dv)（arch22 未使用，复用为转置 g/beta 空间）
    GlobalTensor<highType> gTrans_;   // (Nv, maxGroupLength) 转置后的 g
    GlobalTensor<lowType> betaTrans_; // (Nv, maxGroupLength) 转置后的 beta
    GlobalTensor<highType> gFull_;    // (Nv, Tpad) 全序列转置 g（流水线模式）
    GlobalTensor<lowType> betaFull_;  // (Nv, Tpad) 全序列转置 beta
    GlobalTensor<lowType> qFull_;     // (Nk, Tpad, Dk) 全序列转置 Q
    GlobalTensor<lowType> kFull_;     // (Nk, Tpad, Dk) 全序列转置 K
    bool gbTransOk_ = false;
    bool fullGBFit_ = false;
    bool pipelineMode_ = false;
    bool qkTransOk_ = false;
    int64_t tPad_ = 0;
    GlobalTensor<lowType> kg_;  // (Nv, maxGroupLength, Dk)
    GlobalTensor<lowType> qkt_; // (Nv, maxGroupLength, C)
    GlobalTensor<highType> gCumAlt_;
    GlobalTensor<lowType> kCumDecayAlt_;
    GlobalTensor<lowType> vInnerAlt_;
    GlobalTensor<lowType> qPrimeAlt_;
    GlobalTensor<lowType> kgAlt_;
    GlobalTensor<lowType> qktAlt_;
    GlobalTensor<lowType> vInnerBis_;
    GlobalTensor<lowType> qktBis_;
    GlobalTensor<highType> highState_;
    GlobalTensor<lowType> stateAlt_;
    GlobalTensor<lowType> curStateBf16_; // (Nv, Dv, Dk) FP32 state 路径：供 AIC 使用的状态 BF16 副本
    // mask矩阵
    GlobalTensor<highType> stageOneMask_;   // (Nv, maxGroupLength, C)
    GlobalTensor<highType> stageThreeMask_; // (Nv, maxGroupLength, C)
    GM_ADDR stageWsAddr_;                   // temporary space addr for stages

    TBuf<TPosition::VECCALC> tmpBuff_; // 构造mask矩阵

    // Matmul objects
    StageOneMT stage1MT_;
    StageTwoMT stage2MT_;
    StageTwoMTFp32C stage2MTFp32_;
    StageThreeMT stage3MT_;

    // Stage operators
    Stage1 stageOneOp_;
    bool gFlag_ = false;
};

} // namespace ChunkGatedDeltaRule
#endif // CHUNK_GATED_DELTA_RULE_ARCH22_H
