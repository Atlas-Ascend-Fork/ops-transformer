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
 * \file recurrent_gated_delta_rule_arch22.h
 * \brief
 */

#ifndef RECURRENT_GATED_DELTA_RULE_ARCH22_H
#define RECURRENT_GATED_DELTA_RULE_ARCH22_H

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "../recurrent_gated_delta_rule_tiling_data.h"

namespace RecurrentGatedDeltaRule {

using namespace matmul;
using namespace AscendC;
constexpr uint64_t BUFFER_NUM = 1;
constexpr uint64_t MAX_MTP = 8;
constexpr uint64_t BF16_NUM_PER_BLOCK = 16;
constexpr uint64_t FP32_NUM_PER_BLOCK = 8;
constexpr uint32_t REPEAT_LENTH = 64; // 256Byte for float
constexpr uint32_t MAX_REPEAT_TIME = 255;

struct RGDRInitParams {
    GM_ADDR query;
    GM_ADDR key;
    GM_ADDR value;
    GM_ADDR gama;
    GM_ADDR gamaK;
    GM_ADDR beta;
    GM_ADDR initState;
    GM_ADDR cuSeqlens;
    GM_ADDR ssmStateIndices;
    GM_ADDR numAcceptedTokens;
    GM_ADDR attnOut;
    GM_ADDR finalState;
};

template <typename inType, typename outType, typename stateType = inType>
class RGDR {
public:
    template <typename TilingDataT>
    __aicore__ inline RGDR(const TilingDataT* tilingData)
    {
        B_ = tilingData->b;
        T_ = tilingData->t;
        NK_ = tilingData->nk;
        realK_ = tilingData->dk;
        NV_ = tilingData->nv;
        realV_ = tilingData->dv;
        scale_ = tilingData->scale;
        hasAcceptedTokens_ = (tilingData->hasAcceptedTokens == 1);
        hasGama_ = (tilingData->hasGama == 1);
        hasGamaK_ = (tilingData->hasGamaK == 1);
        vStep_ = tilingData->vStep;
        restUbSize_ = tilingData->ubRestBytes;
        alignK_ = Ceil(tilingData->dk, BF16_NUM_PER_BLOCK) * BF16_NUM_PER_BLOCK;
        alignV_ = Ceil(tilingData->dv, BF16_NUM_PER_BLOCK) * BF16_NUM_PER_BLOCK;
        nChunks_ = (realV_ + vStep_ - 1) / vStep_;
        totalLoad_ = 0;
        stateStride0_ = tilingData->stateStride0;
        stateStride1_ = tilingData->stateStride1;
    }

    __aicore__ inline void Init(const RGDRInitParams& initParams, TPipe* pipe)
    {
        uint64_t blockDim = GetBlockNum();
        blockIdx = GetBlockIdx();
        if (blockIdx >= blockDim) {
            return;
        }
        pipe_ = pipe;
        SetGlobalTensors(initParams);
        InitLocalBuffers();
        // Fixed output-buffer events replace per-token TQue Alloc/EnQue/DeQue/Free overhead; the
        // MTE3->V event is primed once and consumed at the end of Process.
        evtVtoMte3_ = GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>();
        evtMte3ToV_ = GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>();
        SetFlag<HardEvent::MTE3_V>(evtMte3ToV_);
        initialized_ = true;
    }

    __aicore__ inline void SetGlobalTensors(const RGDRInitParams& initParams)
    {
        queryGm_.SetGlobalBuffer((__gm__ inType*)initParams.query);
        keyGm_.SetGlobalBuffer((__gm__ inType*)initParams.key);
        valueGm_.SetGlobalBuffer((__gm__ inType*)initParams.value);
        gamaGm_.SetGlobalBuffer((__gm__ float*)initParams.gama);
        gamaKGm_.SetGlobalBuffer((__gm__ float*)initParams.gamaK);
        betaGm_.SetGlobalBuffer((__gm__ inType*)initParams.beta);
        initStateGm_.SetGlobalBuffer((__gm__ stateType*)initParams.initState);
        cuSeqlensGm_.SetGlobalBuffer((__gm__ int32_t*)initParams.cuSeqlens);
        ssmStateIndicesGm_.SetGlobalBuffer((__gm__ int32_t*)initParams.ssmStateIndices);
        numAcceptedTokensGm_.SetGlobalBuffer((__gm__ int32_t*)initParams.numAcceptedTokens);
        finalStateGm_.SetGlobalBuffer((__gm__ stateType*)initParams.finalState);
        attnOutGm_.SetGlobalBuffer((__gm__ outType*)initParams.attnOut);
    }

    __aicore__ inline void InitLocalBuffers()
    {
        uint32_t cubeSize = alignK_ * vStep_ * sizeof(float);
        uint32_t singleVSize = vStep_ * sizeof(float);
        uint32_t vSize = MAX_MTP * alignV_ * sizeof(float);
        uint32_t kSize = MAX_MTP * alignK_ * sizeof(float);
        uint32_t betaUbSize =
            Ceil(MAX_MTP * NV_, BF16_NUM_PER_BLOCK) * BF16_NUM_PER_BLOCK * sizeof(float); //  8: 8 * 4 = 32B;
        pipe_->InitBuffer(qInQueue_, BUFFER_NUM, MAX_MTP * alignK_ * sizeof(inType));
        pipe_->InitBuffer(kInQueue_, BUFFER_NUM, MAX_MTP * alignK_ * sizeof(inType));
        pipe_->InitBuffer(vInQueue_, BUFFER_NUM, MAX_MTP * alignV_ * sizeof(inType));
        pipe_->InitBuffer(stateInQueue_, BUFFER_NUM, alignK_ * vStep_ * sizeof(stateType));
        if (hasGama_) {
            pipe_->InitBuffer(gamaInQueue_, BUFFER_NUM, MAX_MTP * NV_ * sizeof(float));
        }
        if (hasGamaK_) {
            pipe_->InitBuffer(gamaKInQueue_, BUFFER_NUM, MAX_MTP * alignK_ * sizeof(float));
        }
        pipe_->InitBuffer(betaInQueue_, BUFFER_NUM, MAX_MTP * NV_ * sizeof(inType));
        pipe_->InitBuffer(stateOutBuf_, alignK_ * vStep_ * sizeof(stateType));
        pipe_->InitBuffer(attnOutBuf_, vStep_ * sizeof(outType));
        stateOutLocal_ = stateOutBuf_.Get<stateType>();
        attnOutLocal_ = attnOutBuf_.Get<outType>();
        pipe_->InitBuffer(tmpBuff, restUbSize_);
        uint32_t buffOffset = 0;
        deltaInUb = tmpBuff.GetWithOffset<float>(static_cast<uint32_t>(vStep_), buffOffset);
        buffOffset += singleVSize;
        attnInUb = tmpBuff.GetWithOffset<float>(static_cast<uint32_t>(vStep_), buffOffset);
        buffOffset += singleVSize;
        vInUb = tmpBuff.GetWithOffset<float>(static_cast<uint32_t>(MAX_MTP * alignV_), buffOffset);
        buffOffset += vSize;
        qInUb = tmpBuff.GetWithOffset<float>(static_cast<uint32_t>(MAX_MTP * alignK_), buffOffset);
        buffOffset += kSize;
        kInUb = tmpBuff.GetWithOffset<float>(static_cast<uint32_t>(MAX_MTP * alignK_), buffOffset);
        buffOffset += kSize;
        stateInUb = tmpBuff.GetWithOffset<float>(static_cast<uint32_t>(alignK_ * vStep_), buffOffset);
        buffOffset += cubeSize;
        broadTmpInUb = tmpBuff.GetWithOffset<float>(static_cast<uint32_t>(alignK_ * vStep_), buffOffset);
        buffOffset += cubeSize;
        betaInUb = tmpBuff.GetWithOffset<float>(static_cast<uint32_t>(betaUbSize), buffOffset);
    }

    __aicore__ inline void ComputeAvgload()
    {
        uint64_t realT = 0;
        uniformLen_ = true;
        firstLen_ = 0;
        for (uint64_t batch_i = 0; batch_i < B_; batch_i++) {
            uint32_t len = static_cast<uint32_t>(cuSeqlensGm_.GetValue(batch_i));
            if (batch_i == 0) {
                firstLen_ = len;
            } else if (len != firstLen_) {
                uniformLen_ = false;
            }
            realT += len;
        }
        // One task is one (batch, head, v-chunk) with weight seqLen * curSingleV token-rows.
        totalLoad_ = realT * static_cast<uint64_t>(NV_) * static_cast<uint64_t>(realV_);
    }

    __aicore__ inline void Process()
    {
        ComputeAvgload();
        uint64_t blockDim = static_cast<uint64_t>(GetBlockNum());
        if (blockDim != 0 && totalLoad_ != 0) {
            if (uniformLen_ && (nChunks_ == 1 || (realV_ % vStep_) == 0)) {
                ProcessUniform(blockDim);
            } else {
                ProcessProportional(blockDim);
            }
        }
        if (initialized_) {
            WaitFlag<HardEvent::MTE3_V>(evtMte3ToV_);
            GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE3>(evtVtoMte3_);
            GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_V>(evtMte3ToV_);
        }
    }

    __aicore__ inline void ProcessUniform(uint64_t blockDim)
    {
        uint64_t seqLen = firstLen_;
        uint64_t curVAll = (nChunks_ == 1) ? static_cast<uint64_t>(realV_) : static_cast<uint64_t>(vStep_);
        uint64_t taskWeight = seqLen * curVAll;
        uint64_t avgload = (totalLoad_ + blockDim - 1) / blockDim;
        uint64_t tasksPerBlock = (avgload + taskWeight - 1) / taskWeight;
        if (tasksPerBlock == 0) {
            tasksPerBlock = 1;
        }
        uint64_t totalTasks = static_cast<uint64_t>(B_) * NV_ * nChunks_;
        uint64_t tStart = blockIdx * tasksPerBlock;
        if (tStart >= totalTasks) {
            return;
        }
        uint64_t tEnd = tStart + tasksPerBlock;
        if (tEnd > totalTasks) {
            tEnd = totalTasks;
        }
        uint64_t perBatch = static_cast<uint64_t>(NV_) * nChunks_;
        uint64_t b = tStart / perBatch;
        uint64_t rem = tStart % perBatch;
        uint64_t h = rem / nChunks_;
        uint64_t c = rem % nChunks_;
        int32_t seqLen32 = static_cast<int32_t>(seqLen);
        int32_t seq0 = static_cast<int32_t>(b * seqLen);
        int32_t seq1 = seq0 + seqLen32;
        bool gamaLoaded = false;
        bool headLoaded = false;
        uint64_t loadedBatch = 0;
        uint64_t loadedHead = 0;
        uint64_t stateOffset = 0;
        for (uint64_t t = tStart; t < tEnd; ++t) {
            uint64_t v_i = c * vStep_;
            uint32_t curSingleV =
                (v_i + vStep_ > realV_) ? static_cast<uint32_t>(realV_ - v_i) : static_cast<uint32_t>(vStep_);
            if (!gamaLoaded) {
                stateOffset = hasAcceptedTokens_ ?
                                  ssmStateIndicesGm_.GetValue(seq0 + numAcceptedTokensGm_.GetValue(b) - 1) :
                                  ssmStateIndicesGm_.GetValue(seq0);
                CopyInGamaBeta(seq0, seq1);
                gamaLoaded = true;
            }
            if (!headLoaded || loadedBatch != b || loadedHead != h) {
                if (headLoaded && hasGamaK_) {
                    gamaKInQueue_.FreeTensor(gamaKInUb);
                }
                LoadHead(seq0, seq1, h);
                headLoaded = true;
                loadedBatch = b;
                loadedHead = h;
            }
            ProcessChunk(seq0, seq1, h, v_i, curSingleV, stateOffset);
            c++;
            if (c >= nChunks_) {
                c = 0;
                h++;
                if (h >= NV_) {
                    h = 0;
                    b++;
                    if (t + 1 < tEnd) {
                        if (gamaLoaded) {
                            if (hasGama_) {
                                gamaInQueue_.FreeTensor(gamaInUb);
                            }
                            gamaLoaded = false;
                        }
                        seq0 = static_cast<int32_t>(b * seqLen);
                        seq1 = seq0 + seqLen32;
                    }
                }
            }
        }
        if (headLoaded && hasGamaK_) {
            gamaKInQueue_.FreeTensor(gamaKInUb);
        }
        if (hasGama_ && gamaLoaded) {
            gamaInQueue_.FreeTensor(gamaInUb);
        }
    }

    __aicore__ inline void ProcessProportional(uint64_t blockDim)
    {
        // Partition the ordered (batch, head, v-chunk) task list by cumulative weight so each
        // block directly locates its own contiguous task range in O(B + tasksPerBlock) instead of
        // scanning every task of every block.
        uint64_t startTarget = (totalLoad_ * blockIdx) / blockDim;
        uint64_t endTarget = (totalLoad_ * (blockIdx + 1)) / blockDim;
        if (startTarget >= endTarget) {
            return;
        }
        uint64_t batchPrefix = 0;
        int32_t seq0 = 0;
        uint64_t b = 0;
        uint32_t seqLen = 0;
        for (; b < B_; ++b) {
            seqLen = static_cast<uint32_t>(cuSeqlensGm_.GetValue(b));
            uint64_t batchTotal = static_cast<uint64_t>(seqLen) * NV_ * realV_;
            if (startTarget < batchPrefix + batchTotal) {
                break;
            }
            batchPrefix += batchTotal;
            seq0 += static_cast<int32_t>(seqLen);
        }
        if (b >= B_) {
            return;
        }
        uint64_t rem = startTarget - batchPrefix;
        uint64_t headWeight = static_cast<uint64_t>(seqLen) * realV_;
        uint64_t h = rem / headWeight;
        uint64_t rem2 = rem % headWeight;
        uint64_t unitWeight = static_cast<uint64_t>(seqLen) * vStep_;
        // Tasks are assigned to the block whose [startTarget, endTarget) interval contains the
        // task's start weight. Chunk c starts at weight c * unitWeight; the last chunk may be
        // narrower than vStep_, but its start is still (nChunks_ - 1) * unitWeight.
        uint64_t lastChunkStart = static_cast<uint64_t>(nChunks_ - 1) * unitWeight;
        uint64_t c = 0;
        if (rem2 > lastChunkStart) {
            // startTarget is inside the last (possibly partial) chunk: that chunk starts before
            // rem2 and is owned by the previous block (whose endTarget == startTarget), so this
            // block starts at chunk 0 of the next head (or the next batch after the last head).
            c = 0;
            h++;
            if (h >= NV_) {
                h = 0;
                batchPrefix += static_cast<uint64_t>(seqLen) * NV_ * realV_;
                seq0 += static_cast<int32_t>(seqLen);
                b++;
                while (b < B_) {
                    seqLen = static_cast<uint32_t>(cuSeqlensGm_.GetValue(b));
                    if (seqLen > 0) {
                        break;
                    }
                    b++;
                }
            }
        } else if (rem2 != 0) {
            c = (rem2 + unitWeight - 1) / unitWeight;
            if (c >= nChunks_) {
                c = nChunks_ - 1; // Defensive clamp; unreachable because rem2 <= lastChunkStart.
            }
        }
        if (b >= B_) {
            return;
        }
        int32_t seq1 = seq0 + static_cast<int32_t>(seqLen);
        uint64_t curLoad =
            batchPrefix + h * (static_cast<uint64_t>(seqLen) * realV_) + static_cast<uint64_t>(seqLen) * (c * vStep_);
        bool gamaLoaded = false;
        bool headLoaded = false;
        uint64_t loadedBatch = 0;
        uint64_t loadedHead = 0;
        uint64_t stateOffset = 0;
        while (b < B_ && curLoad < endTarget) {
            uint64_t v_i = c * vStep_;
            uint32_t curSingleV =
                (v_i + vStep_ > realV_) ? static_cast<uint32_t>(realV_ - v_i) : static_cast<uint32_t>(vStep_);
            if (!gamaLoaded) {
                stateOffset = hasAcceptedTokens_ ?
                                  ssmStateIndicesGm_.GetValue(seq0 + numAcceptedTokensGm_.GetValue(b) - 1) :
                                  ssmStateIndicesGm_.GetValue(seq0);
                CopyInGamaBeta(seq0, seq1);
                gamaLoaded = true;
            }
            if (!headLoaded || loadedBatch != b || loadedHead != h) {
                if (headLoaded && hasGamaK_) {
                    gamaKInQueue_.FreeTensor(gamaKInUb);
                }
                LoadHead(seq0, seq1, h);
                headLoaded = true;
                loadedBatch = b;
                loadedHead = h;
            }
            ProcessChunk(seq0, seq1, h, v_i, curSingleV, stateOffset);
            curLoad += static_cast<uint64_t>(seqLen) * curSingleV;
            c++;
            if (c >= nChunks_) {
                c = 0;
                h++;
                if (h >= NV_) {
                    h = 0;
                    if (gamaLoaded) {
                        if (hasGama_) {
                            gamaInQueue_.FreeTensor(gamaInUb);
                        }
                        gamaLoaded = false;
                    }
                    b++;
                    while (b < B_) {
                        seq0 = seq1;
                        seqLen = static_cast<uint32_t>(cuSeqlensGm_.GetValue(b));
                        seq1 = seq0 + static_cast<int32_t>(seqLen);
                        if (seqLen > 0) {
                            break;
                        }
                        b++;
                    }
                }
            }
        }
        if (headLoaded && hasGamaK_) {
            gamaKInQueue_.FreeTensor(gamaKInUb);
        }
        if (hasGama_ && gamaLoaded) {
            gamaInQueue_.FreeTensor(gamaInUb);
        }
    }

private:
    __aicore__ inline void CopyInQKV(uint64_t vOffset, uint64_t qkOffset, int32_t seqLen)
    {
        LocalTensor<inType> qLocal = qInQueue_.AllocTensor<inType>();
        LocalTensor<inType> kLocal = kInQueue_.AllocTensor<inType>();
        LocalTensor<inType> vLocal = vInQueue_.AllocTensor<inType>();
        DataCopyExtParams qkInParams{static_cast<uint16_t>(seqLen), static_cast<uint32_t>(realK_ * sizeof(inType)),
                                     static_cast<uint32_t>((NK_ - 1) * realK_ * sizeof(inType)), 0, 0};
        DataCopyExtParams vInParams{static_cast<uint16_t>(seqLen), static_cast<uint32_t>(realV_ * sizeof(inType)),
                                    static_cast<uint32_t>((NV_ - 1) * realV_ * sizeof(inType)), 0, 0};
        DataCopyPadExtParams<inType> qkPadParams{true, 0, static_cast<uint8_t>(alignK_ - realK_), 0};
        DataCopyPadExtParams<inType> vPadParams{true, 0, static_cast<uint8_t>(alignV_ - realV_), 0};
        if (hasGamaK_) {
            uint32_t alignKGamma = Ceil(realK_, FP32_NUM_PER_BLOCK) * FP32_NUM_PER_BLOCK;
            uint32_t stride = alignKGamma < alignK_ ? 1 : 0;
            DataCopyExtParams gkInParams{static_cast<uint16_t>(seqLen), static_cast<uint32_t>(realK_ * sizeof(float)),
                                         static_cast<uint32_t>((NV_ - 1) * realK_ * sizeof(float)), stride, 0};
            DataCopyPadExtParams<float> gkPadParams{true, 0, static_cast<uint8_t>(alignKGamma - realK_), 0};
            LocalTensor<float> gamaKLocal = gamaKInQueue_.AllocTensor<float>();
            Duplicate<float>(gamaKLocal, 0, alignK_ * seqLen);
            TEventID evevtIdVtoMte2 = GetTPipePtr()->FetchEventID(HardEvent::V_MTE2);
            SetFlag<HardEvent::V_MTE2>(evevtIdVtoMte2);
            WaitFlag<HardEvent::V_MTE2>(evevtIdVtoMte2);
            DataCopyPad(gamaKLocal, gamaKGm_[vOffset / realV_ * realK_], gkInParams, gkPadParams);
            gamaKInQueue_.EnQue<float>(gamaKLocal);
            gamaKInUb = gamaKInQueue_.DeQue<float>();
            Exp(gamaKInUb, gamaKInUb, alignK_ * seqLen);
            AscendC::PipeBarrier<PIPE_V>();
        }
        DataCopyPad(qLocal, queryGm_[qkOffset], qkInParams, qkPadParams);
        DataCopyPad(kLocal, keyGm_[qkOffset], qkInParams, qkPadParams);
        DataCopyPad(vLocal, valueGm_[vOffset], vInParams, vPadParams);
        qInQueue_.EnQue<inType>(qLocal);
        kInQueue_.EnQue<inType>(kLocal);
        vInQueue_.EnQue<inType>(vLocal);
        qLocal = qInQueue_.DeQue<inType>();
        kLocal = kInQueue_.DeQue<inType>();
        vLocal = vInQueue_.DeQue<inType>();
        Cast(qInUb, qLocal, AscendC::RoundMode::CAST_NONE, alignK_ * seqLen);
        Cast(kInUb, kLocal, AscendC::RoundMode::CAST_NONE, alignK_ * seqLen);
        Cast(vInUb, vLocal, AscendC::RoundMode::CAST_NONE, alignV_ * seqLen);
        AscendC::PipeBarrier<PIPE_V>();
        Muls(qInUb, qInUb, scale_, seqLen * alignK_);
        qInQueue_.FreeTensor(qLocal);
        kInQueue_.FreeTensor(kLocal);
        vInQueue_.FreeTensor(vLocal);
    }

    __aicore__ inline void CopyInState(uint64_t stateOffest, uint32_t curSingleV)
    {
        LocalTensor<stateType> stateLocal = stateInQueue_.AllocTensor<stateType>();
        // DataCopyPad rightPadding may only fill within one 32B block; align to the state dtype's
        // block (8 elems for fp32, 16 for bf16) so padding stays legal on unaligned dk. The gap up
        // to alignK_ is bridged by dstStride and pre-zeroed via Duplicate (mirrors the gamaK path).
        constexpr uint32_t blockElems = std::is_same_v<stateType, float> ? FP32_NUM_PER_BLOCK : BF16_NUM_PER_BLOCK;
        uint32_t alignKState = Ceil(realK_, blockElems) * blockElems;
        uint32_t dstStride = (alignK_ - alignKState) / blockElems;
        DataCopyExtParams stateInParams{static_cast<uint16_t>(curSingleV),
                                        static_cast<uint16_t>(realK_ * sizeof(stateType)), 0,
                                        static_cast<uint16_t>(dstStride), 0};
        DataCopyPadExtParams<stateType> padParams{true, 0, static_cast<uint8_t>(alignKState - realK_), 0};
        if constexpr (std::is_same_v<stateType, float>) {
            if (dstStride != 0) {
                Duplicate<float>(stateLocal, 0.0f, alignK_ * curSingleV);
                TEventID eventId = GetTPipePtr()->FetchEventID(HardEvent::V_MTE2);
                SetFlag<HardEvent::V_MTE2>(eventId);
                WaitFlag<HardEvent::V_MTE2>(eventId);
            }
        }
        DataCopyPad(stateLocal, initStateGm_[stateOffest], stateInParams, padParams);
        stateInQueue_.EnQue<stateType>(stateLocal);
        stateLocal = stateInQueue_.DeQue<stateType>();
        if constexpr (!std::is_same_v<stateType, float>) {
            Cast(stateInUb, stateLocal, AscendC::RoundMode::CAST_NONE, alignK_ * curSingleV);
        } else {
            DataCopy(stateInUb, stateLocal, alignK_ * curSingleV);
        }
        stateInQueue_.FreeTensor(stateLocal);
    }

    __aicore__ inline void MatVecMul(const LocalTensor<float>& cubeTensor, const LocalTensor<float>& vecTensor,
                                     LocalTensor<float>& dstTensor, uint32_t cols, bool isAdd)
    {
        if (cols <= MAX_REPEAT_TIME) {
            uint8_t rt = static_cast<uint8_t>(cols);
            if (alignK_ == 128) {
                if (isAdd) {
                    MulAddDst(dstTensor, cubeTensor, vecTensor, 64, rt, {1, 1, 1, 16, 16, 0});
                    MulAddDst(dstTensor[64], cubeTensor[64], vecTensor[64], 64, rt, {1, 1, 1, 16, 16, 0});
                } else {
                    Mul(dstTensor, cubeTensor, vecTensor, 64, rt, {1, 1, 1, 16, 16, 0});
                    Mul(dstTensor[64], cubeTensor[64], vecTensor[64], 64, rt, {1, 1, 1, 16, 16, 0});
                }
                return;
            }
            if (alignK_ == 64) {
                if (isAdd) {
                    MulAddDst(dstTensor, cubeTensor, vecTensor, 64, rt, {1, 1, 1, 8, 8, 0});
                } else {
                    Mul(dstTensor, cubeTensor, vecTensor, 64, rt, {1, 1, 1, 8, 8, 0});
                }
                return;
            }
        }
        uint8_t repeatStride = alignK_ / FP32_NUM_PER_BLOCK;
        for (uint32_t i = 0; i < alignK_; i += REPEAT_LENTH) {
            uint64_t mask = Std::min(REPEAT_LENTH, alignK_ - i);
            for (uint32_t j = 0; j < cols; j += MAX_REPEAT_TIME) {
                uint64_t repeatTime = Std::min(MAX_REPEAT_TIME, cols - j);
                if (isAdd) {
                    MulAddDst(dstTensor[j * alignK_ + i], cubeTensor[j * alignK_ + i], vecTensor[i], mask, repeatTime,
                              {1, 1, 1, repeatStride, repeatStride, 0});
                } else {
                    Mul(dstTensor[j * alignK_ + i], cubeTensor[j * alignK_ + i], vecTensor[i], mask, repeatTime,
                        {1, 1, 1, repeatStride, repeatStride, 0});
                }
            }
        }
    }

    // Fast row reduction for the decode model shape (alignK=128): 128 cols -> 16 block sums
    // (vcgadd), pair-sum -> 8 sums (vcpadd), block-sum -> 1 sum per row (vcgadd). This replaces the
    // generic ReduceSum path (Add + DataCopy pack + 2 BlockReduceSum) for the hot path.
    __aicore__ inline void RowSum(const LocalTensor<float>& dst, const LocalTensor<float>& src, uint32_t rows)
    {
        if (alignK_ == 128 && rows <= MAX_REPEAT_TIME) {
            SetMaskCount();
            SetVectorMask<float, MaskMode::COUNTER>(static_cast<int32_t>(rows * 128));
            BlockReduceSum<float, false>(src, src, 1, MASK_PLACEHOLDER, 1, 1, DEFAULT_REPEAT_STRIDE);
            AscendC::PipeBarrier<PIPE_V>();
            SetVectorMask<float, MaskMode::COUNTER>(static_cast<int32_t>(rows * 16));
            PairReduceSum<float, false>(src, src, 1, MASK_PLACEHOLDER, 1, 1, DEFAULT_REPEAT_STRIDE);
            AscendC::PipeBarrier<PIPE_V>();
            SetVectorMask<float, MaskMode::COUNTER>(static_cast<int32_t>(rows * 8));
            BlockReduceSum<float, false>(dst, src, 1, MASK_PLACEHOLDER, 1, 1, DEFAULT_REPEAT_STRIDE);
            AscendC::PipeBarrier<PIPE_V>();
            SetMaskNorm();
            return;
        }
        uint32_t shape[2] = {rows, alignK_};
        ReduceSum<float, Pattern::Reduce::AR, true>(dst, src, shape, true);
    }

    // state += delta * kVec^T without materializing the broadcasted delta matrix: Brcb expands each
    // delta element into one 32B block, then MulAddDst broadcasts one block per row via
    // src1BlkStride=0 / src1RepStride=1 (dst=state, src0=kVec, src1=delta blocks).
    __aicore__ inline void OuterAdd(const LocalTensor<float>& state, const LocalTensor<float>& kVec,
                                    const LocalTensor<float>& delta, uint32_t rows)
    {
        uint32_t repBrcb = (rows + 7) / 8;
        Brcb(broadTmpInUb, delta, static_cast<uint8_t>(repBrcb), BrcbRepeatParams(1, 8));
        AscendC::PipeBarrier<PIPE_V>();
        if (alignK_ == 128 && rows <= MAX_REPEAT_TIME) {
            uint8_t rt = static_cast<uint8_t>(rows);
            MulAddDst(state, kVec, broadTmpInUb, 64, rt, {1, 1, 0, 16, 0, 1});
            MulAddDst(state[64], kVec[64], broadTmpInUb, 64, rt, {1, 1, 0, 16, 0, 1});
            return;
        }
        uint8_t repeatStride = alignK_ / FP32_NUM_PER_BLOCK;
        for (uint32_t i = 0; i < alignK_; i += REPEAT_LENTH) {
            uint64_t mask = Std::min(REPEAT_LENTH, alignK_ - i);
            for (uint32_t j = 0; j < rows; j += MAX_REPEAT_TIME) {
                uint64_t repeatTime = Std::min(MAX_REPEAT_TIME, rows - j);
                MulAddDst(state[j * alignK_ + i], kVec[i], broadTmpInUb[j * 8], mask, repeatTime,
                          {1, 1, 0, repeatStride, 0, 1});
            }
        }
    }

    __aicore__ inline void Compute(uint32_t curSingleV, uint64_t curQKOffset, uint64_t curVOffset)
    {
        if (hasGama_ && !hasGamaK_) {
            AscendC::PipeBarrier<PIPE_V>();
            Muls(stateInUb, stateInUb, gama_, alignK_ * curSingleV);
        }
        if (hasGamaK_) {
            MatVecMul(stateInUb, gamaKInUb[curQKOffset], stateInUb, curSingleV, false);
        }
        AscendC::PipeBarrier<PIPE_V>();
        MatVecMul(stateInUb, kInUb[curQKOffset], broadTmpInUb, curSingleV, false);
        AscendC::PipeBarrier<PIPE_V>();
        RowSum(deltaInUb, broadTmpInUb, curSingleV);
        AscendC::PipeBarrier<PIPE_V>();
        deltaInUb = vInUb[curVOffset] - deltaInUb;
        AscendC::PipeBarrier<PIPE_V>();
        Muls(deltaInUb, deltaInUb, beta_, curSingleV);
        AscendC::PipeBarrier<PIPE_V>();
        OuterAdd(stateInUb, kInUb[curQKOffset], deltaInUb, curSingleV);
        AscendC::PipeBarrier<PIPE_V>();
        MatVecMul(stateInUb, qInUb[curQKOffset], broadTmpInUb, curSingleV, false);
        AscendC::PipeBarrier<PIPE_V>();
        RowSum(attnInUb, broadTmpInUb, curSingleV);
        WaitFlag<HardEvent::MTE3_V>(evtMte3ToV_);
        if constexpr (!std::is_same_v<stateType, float>) {
            Cast(stateOutLocal_, stateInUb, AscendC::RoundMode::CAST_RINT, alignK_ * curSingleV);
        } else {
            DataCopy(stateOutLocal_, stateInUb, alignK_ * curSingleV);
        }
        Cast(attnOutLocal_, attnInUb, AscendC::RoundMode::CAST_RINT, curSingleV);
        SetFlag<HardEvent::V_MTE3>(evtVtoMte3_);
    }

    __aicore__ inline void CopyOutToken(uint64_t attnOffset, uint64_t stateOffset, uint32_t curSingleV)
    {
        constexpr uint32_t blockElems = std::is_same_v<stateType, float> ? FP32_NUM_PER_BLOCK : BF16_NUM_PER_BLOCK;
        WaitFlag<HardEvent::V_MTE3>(evtVtoMte3_);
        DataCopyParams attnOutParams{1, static_cast<uint16_t>(curSingleV * sizeof(outType)), 0, 0};
        DataCopyPad(attnOutGm_[attnOffset], attnOutLocal_, attnOutParams);
        DataCopyExtParams stateOutParams{static_cast<uint16_t>(curSingleV),
                                         static_cast<uint32_t>(realK_ * sizeof(stateType)),
                                         static_cast<uint32_t>((alignK_ - realK_) / blockElems), 0, 0};
        DataCopyPad(finalStateGm_[stateOffset], stateOutLocal_, stateOutParams);
        SetFlag<HardEvent::MTE3_V>(evtMte3ToV_);
    }

    __aicore__ inline void CopyInGamaBeta(int32_t seq0, int32_t seq1)
    {
        int32_t seqLen = seq1 - seq0;
        uint64_t bBatchSize = Ceil(seqLen * NV_, BF16_NUM_PER_BLOCK) * BF16_NUM_PER_BLOCK;
        LocalTensor<inType> betaLocal = betaInQueue_.AllocTensor<inType>();
        DataCopyParams betaInParams{1, static_cast<uint16_t>(seqLen * NV_ * sizeof(inType)), 0, 0};
        DataCopyPadParams padParams;
        DataCopyPad(betaLocal, betaGm_[seq0 * NV_], betaInParams, padParams);
        betaInQueue_.EnQue<inType>(betaLocal);
        betaLocal = betaInQueue_.DeQue<inType>();
        Cast(betaInUb, betaLocal, AscendC::RoundMode::CAST_NONE, bBatchSize);
        betaInQueue_.FreeTensor(betaLocal);
        if (hasGama_) {
            LocalTensor<float> gamaLocal = gamaInQueue_.AllocTensor<float>();
            DataCopyParams gamaInParams{1, static_cast<uint16_t>(seqLen * NV_ * sizeof(float)), 0, 0};
            DataCopyPad(gamaLocal, gamaGm_[seq0 * NV_], gamaInParams, padParams);
            gamaInQueue_.EnQue<float>(gamaLocal);
            gamaInUb = gamaInQueue_.DeQue<float>();
            Exp(gamaInUb, gamaInUb, seqLen * NV_);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void LoadHead(int32_t seq0, int32_t seq1, uint64_t head_i)
    {
        int32_t seqLen = seq1 - seq0;
        uint64_t vOffset = (static_cast<uint64_t>(seq0) * NV_ + head_i) * realV_;
        uint64_t qkOffset = (static_cast<uint64_t>(seq0) * NK_ + head_i / (NV_ / NK_)) * realK_;
        CopyInQKV(vOffset, qkOffset, seqLen);
        for (int32_t t = 0; t < seqLen; ++t) {
            uint64_t gbOffset = head_i + static_cast<uint64_t>(t) * NV_;
            stateOutBase_[t] =
                static_cast<uint64_t>(ssmStateIndicesGm_.GetValue(seq0 + t)) * stateStride0_ + head_i * stateStride1_;
            gamaArr_[t] = hasGama_ ? gamaInUb.GetValue(static_cast<uint32_t>(gbOffset)) : 1.0f;
            betaArr_[t] = betaInUb.GetValue(static_cast<uint32_t>(gbOffset));
        }
        if (hasGama_ && hasGamaK_) {
            for (int32_t t = 0; t < seqLen; ++t) {
                uint32_t off = static_cast<uint32_t>(t) * alignK_;
                Muls(gamaKInUb[off], gamaKInUb[off], gamaArr_[t], alignK_);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void ProcessChunk(int32_t seq0, int32_t seq1, uint64_t head_i, uint64_t v_i, uint32_t curSingleV,
                                        uint64_t stateOffset)
    {
        uint64_t curStateOffset = stateOffset * stateStride0_ + head_i * stateStride1_ + v_i * realK_;
        CopyInState(curStateOffset, curSingleV);
        for (int32_t seq_i = seq0; seq_i < seq1; seq_i++) {
            int32_t t = seq_i - seq0;
            uint64_t curQKOffset = static_cast<uint64_t>(t) * alignK_;
            uint64_t curVOffset = static_cast<uint64_t>(t) * alignV_ + v_i;
            uint64_t attnOffset = (static_cast<uint64_t>(seq_i) * NV_ + head_i) * realV_ + v_i;
            uint64_t curStateOutOffset = stateOutBase_[t] + v_i * realK_;
            gama_ = gamaArr_[t];
            beta_ = betaArr_[t];
            Compute(curSingleV, curQKOffset, curVOffset);
            CopyOutToken(attnOffset, curStateOutOffset, curSingleV);
        }
    }

private:
    GlobalTensor<inType> queryGm_;
    GlobalTensor<inType> keyGm_;
    GlobalTensor<inType> valueGm_;
    GlobalTensor<inType> betaGm_;
    GlobalTensor<float> gamaGm_;
    GlobalTensor<float> gamaKGm_;
    GlobalTensor<stateType> initStateGm_;
    GlobalTensor<int32_t> cuSeqlensGm_;
    GlobalTensor<int32_t> ssmStateIndicesGm_;
    GlobalTensor<int32_t> numAcceptedTokensGm_;
    GlobalTensor<stateType> finalStateGm_;
    GlobalTensor<outType> attnOutGm_;
    TPipe* pipe_;
    TQue<QuePosition::VECIN, 1> qInQueue_;
    TQue<QuePosition::VECIN, 1> kInQueue_;
    TQue<QuePosition::VECIN, 1> vInQueue_;
    TQue<QuePosition::VECIN, 1> gamaInQueue_;
    TQue<QuePosition::VECIN, 1> gamaKInQueue_;
    TQue<QuePosition::VECIN, 1> betaInQueue_;
    TQue<QuePosition::VECIN, 1> stateInQueue_;
    TBuf<TPosition::VECCALC> attnOutBuf_;
    TBuf<TPosition::VECCALC> stateOutBuf_;
    LocalTensor<outType> attnOutLocal_;
    LocalTensor<stateType> stateOutLocal_;
    TEventID evtVtoMte3_;
    TEventID evtMte3ToV_;
    bool initialized_ = false;
    TBuf<TPosition::VECCALC> tmpBuff;
    LocalTensor<float> qInUb;
    LocalTensor<float> kInUb;
    LocalTensor<float> vInUb;
    LocalTensor<float> gamaInUb;
    LocalTensor<float> gamaKInUb;
    LocalTensor<float> betaInUb;
    LocalTensor<float> deltaInUb;
    LocalTensor<float> broadTmpInUb;
    LocalTensor<float> attnInUb;
    LocalTensor<float> stateInUb;
    uint32_t B_;
    uint32_t T_;
    uint32_t NK_;
    uint32_t alignK_;
    uint32_t realK_;
    uint32_t NV_;
    uint32_t alignV_;
    uint32_t realV_;
    uint32_t vStep_;
    uint32_t restUbSize_;
    uint32_t nChunks_;
    uint64_t totalLoad_;
    uint64_t stateStride0_;
    uint64_t stateStride1_;
    bool hasAcceptedTokens_;
    bool hasGama_;
    bool hasGamaK_;
    bool uniformLen_;
    uint32_t firstLen_;
    uint64_t stateOutBase_[MAX_MTP];
    float gamaArr_[MAX_MTP];
    float betaArr_[MAX_MTP];
    float gama_;
    float beta_;
    float scale_;
    uint64_t blockIdx;
};
} // namespace RecurrentGatedDeltaRule
#endif
