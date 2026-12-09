/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef RECURRENT_GATED_DELTA_RULE_ARCH92_H
#define RECURRENT_GATED_DELTA_RULE_ARCH92_H

#include <cstdint>
#include "../recurrent_gated_delta_rule_common.h"
#include "../recurrent_gated_delta_rule_tiling_data.h"
#include "vf_compute.h"

namespace RecurrentGatedDeltaRule {
template <typename inputType, typename outputType, typename stateType = inputType>
class RecurrentGatedDeltaRuleKernel {
private:
    uint32_t valueHeadIdx_ = 0;
    uint32_t seqStart_ = 0; // 当前序列首个token的全局下标。
    uint32_t seqEnd_ = 0;   // 当前序列结束位置，不包含该下标。
    uint32_t initialStateSlotIdx_ = 0;
    uint64_t valueRowOffset_ = 0;
    uint32_t stateRowCount_ = 0;

    const RecurrentGatedDeltaRuleTilingData* tiling_;

    GlobalTensor<inputType> queryGlobal_;
    GlobalTensor<inputType> keyGlobal_;
    GlobalTensor<inputType> valueGlobal_;
    GlobalTensor<outputType> attentionOutputGlobal_;
    GlobalTensor<int32_t> seqLengthsGlobal_;
    GlobalTensor<int32_t> stateSlotIndicesGlobal_;
    GlobalTensor<inputType> betaGlobal_;
    GlobalTensor<stateType> initialStateGlobal_;
    GlobalTensor<float> scalarGateGlobal_;
    GlobalTensor<float> keyGateGlobal_;
    GlobalTensor<int32_t> acceptedTokenCountsGlobal_;
    GlobalTensor<stateType> stateOutputGlobal_;

    LocalTensor<uint8_t> inputLocalTensor_[DOUBLE_BUFFER];
    LocalTensor<inputType> queryInLocalTensor_[DOUBLE_BUFFER];
    LocalTensor<inputType> keyInLocalTensor_[DOUBLE_BUFFER];
    LocalTensor<inputType> valueInLocalTensor_[DOUBLE_BUFFER];
    LocalTensor<float> gateInLocalTensor_[DOUBLE_BUFFER];
    LocalTensor<float> scalarGateInLocalTensor_[DOUBLE_BUFFER];
    LocalTensor<float> statePingLocalTensor_;
    LocalTensor<float> statePongLocalTensor_;
    LocalTensor<float> queryLocalTensor_;
    LocalTensor<float> keyLocalTensor_;
    LocalTensor<float> valueLocalTensor_;
    LocalTensor<float> gateLocalTensor_;
    LocalTensor<float> reduceResultLocalTensor_;
    LocalTensor<float> deltaLocalTensor_;

    LocalTensor<stateType> stateOutputLocalTensor_[DOUBLE_BUFFER];
    LocalTensor<outputType> attentionOutputLocalTensor_;

    static constexpr event_t INPUT_SYNC_FLAG_IDS[DOUBLE_BUFFER] = {EVENT_ID3, EVENT_ID5};

    static constexpr event_t STATE_OUTPUT_FLAG_IDS[DOUBLE_BUFFER] = {EVENT_ID4, EVENT_ID7};
    static constexpr uint64_t STATE_TILE_ELEMENTS = 64 * 128;
    static constexpr uint64_t INPUT_BUFFER_BYTES = 64 * 1024;
    static constexpr uint32_t MAX_STATE_ROWS = 256;
    // 预留步长包含数据容量及bank错位间隔，单位为字节。
    static constexpr uint64_t INPUT_SLOT_BYTES = INPUT_BUFFER_BYTES + BUFFER_SIZE_BYTE_512B;
    static constexpr uint64_t INPUT_VECTOR_STRIDE_BYTES = BUFFER_SIZE_BYTE_8K + BUFFER_SIZE_BYTE_256B;
    static constexpr uint64_t UB_BLOCK_BYTES = BUFFER_SIZE_BYTE_16K + BUFFER_SIZE_BYTE_256B;
    static constexpr uint64_t STATE_SLOT_BYTES = STATE_TILE_ELEMENTS * sizeof(float) + BUFFER_SIZE_BYTE_512B;

    uint32_t bufferIdx_ = 0;
    uint32_t stateOutputIdx_ = 0;
    uint32_t alignedKeyDim_ = 0;
    uint32_t alignedValueDim_ = 0;
    uint32_t vStep_ = 0;
    uint32_t headBegin_ = 0;
    uint32_t headEnd_ = 0;
    uint64_t initialStateOffset_ = 0;
    float tokenBeta_ = 0.0f;
    DataCopyExtParams stateCopyParams_{};
    DataCopyExtParams attentionCopyParams_{};
    uint64_t stateRowOffset_ = 0;
    uint64_t attentionOffset_ = 0;
    uint64_t attentionStride_ = 0;
    uint64_t stateElements_ = 0;

public:
    __aicore__ inline RecurrentGatedDeltaRuleKernel(const RecurrentGatedDeltaRuleTilingData* tilingData);
    __aicore__ inline void Init(const RGDRInitParams& initParams);
    __aicore__ inline void Process();

private:
    // 初始化。
    __aicore__ inline void InitGlobalTensors(const RGDRInitParams& initParams);
    __aicore__ inline void InitUbBuffers();
    __aicore__ inline void InitSync();

    // 分核及序列定位。
    __aicore__ inline uint32_t ComputeTokenLoadLimit();
    __aicore__ inline void AssignHeadRange(uint32_t seqLength, uint32_t targetTokenLoad, uint32_t& allocTokenNum,
                                           uint32_t& assignedCoreIdx, uint32_t& coreIdx);
    __aicore__ inline void LoadInitStateSlot(uint32_t batchIdx);

    // 输入准备、分块和逐token计算。
    __aicore__ inline void ProcessHead(uint32_t roundsPerHead);
    __aicore__ inline void CopyInHeadQkvg();
    __aicore__ inline void PreprocessHeadQkvg();
    __aicore__ inline void CopyInStateTile();
    __aicore__ inline void PrepareStateTile();
    __aicore__ inline void LoadTokenBeta(uint64_t tokenIdx);
    __aicore__ inline void ComputeStateTile();

    // 输出参数、搬出和同步收尾。
    __aicore__ inline void InitOutputParams();
    __aicore__ inline void CopyAttentionOut(uint64_t tokenIdx);
    __aicore__ inline void CopyOutState(uint64_t tokenIdx);
    __aicore__ inline void EndSync();
};

// 计算UB对齐行宽及Dv分块步长。
template <typename inputType, typename outputType, typename stateType>
__aicore__ inline RecurrentGatedDeltaRuleKernel<inputType, outputType, stateType>::RecurrentGatedDeltaRuleKernel(
    const RecurrentGatedDeltaRuleTilingData* tilingData)
    : tiling_(tilingData)
{
    alignedKeyDim_ = Ceil(tiling_->dk, BF16_NUM_PER_BLOCK) * BF16_NUM_PER_BLOCK;
    alignedValueDim_ = Ceil(tiling_->dv, BF16_NUM_PER_BLOCK) * BF16_NUM_PER_BLOCK;
    vStep_ = static_cast<uint32_t>(STATE_TILE_ELEMENTS / alignedKeyDim_);
    if (vStep_ > MAX_STATE_ROWS) {
        vStep_ = MAX_STATE_ROWS - 1;
    }
    vStep_ = vStep_ / BF16_NUM_PER_BLOCK * BF16_NUM_PER_BLOCK;
    stateCopyParams_.blockLen = tiling_->dk * sizeof(stateType);
    stateCopyParams_.srcStride = (alignedKeyDim_ - tiling_->dk) / (BLOCK_SIZE_32B / sizeof(stateType));
    attentionCopyParams_.blockCount = 1;
    attentionStride_ = static_cast<uint64_t>(tiling_->nv) * tiling_->dv;
}

template <typename inputType, typename outputType, typename stateType>
__aicore__ inline void RecurrentGatedDeltaRuleKernel<inputType, outputType, stateType>::Init(
    const RGDRInitParams& initParams)
{
    InitGlobalTensors(initParams);
    InitUbBuffers();
    InitSync();
}

template <typename inputType, typename outputType, typename stateType>
__aicore__ inline void RecurrentGatedDeltaRuleKernel<inputType, outputType, stateType>::Process()
{
    uint32_t roundsPerHead = Ceil(tiling_->dv, vStep_);
    uint32_t coreIdx = static_cast<uint32_t>(GetBlockIdx());
    if ((uint64_t)tiling_->b * tiling_->nv == GetBlockNum()) {
        // 一核一head直接执行，不进入通用batch/head分配循环。
        uint32_t batchIdx = coreIdx / tiling_->nv;
        valueHeadIdx_ = coreIdx % tiling_->nv;
        for (uint32_t seqIdx = 0; seqIdx < batchIdx; ++seqIdx) {
            seqStart_ += seqLengthsGlobal_.GetValue(seqIdx);
        }
        seqEnd_ = seqStart_ + seqLengthsGlobal_.GetValue(batchIdx);
        LoadInitStateSlot(batchIdx);
        ProcessHead(roundsPerHead);
    } else {
        uint32_t targetTokenLoad = ComputeTokenLoadLimit();
        uint32_t allocTokenNum = 0;
        uint32_t assignedCoreIdx = 0;
        for (uint32_t batchIdx = 0; batchIdx < tiling_->b; ++batchIdx) {
            seqStart_ = seqEnd_;
            uint32_t seqLength = seqLengthsGlobal_.GetValue(batchIdx);
            seqEnd_ += seqLength;
            AssignHeadRange(seqLength, targetTokenLoad, allocTokenNum, assignedCoreIdx, coreIdx);
            if (headBegin_ < headEnd_) {
                LoadInitStateSlot(batchIdx);
                for (uint32_t headIdx = headBegin_; headIdx < headEnd_; ++headIdx) {
                    valueHeadIdx_ = headIdx;
                    ProcessHead(roundsPerHead);
                }
            }
            if (assignedCoreIdx > coreIdx) {
                break;
            }
        }
    }
    EndSync();
}

template <typename inputType, typename outputType, typename stateType>
__aicore__ inline void RecurrentGatedDeltaRuleKernel<inputType, outputType, stateType>::InitGlobalTensors(
    const RGDRInitParams& initParams)
{
    queryGlobal_.SetGlobalBuffer((__gm__ inputType*)initParams.query);
    keyGlobal_.SetGlobalBuffer((__gm__ inputType*)initParams.key);
    valueGlobal_.SetGlobalBuffer((__gm__ inputType*)initParams.value);
    scalarGateGlobal_.SetGlobalBuffer((__gm__ float*)initParams.gama);
    keyGateGlobal_.SetGlobalBuffer((__gm__ float*)initParams.gamaK);
    betaGlobal_.SetGlobalBuffer((__gm__ inputType*)initParams.beta);
    initialStateGlobal_.SetGlobalBuffer((__gm__ stateType*)initParams.initState);
    seqLengthsGlobal_.SetGlobalBuffer((__gm__ int32_t*)initParams.cuSeqlens);
    stateSlotIndicesGlobal_.SetGlobalBuffer((__gm__ int32_t*)initParams.ssmStateIndices);
    acceptedTokenCountsGlobal_.SetGlobalBuffer((__gm__ int32_t*)initParams.numAcceptedTokens);
    stateOutputGlobal_.SetGlobalBuffer((__gm__ stateType*)initParams.finalState);
    attentionOutputGlobal_.SetGlobalBuffer((__gm__ outputType*)initParams.attnOut);
}

template <typename inputType, typename outputType, typename stateType>
__aicore__ inline void RecurrentGatedDeltaRuleKernel<inputType, outputType, stateType>::InitUbBuffers()
{
    constexpr uint64_t qkvgElements = BUFFER_SIZE_BYTE_16K / sizeof(float);
    uint64_t ubBufOffset = 0;
    for (uint32_t inputIdx = 0; inputIdx < DOUBLE_BUFFER; ++inputIdx) {
        inputLocalTensor_[inputIdx] = LocalTensor<uint8_t>(TPosition::VECIN, ubBufOffset, INPUT_BUFFER_BYTES);
        ubBufOffset += INPUT_SLOT_BYTES;
        // 暂存Q/K/V/gk相位固定为2/3/0/1，与驻留区0/1/2/3错开。
        uint64_t offset = static_cast<uint64_t>(inputIdx ^ 1) * BUFFER_SIZE_BYTE_512B;
        queryInLocalTensor_[inputIdx] = inputLocalTensor_[inputIdx][offset].template ReinterpretCast<inputType>();
        offset += INPUT_VECTOR_STRIDE_BYTES;
        keyInLocalTensor_[inputIdx] = inputLocalTensor_[inputIdx][offset].template ReinterpretCast<inputType>();
        offset += INPUT_VECTOR_STRIDE_BYTES;
        valueInLocalTensor_[inputIdx] = inputLocalTensor_[inputIdx][offset].template ReinterpretCast<inputType>();
        offset += INPUT_VECTOR_STRIDE_BYTES;
        gateInLocalTensor_[inputIdx] = inputLocalTensor_[inputIdx][offset].template ReinterpretCast<float>();
        offset += BUFFER_SIZE_BYTE_16K; // g暂存在gk的最大占用区之后。
        scalarGateInLocalTensor_[inputIdx] = inputLocalTensor_[inputIdx][offset].template ReinterpretCast<float>();
    }
    // 256B切换bank，1024B重复；Q/K/V/G起点依次为bank 0/1/2/3。
    queryLocalTensor_ = LocalTensor<float>(TPosition::VECIN, ubBufOffset, qkvgElements);
    ubBufOffset += UB_BLOCK_BYTES;
    keyLocalTensor_ = LocalTensor<float>(TPosition::VECIN, ubBufOffset, qkvgElements);
    ubBufOffset += UB_BLOCK_BYTES;
    valueLocalTensor_ = LocalTensor<float>(TPosition::VECIN, ubBufOffset, qkvgElements);
    ubBufOffset += UB_BLOCK_BYTES;
    gateLocalTensor_ = LocalTensor<float>(TPosition::VECIN, ubBufOffset, qkvgElements);
    ubBufOffset += UB_BLOCK_BYTES;
    statePongLocalTensor_ = LocalTensor<float>(TPosition::VECIN, ubBufOffset, STATE_TILE_ELEMENTS);
    ubBufOffset += STATE_SLOT_BYTES;
    statePingLocalTensor_ = LocalTensor<float>(TPosition::VECIN, ubBufOffset, STATE_TILE_ELEMENTS);
    ubBufOffset += STATE_SLOT_BYTES;
    stateOutputLocalTensor_[0] =
        LocalTensor<stateType>(TPosition::VECOUT, ubBufOffset, BUFFER_SIZE_BYTE_32K / sizeof(stateType));
    ubBufOffset += STATE_SLOT_BYTES;
    stateOutputLocalTensor_[1] =
        LocalTensor<stateType>(TPosition::VECOUT, ubBufOffset, BUFFER_SIZE_BYTE_32K / sizeof(stateType));
    ubBufOffset += STATE_SLOT_BYTES + BUFFER_SIZE_BYTE_256B;
    // Delta VF读V(bank2)、p(bank1)，写Delta(bank3)；结果区先存p、后存O。
    reduceResultLocalTensor_ = LocalTensor<float>(TPosition::VECIN, ubBufOffset, BUFFER_SIZE_BYTE_1K / sizeof(float));
    ubBufOffset += BUFFER_SIZE_BYTE_1K + BUFFER_SIZE_BYTE_512B;
    deltaLocalTensor_ = LocalTensor<float>(TPosition::VECIN, ubBufOffset, BUFFER_SIZE_BYTE_1K / sizeof(float));
    ubBufOffset += BUFFER_SIZE_BYTE_1K + BUFFER_SIZE_BYTE_256B;
    attentionOutputLocalTensor_ =
        LocalTensor<outputType>(TPosition::VECOUT, ubBufOffset, BUFFER_SIZE_BYTE_16K / sizeof(outputType));
}

template <typename inputType, typename outputType, typename stateType>
__aicore__ inline void RecurrentGatedDeltaRuleKernel<inputType, outputType, stateType>::InitSync()
{
    // 首次搬入也统一Wait；未使用的初始通知由EndSync消费。
    for (uint32_t index = 0; index < DOUBLE_BUFFER; ++index) {
        SetFlag<HardEvent::V_MTE2>(INPUT_SYNC_FLAG_IDS[index]);
        SetFlag<HardEvent::MTE3_V>(STATE_OUTPUT_FLAG_IDS[index]);
    }
    SetFlag<HardEvent::MTE3_V>(EVENT_ID5);
}

// 结合最大序列长度，计算每核的token负载阈值。
template <typename inputType, typename outputType, typename stateType>
__aicore__ inline uint32_t RecurrentGatedDeltaRuleKernel<inputType, outputType, stateType>::ComputeTokenLoadLimit()
{
    uint32_t targetTokenLoad = Ceil((uint64_t)tiling_->t * tiling_->nv, GetBlockNum());
    // Li<=MAX_MTP；阈值不小于MAX_MTP时，无需再扫描最大序列长度。
    if (targetTokenLoad < MAX_MTP) {
        for (uint32_t batchIdx = 0; batchIdx < tiling_->b; ++batchIdx) {
            uint32_t seqLength = seqLengthsGlobal_.GetValue(batchIdx);
            if (seqLength > targetTokenLoad) {
                targetTokenLoad = seqLength;
            }
            if (targetTokenLoad == MAX_MTP) {
                break;
            }
        }
    }
    return targetTokenLoad;
}

// 按累加到阈值后清零的分配规则，计算当前batch属于本核的head范围。
template <typename inputType, typename outputType, typename stateType>
__aicore__ inline void RecurrentGatedDeltaRuleKernel<inputType, outputType, stateType>::AssignHeadRange(
    uint32_t seqLength, uint32_t targetTokenLoad, uint32_t& allocTokenNum, uint32_t& assignedCoreIdx, uint32_t& coreIdx)
{
    uint32_t firstCoreIdx = assignedCoreIdx;
    uint32_t firstHeadCount = Ceil(targetTokenLoad - allocTokenNum, seqLength);
    uint32_t headsPerCore = Ceil(targetTokenLoad, seqLength);
    if (tiling_->nv < firstHeadCount) {
        allocTokenNum += tiling_->nv * seqLength;
    } else {
        uint32_t remainingHeads = tiling_->nv - firstHeadCount;
        assignedCoreIdx += 1 + remainingHeads / headsPerCore;
        allocTokenNum = (remainingHeads % headsPerCore) * seqLength;
    }
    // 本核首次拿到任务前，范围成员保持初始化的0。
    if (assignedCoreIdx < coreIdx || (assignedCoreIdx == coreIdx && allocTokenNum == 0)) {
        return;
    }
    headBegin_ = coreIdx == firstCoreIdx ? 0 : firstHeadCount + (coreIdx - firstCoreIdx - 1) * headsPerCore;
    uint32_t headCount = coreIdx == firstCoreIdx ? firstHeadCount : headsPerCore;
    headEnd_ = headCount < tiling_->nv - headBegin_ ? headBegin_ + headCount : tiling_->nv;
}

// 定位当前序列的初始S槽位。
template <typename inputType, typename outputType, typename stateType>
__aicore__ inline void RecurrentGatedDeltaRuleKernel<inputType, outputType, stateType>::LoadInitStateSlot(
    uint32_t batchIdx)
{
    uint64_t initTokenIdx = seqStart_;
    if (tiling_->hasAcceptedTokens == 1) {
        initTokenIdx += acceptedTokenCountsGlobal_.GetValue(batchIdx) - 1;
    }
    initialStateSlotIdx_ = (uint32_t)stateSlotIndicesGlobal_.GetValue(initTokenIdx);
}

// 按Dv分块下发S搬入，再逐token下发计算和搬出。
template <typename inputType, typename outputType, typename stateType>
__aicore__ inline void RecurrentGatedDeltaRuleKernel<inputType, outputType, stateType>::ProcessHead(
    uint32_t roundsPerHead)
{
    CopyInHeadQkvg();
    PreprocessHeadQkvg();
    bufferIdx_ ^= 1;
    bool singleToken = seqEnd_ - seqStart_ == 1;
    valueRowOffset_ = 0;
    for (uint32_t blockIdx = 0; blockIdx < roundsPerHead; ++blockIdx) {
        uint64_t remainingRows = tiling_->dv - valueRowOffset_;
        stateRowCount_ = static_cast<uint32_t>(vStep_ < remainingRows ? vStep_ : remainingRows);
        CopyInStateTile();
        PrepareStateTile();
        if (blockIdx == 0 || !singleToken) {
            LoadTokenBeta(seqStart_);
        }
        ComputeStateTile();
        bufferIdx_ ^= 1;
        valueRowOffset_ += stateRowCount_;
    }
}

// 固定当前head，沿token方向跳过其他head，将Q/K/V及可选g、gk搬入UB。
template <typename inputType, typename outputType, typename stateType>
__aicore__ inline void RecurrentGatedDeltaRuleKernel<inputType, outputType, stateType>::CopyInHeadQkvg()
{
    uint32_t seqLength = seqEnd_ - seqStart_;
    uint32_t keyHeadIdx = valueHeadIdx_ / (tiling_->nv / tiling_->nk);
    uint64_t queryKeyOffset = (uint64_t)seqStart_ * tiling_->nk * tiling_->dk + (uint64_t)keyHeadIdx * tiling_->dk;
    WaitFlag<HardEvent::V_MTE2>(INPUT_SYNC_FLAG_IDS[bufferIdx_]);
    CopySingleMatrixNDToND(queryInLocalTensor_[bufferIdx_], queryGlobal_[queryKeyOffset], seqLength, tiling_->dk,
                           (uint64_t)tiling_->nk * tiling_->dk, alignedKeyDim_);
    CopySingleMatrixNDToND(keyInLocalTensor_[bufferIdx_], keyGlobal_[queryKeyOffset], seqLength, tiling_->dk,
                           (uint64_t)tiling_->nk * tiling_->dk, alignedKeyDim_);
    // Q/K搬入时准备V地址，V搬入后再准备gk地址。
    uint64_t valueOffset = (uint64_t)seqStart_ * tiling_->nv * tiling_->dv + (uint64_t)valueHeadIdx_ * tiling_->dv;
    CopySingleMatrixNDToND(valueInLocalTensor_[bufferIdx_], valueGlobal_[valueOffset], seqLength, tiling_->dv,
                           (uint64_t)tiling_->nv * tiling_->dv, alignedValueDim_);
    if (tiling_->hasGamaK == 1) {
        uint64_t keyGateOffset =
            (uint64_t)seqStart_ * tiling_->nv * tiling_->dk + (uint64_t)valueHeadIdx_ * tiling_->dk;
        CopySingleMatrixNDToND(gateInLocalTensor_[bufferIdx_], keyGateGlobal_[keyGateOffset], seqLength, tiling_->dk,
                               (uint64_t)tiling_->nv * tiling_->dk, alignedKeyDim_);
    }
    if (tiling_->hasGama == 1) {
        uint64_t scalarGateOffset = static_cast<uint64_t>(seqStart_) * tiling_->nv + valueHeadIdx_;
        CopySingleMatrixNDToND(scalarGateInLocalTensor_[bufferIdx_], scalarGateGlobal_[scalarGateOffset], seqLength, 1,
                               tiling_->nv, SCALAR_GATE_ROW_STRIDE);
    }

    SetFlag<HardEvent::MTE2_V>(INPUT_SYNC_FLAG_IDS[bufferIdx_]);
}

// 将Q/K/V转为FP32，缩放Q并计算exp(g+gk)，随后释放输入槽。
template <typename inputType, typename outputType, typename stateType>
__aicore__ inline void RecurrentGatedDeltaRuleKernel<inputType, outputType, stateType>::PreprocessHeadQkvg()
{
    uint32_t seqLength = seqEnd_ - seqStart_;
    WaitFlag<HardEvent::MTE2_V>(INPUT_SYNC_FLAG_IDS[bufferIdx_]);
    CastQkv(queryLocalTensor_, keyLocalTensor_, valueLocalTensor_, queryInLocalTensor_[bufferIdx_],
            keyInLocalTensor_[bufferIdx_], valueInLocalTensor_[bufferIdx_],
            static_cast<uint64_t>(seqLength) * alignedKeyDim_, static_cast<uint64_t>(seqLength) * alignedValueDim_,
            tiling_->scale);
    ComputeG(gateLocalTensor_, gateInLocalTensor_[bufferIdx_], scalarGateInLocalTensor_[bufferIdx_], tiling_->dk,
             alignedKeyDim_, seqLength, tiling_->hasGama == 1, tiling_->hasGamaK == 1);
    SetFlag<HardEvent::V_MTE2>(INPUT_SYNC_FLAG_IDS[bufferIdx_]);
}

// 按初始槽位、head及Dv行偏移，将当前初始S块搬入共享输入槽。
template <typename inputType, typename outputType, typename stateType>
__aicore__ inline void RecurrentGatedDeltaRuleKernel<inputType, outputType, stateType>::CopyInStateTile()
{
    uint64_t stateOffset = initialStateSlotIdx_ * tiling_->stateStride0 + valueHeadIdx_ * tiling_->stateStride1 +
                           valueRowOffset_ * tiling_->dk;
    LocalTensor<stateType> stateInLocalTensor = inputLocalTensor_[bufferIdx_].template ReinterpretCast<stateType>();
    WaitFlag<HardEvent::V_MTE2>(INPUT_SYNC_FLAG_IDS[bufferIdx_]);
    if (tiling_->dk == alignedKeyDim_) {
        // GM和UB行间均无空隙，合并整块传输，避免DMA逐行处理短块。
        DataCopy(stateInLocalTensor, initialStateGlobal_[stateOffset],
                 static_cast<uint64_t>(stateRowCount_) * alignedKeyDim_);
    } else {
        CopySingleMatrixNDToND(stateInLocalTensor, initialStateGlobal_[stateOffset], stateRowCount_, tiling_->dk,
                               tiling_->dk, alignedKeyDim_);
    }
    SetFlag<HardEvent::MTE2_V>(INPUT_SYNC_FLAG_IDS[bufferIdx_]);
}

// 将初始S转换或复制到FP32工作区。
template <typename inputType, typename outputType, typename stateType>
__aicore__ inline void RecurrentGatedDeltaRuleKernel<inputType, outputType, stateType>::PrepareStateTile()
{
    LocalTensor<float> stateLocalTensor = bufferIdx_ == 0 ? statePingLocalTensor_ : statePongLocalTensor_;
    WaitFlag<HardEvent::MTE2_V>(INPUT_SYNC_FLAG_IDS[bufferIdx_]);
    CopyStateToWork(stateLocalTensor, inputLocalTensor_[bufferIdx_].template ReinterpretCast<stateType>(),
                    static_cast<uint64_t>(stateRowCount_) * alignedKeyDim_);
    // VF读完才释放输入；FP32行内padding由随后的门控VF清零。
    SetFlag<HardEvent::V_MTE2>(INPUT_SYNC_FLAG_IDS[bufferIdx_]);
}

template <typename inputType, typename outputType, typename stateType>
__aicore__ inline void RecurrentGatedDeltaRuleKernel<inputType, outputType, stateType>::LoadTokenBeta(uint64_t tokenIdx)
{
    uint64_t betaOffset = tokenIdx * tiling_->nv + valueHeadIdx_;
    tokenBeta_ = Cast(betaGlobal_.GetValue(betaOffset));
}

// 沿序列依次处理token，递推更新当前Dv块的S。
template <typename inputType, typename outputType, typename stateType>
__aicore__ inline void RecurrentGatedDeltaRuleKernel<inputType, outputType, stateType>::ComputeStateTile()
{
    LocalTensor<float> stateLocalTensor = bufferIdx_ == 0 ? statePingLocalTensor_ : statePongLocalTensor_;
    for (uint64_t tokenIdx = seqStart_; tokenIdx < seqEnd_; ++tokenIdx) {
        uint64_t seqTokenIdx = tokenIdx - seqStart_;
        uint32_t stateRowCount = stateRowCount_;
        LocalTensor<float> inputStateLocalTensor = stateLocalTensor;
        if constexpr (AscendC::IsSameType<stateType, float>::value) {
            if (tokenIdx > seqStart_) {
                inputStateLocalTensor = stateOutputLocalTensor_[stateOutputIdx_ ^ 1];
            }
        }
        // S_gated[i,j] = S_old[i,j] * G[j], G[j] = exp(g + gk[j]).
        // p[i] = sum_j(S_gated[i,j] * K[j]).
        // FP32首个token读初始S，后续token读上一轮的Sout。S_gated写回工作S。
        ComputePOrO<false, AscendC::IsSameType<stateType, float>::value>(
            inputStateLocalTensor, reduceResultLocalTensor_, gateLocalTensor_[seqTokenIdx * alignedKeyDim_],
            keyLocalTensor_[seqTokenIdx * alignedKeyDim_], reduceResultLocalTensor_, stateRowCount, tiling_->dk,
            alignedKeyDim_, stateLocalTensor);
        // delta[i] = (V[i] - p[i]) * beta，先减后乘，分别按FP32舍入。
        ComputeDelta(deltaLocalTensor_, valueLocalTensor_[seqTokenIdx * alignedValueDim_ + valueRowOffset_],
                     reduceResultLocalTensor_, tokenBeta_, stateRowCount);

        LocalTensor<float> stateOutLocalTensor = stateLocalTensor;
        if constexpr (AscendC::IsSameType<stateType, float>::value) {
            // 等待MTE3搬完该UB槽的旧数据，再写入本轮Sout，供下一token读取。
            WaitFlag<HardEvent::MTE3_V>(STATE_OUTPUT_FLAG_IDS[stateOutputIdx_]);
            stateOutLocalTensor = stateOutputLocalTensor_[stateOutputIdx_];
        }
        // S_new[i,j] = S_gated[i,j] + delta[i] * K[j].
        // O[i] = sum_j(S_new[i,j] * Q[j])，Q已在预处理中乘scale。
        // FP32新S直接写Sout；BF16先写FP32工作S，再转换输出。
        ComputePOrO<true, AscendC::IsSameType<stateType, float>::value>(
            stateLocalTensor, reduceResultLocalTensor_, keyLocalTensor_[seqTokenIdx * alignedKeyDim_],
            queryLocalTensor_[seqTokenIdx * alignedKeyDim_], deltaLocalTensor_, stateRowCount, tiling_->dk,
            alignedKeyDim_, stateOutLocalTensor);

        // 每个Dv块的首个token在CopyAttentionOut中初始化stateElements_，BF16的S转换依赖这个长度。
        CopyAttentionOut(tokenIdx);
        if constexpr (!AscendC::IsSameType<stateType, float>::value) {
            WaitFlag<HardEvent::MTE3_V>(STATE_OUTPUT_FLAG_IDS[stateOutputIdx_]);
            Cast(stateOutputLocalTensor_[stateOutputIdx_], stateLocalTensor, RoundMode::CAST_RINT, stateElements_);
        }
        CopyOutState(tokenIdx);
        SetFlag<HardEvent::MTE3_V>(STATE_OUTPUT_FLAG_IDS[stateOutputIdx_]);
        stateOutputIdx_ ^= 1;
        if (tokenIdx + 1 < seqEnd_) {
            LoadTokenBeta(tokenIdx + 1);
        }
    }
}

// 首个token的VF下发后，准备当前Dv块的搬出参数与O起点。
template <typename inputType, typename outputType, typename stateType>
__aicore__ inline void RecurrentGatedDeltaRuleKernel<inputType, outputType, stateType>::InitOutputParams()
{
    stateRowOffset_ = valueHeadIdx_ * tiling_->stateStride1 + valueRowOffset_ * tiling_->dk;
    initialStateOffset_ = initialStateSlotIdx_ * tiling_->stateStride0 + stateRowOffset_;
    stateCopyParams_.blockCount = stateRowCount_;
    attentionCopyParams_.blockLen = stateRowCount_ * sizeof(outputType);
    attentionOffset_ = seqStart_ * attentionStride_ + (uint64_t)valueHeadIdx_ * tiling_->dv + valueRowOffset_;
    stateElements_ = static_cast<uint64_t>(alignedKeyDim_) * stateRowCount_;
}

// 将当前Dv块的S写回GM。单token写初始槽，多token按当前token的槽位索引写回。
template <typename inputType, typename outputType, typename stateType>
__aicore__ inline void RecurrentGatedDeltaRuleKernel<inputType, outputType, stateType>::CopyOutState(uint64_t tokenIdx)
{
    SetFlag<HardEvent::V_MTE3>(STATE_OUTPUT_FLAG_IDS[stateOutputIdx_]);
    uint64_t stateOffset = initialStateOffset_;
    if (seqEnd_ - seqStart_ > 1) {
        uint32_t stateSlot = (uint32_t)stateSlotIndicesGlobal_.GetValue(tokenIdx);
        stateOffset = stateSlot * tiling_->stateStride0 + stateRowOffset_;
    }
    WaitFlag<HardEvent::V_MTE3>(STATE_OUTPUT_FLAG_IDS[stateOutputIdx_]);
    DataCopyPad(stateOutputGlobal_[stateOffset], stateOutputLocalTensor_[stateOutputIdx_], stateCopyParams_);
}

template <typename inputType, typename outputType, typename stateType>
__aicore__ inline void RecurrentGatedDeltaRuleKernel<inputType, outputType, stateType>::CopyAttentionOut(
    uint64_t tokenIdx)
{
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
    Cast(attentionOutputLocalTensor_, reduceResultLocalTensor_, RoundMode::CAST_RINT, stateRowCount_);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID5);
    if (tokenIdx == seqStart_) {
        InitOutputParams();
    }
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID5);
    DataCopyPad(attentionOutputGlobal_[attentionOffset_], attentionOutputLocalTensor_, attentionCopyParams_);
    attentionOffset_ += attentionStride_;
    SetFlag<HardEvent::MTE3_V>(EVENT_ID5);
}

template <typename inputType, typename outputType, typename stateType>
__aicore__ inline void RecurrentGatedDeltaRuleKernel<inputType, outputType, stateType>::EndSync()
{
    // 消费最后一次释放或初始化时发出的通知，包含空任务和未使用的Pong。
    for (uint32_t index = 0; index < DOUBLE_BUFFER; ++index) {
        WaitFlag<HardEvent::V_MTE2>(INPUT_SYNC_FLAG_IDS[index]);
        WaitFlag<HardEvent::MTE3_V>(STATE_OUTPUT_FLAG_IDS[index]);
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
}

} // namespace RecurrentGatedDeltaRule
#endif
