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
 * \file mhc_pre_backward_kernel.h
 * \brief
 */

#ifndef __mhc_pre_backward_KERNEL_H_
#define __mhc_pre_backward_KERNEL_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "mhc_pre_backward_utils.h"
#include "mhc_pre_backward_schedule_constants.h"
#include "mhc_pre_backward_cube_compute.h"

namespace MhcPreBackward {

using namespace AscendC;
using namespace MhcPreBackwardUtils;

template <class T, class P, bool USE_HF32>
class MhcPreBackwardKernel {
    static constexpr uint32_t ALPHA_RES_LANES = 64U;

public:
    __aicore__ inline MhcPreBackwardKernel() = default;
    __aicore__ inline void Init(InitParams initParams);
    __aicore__ inline void Process();

private:
    __aicore__ inline void InitGlobalBuffersAndTiling(InitParams initParams);
    __aicore__ inline void InitUBAndAIVBuffers(InitParams initParams);
    __aicore__ inline void InitNdPartition();
    __aicore__ inline void ProcessBsWave();
    __aicore__ inline void ProduceBsWave(uint32_t wave);
    __aicore__ inline void ProduceBsWaveRows(uint32_t wave, uint32_t row);
    __aicore__ inline void PreProcessBsWave(LocalTensor<P>& output, uint64_t begin, uint64_t end,
                                            uint32_t scratchOffset);
    __aicore__ inline void ProcessBsWave4FP32(uint64_t bsStart);
    __aicore__ inline void PublishBsWaveAndWaitAck();
    __aicore__ inline void NotifyBsWaveReady();
    __aicore__ inline void WaitBsWaveAck();
    __aicore__ inline void QueueBsWaveReady();
    __aicore__ inline uint32_t HeadIndex(uint32_t nd) const;
    __aicore__ inline uint32_t HeadColumn(uint32_t nd) const;
    __aicore__ inline void MergeGammaPartials();
    struct V2RowSlice {
        // 当前 AIV 在一个 C0 分片内负责的物理行与有效行。
        uint32_t tile;
        uint32_t part;
        uint32_t row;
        uint32_t copyRows;
        uint32_t validRows;
        bool lastPart;
        // 梯度槽的取得和出队发生在偏移为零的行片，releaseGrad 标记最终消费者。
        uint32_t gradSlot;
        uint32_t gradOffset;
        uint32_t gradRows;
        bool releaseGrad;
    };
    template <uint16_t cols>
    __aicore__ inline V2RowSlice GetV2RowSlice(uint32_t bsRows, uint32_t paddedRows, uint32_t chunk,
                                               bool pairGrad) const;
    template <uint16_t cols>
    __aicore__ inline void PrefetchV2Rows(uint32_t nd, uint64_t bsStart, uint32_t headColumn, const V2RowSlice& slice);
    template <uint16_t cols, bool hasGamma = true>
    __aicore__ inline void ProcessV2Rows(uint32_t nd, uint64_t bsStart, uint32_t bsRows, LocalTensor<P>& sum,
                                         bool reuseRowCoefficients);
    template <bool hasGamma>
    __aicore__ inline void ProcessV2RowsByWidth(uint32_t nd, uint32_t cols, uint64_t bsStart, uint32_t bsRows,
                                                LocalTensor<P>& sum, bool reuseRowCoefficients);

    __aicore__ inline void ProcessV0Main();
    __aicore__ inline void ProcessV0MainLoop(uint64_t vecRunTimes, float alphaPre, float alphaPost, float alphaComb,
                                             LocalTensor<P>& sumBuf, uint32_t scratchOffset);
    __aicore__ inline void ProcessV0MainAlphaReduce(LocalTensor<P>& sumBuf, uint32_t coreId);
    __aicore__ inline void LoadV0Rows(uint64_t row, uint32_t rows, uint32_t copySizeD, LocalTensor<T>& xInput);
    __aicore__ inline void PreProcessV0Impl(LocalTensor<P>& hPreGradBuf, uint64_t runBSStart, uint64_t runBSEnd);
    __aicore__ inline void AllocV0V1Buffers(uint64_t runBSStart, uint64_t runBSEnd, V0V1Buffers<P>& buffers,
                                            uint32_t scratchOffset);
    __aicore__ inline void ProcessV0(uint64_t runBSStart, uint64_t runBSEnd, V0V1Buffers<P>& buffers, float alphaPre,
                                     float alphaPost, float alphaComb);
    __aicore__ inline void ProcessV1(uint64_t runBSStart, uint64_t runBSEnd, V0V1Buffers<P>& buffers,
                                     uint64_t vecRuntimesId, LocalTensor<P>& sumBuf);
    __aicore__ inline void AIV02Process(V0V1Buffers<P>& buffers, LocalTensor<P>& hMixGradBuf, uint64_t currentDealBsNum,
                                        float alphaPre, float alphaPost, float alphaComb);
    __aicore__ inline void ComputeInvRmsCoeff(LocalTensor<P>& invRms, LocalTensor<P>& coeff, uint32_t rows);
    __aicore__ inline void ProcessC0C1Pipeline();
    __aicore__ inline void SetCubeHf32Rounding(AscendC::HF32TransMode mode);
    __aicore__ inline void ProcessC0(uint32_t offsetND, uint32_t currentNDBlock, uint64_t offsetBS,
                                     uint32_t currentBSBlock);
    __aicore__ inline void ProcessC1(uint32_t offsetND, uint32_t currentNDBlock, uint64_t offsetBS,
                                     uint32_t currentBSBlock);

    __aicore__ inline void ProcessV2Pipeline(bool reduceBiasBeforeV2);
    __aicore__ inline void ProcessV2NdMajor();
    __aicore__ inline void ProcessV2BsMajor();
    __aicore__ inline void FinishHf32Gamma();
    __aicore__ inline void WriteGammaPartials(uint32_t nd, uint32_t cols, uint32_t vecIdx, const LocalTensor<P>& sum);
    struct OrdinaryTile {
        uint32_t nd;
        uint32_t cols;
        uint64_t bs;
        uint32_t rows;
    };
    __aicore__ inline bool AdvanceOrdinaryTile(OrdinaryTile& tile) const;
    __aicore__ inline void ProcessV2(uint32_t nd, uint32_t cols, uint64_t bsStart, uint32_t bsRows, LocalTensor<P>& sum,
                                     bool reuseRowCoefficients = false);
    __aicore__ inline void DrainV2C1Copies();
    __aicore__ inline void WaitV2C1CopySlot(uint32_t slot);

    __aicore__ inline void ProcessV3();
    __aicore__ inline void MergePhiPartials();
    __aicore__ inline void RestoreFullReductionQueues();
    __aicore__ inline void PrepareAlphaResDualPartials(bool dphiReady = false);
    __aicore__ inline void ProcessAlphaResDualPartials(uint64_t start, uint64_t end, LocalTensor<P> prefetchedPhi,
                                                       bool usePrefetchedPhi, bool writeLanePartials);
    template <uint32_t LANES, bool USE_TREE>
    __aicore__ inline void VFReduceAlphaResDualLanes(__ubuf__ P* stateAddr, __ubuf__ P* outputAddr);
    __aicore__ inline LocalTensor<P> ReduceV3AlphaPrePost();
    template <bool PRELOADED = false, bool PRE_POST_REDUCED = false>
    __aicore__ inline void ProcessV3AlphaGrad(LocalTensor<P> alphaGradInLocal = {},
                                              LocalTensor<P> alphaGradOutLocal = {});
    template <bool PRELOADED = false>
    __aicore__ inline void ProcessV3BiasGrad(LocalTensor<P> biasGradInLocal = {});

    __aicore__ inline void VFDoPreProcessV0(__ubuf__ P* hPreGradAddr, __ubuf__ T* xB16InAddr,
                                            __ubuf__ T* gradHInB16InAddr, uint16_t curLenN, uint32_t lenD, uint64_t i,
                                            uint32_t j, uint64_t runBSStart);
    __aicore__ inline void VFDoPreProcessV0Hf32(__ubuf__ P* dstAddr, __ubuf__ T* xB16InAddr,
                                                __ubuf__ T* gradHInB16InAddr, uint16_t curLenN, uint32_t lenD);
    __aicore__ inline void VFDoPreProcessV0Rows(__ubuf__ P* hPreGradAddr, __ubuf__ T* xB16InAddr,
                                                __ubuf__ T* gradHInB16InAddr, uint32_t rows, uint32_t lenD,
                                                uint32_t rowStart);
    template <uint32_t firstHeads = 4U>
    __aicore__ inline void VFDoPreProcessV0RowsN4(__ubuf__ P* hPreGradAddr, __ubuf__ T* xB16InAddr,
                                                  __ubuf__ T* gradHInB16InAddr, uint32_t rows, uint32_t lenD,
                                                  uint32_t rowStart, __ubuf__ T* tailHeadsAddr = nullptr);
    template <bool RECOVER_UPPER_GRID>
    __aicore__ inline void VFDoV0HPreGrad(__ubuf__ P* hPreBufS1Addr, __ubuf__ P* hPreAddr, __ubuf__ P* gradHInAddr,
                                          uint32_t totalElem);
    __aicore__ inline void VFDoV0ProcessGradHPost(__ubuf__ P* hPostIn, __ubuf__ P* gradHPostIn,
                                                  __ubuf__ P* gradHPostOut, uint32_t stepLen);
    __aicore__ inline void VFDoV1Process(__ubuf__ P* gradHMix, __ubuf__ P* gradInvRmsOut, __ubuf__ P* gradAlphaOut,
                                         __ubuf__ P* gatherIn, __ubuf__ P* hMixIn, __ubuf__ P* invRmsIn,
                                         uint32_t dealBSSize);
    __aicore__ inline void ProcessV1Bias(V0V1Buffers<P>& buffers, uint32_t curBSSize, uint64_t vecRuntimesId);
    template <bool HAS_PREVIOUS = false>
    __aicore__ inline void VFDoV1ProcessBiasGradForN4N6(__ubuf__ P* outBufDst, __ubuf__ P* gatherFusion,
                                                        uint32_t curBSSize, __ubuf__ P* state = nullptr);
    template <bool FIRST, bool LAST>
    __aicore__ inline void VFAccumulatePreBias(__ubuf__ P* state, __ubuf__ P* finalSum, __ubuf__ P* rows,
                                               uint32_t rowCount);
    __aicore__ inline void VFDoV1ProcessBiasGradForN8(__ubuf__ P* outBufDst, __ubuf__ P* gatherFusion,
                                                      uint32_t curBSSize);

    template <bool hasGradXPost, uint16_t cols, bool hasGamma>
    __aicore__ inline void VFDoV2CompactFused(__ubuf__ T* outputAddr, __ubuf__ P* c1InputAddr, __ubuf__ T* xAddr,
                                              __ubuf__ T* hInAddr, __ubuf__ T* postAddr, __ubuf__ P* c0Addr,
                                              __ubuf__ P* hPreAddr, __ubuf__ P* invRmsAddr, __ubuf__ P* gammaAddr,
                                              __ubuf__ P* sumAddr, uint32_t validRows, uint32_t secondHeadOffset);
    __aicore__ inline void VFDoHf32Gamma(__ubuf__ P* u, __ubuf__ P* phi, __ubuf__ P* gamma, __ubuf__ P* gradGamma,
                                         uint32_t cols, uint32_t fusionRows);

    template <uint32_t COLS = ALPHA_GRAD_PADDING>
    __aicore__ inline void VFDoV3ProcessAlphaGrad(__ubuf__ P* alphaGradOut, __ubuf__ P* alphaGradIn);
    __aicore__ inline void AccumulateAlphaResidual(LocalTensor<P>& state, LocalTensor<P>& gather, LocalTensor<P>& mix,
                                                   LocalTensor<P>& inv, uint32_t rows);
    __aicore__ inline void ReduceAlphaResidual(__ubuf__ P* output, __ubuf__ P* partials);
    __aicore__ inline void ProcessResidualGroupPartial();
    __aicore__ inline void VFReduceResidualGroups(__ubuf__ P* output, __ubuf__ P* partials);
    __aicore__ inline bool UseResidualGroups() const
    {
        return !USE_HF32 && fullWaveRoute_ && N_ == 4U && vecCoreNum_ == FP32_WAVE_RESIDUAL_CORES &&
               totalLength_ >= FP32_WAVE_RESIDUAL_MIN_TOKENS && totalLength_ <= FP32_WAVE_RESIDUAL_MAX_TOKENS &&
               (totalLength_ % 1024U == 0U || totalLength_ % BS_BLOCK_SIZE != 0U);
    }
    __aicore__ inline uint32_t ResidualGroupLength() const
    {
        const uint64_t length = totalLength_ * 16U;
        // 四头每个 token 有 16 个乘积，沿用 24576 token 及以下预留四个核的分组策略。
        const uint32_t target = totalLength_ <= 24576U ? vecCoreNum_ - 4U : vecCoreNum_;
        if (totalLength_ % BS_BLOCK_SIZE != 0U) {
            return static_cast<uint32_t>(CeilDiv(length, uint64_t(target) * 8U) * 8U);
        }
        return static_cast<uint32_t>((length / target / 8U) * 8U);
    }

    __aicore__ inline bool UsePhiPartials() const
    {
        return !USE_HF32 && CeilDiv(totalLength_, uint64_t(mmConfigC1_.l1K)) > MAX_PHI_ACCUMULATION_SLICES;
    }
    __aicore__ inline event_t GetV2C1CopyEvent(uint32_t slot) const
    {
        return slot == 0U ? EVENT_ID4 : EVENT_ID5;
    }
    MhcPreBackwardCubeCompute<USE_HF32> cubeCompute_;
    MMConfig mmConfigC0_;
    MMConfig mmConfigC1_;
    uint64_t totalLength_;
    uint32_t vecCoreNum_;
    uint64_t dealStartBS_;
    uint64_t dealEndBS_;
    uint32_t usedVecCoreNum_;
    uint32_t D_;
    uint32_t dReciprocal_;
    uint32_t N_;
    uint32_t fusionSize_;
    float hcEps_;

    uint32_t blockIdx_;
    uint32_t nD_;
    uint32_t v1UsedCubeCoreNum_;
    uint32_t dealStartND_;
    uint32_t dealEndND_;

    GlobalTensor<T> xGm_;                 // 输入 x
    GlobalTensor<P> phiGm_;               // 输入 phi
    GlobalTensor<P> alphaGm_;             // 输入 alpha
    GlobalTensor<P> gammaGm_;             // 输入 gamma
    GlobalTensor<T> gradHInGm_;           // 输入 grad_h_in
    GlobalTensor<P> gradHPostGm_;         // 输入 grad_h_post
    GlobalTensor<P> gradHResGm_;          // 输入 grad_h_res
    GlobalTensor<T> gradXPostOptionalGm_; // 可选输入 grad_x_post_optional（GM）
    GlobalTensor<P> invRmsGm_;            // 前向预计算 inv_rms
    GlobalTensor<P> hMixGm_;              // 前向预计算 h_mix
    GlobalTensor<P> hPreGm_;              // 前向预计算 h_pre
    GlobalTensor<P> hPostGm_;             // 前向输出 h_post
    GlobalTensor<P> workSpaceGm_;
    WorkspaceBuffer workspaceBuf_; // Workspace 管理接口

    GlobalTensor<T> xGradGm_;     // 输出 grad_x
    GlobalTensor<P> gradPhiGm_;   // 输出 grad_phi
    GlobalTensor<P> alphaGradGm_; // 输出 grad_alpha
    GlobalTensor<P> gradBiasGm_;  // 输出 grad_bias
    GlobalTensor<P> gammaGradGm_; // 输出 grad_gamma

    TPipe* pipe_;
    const MhcPreBackwardTilingData* tiling_;
    TQue<QuePosition::VECIN, 0> vecInQueue0_;
    TQue<QuePosition::VECOUT, 1> vecOutQueue1_;
    TQue<QuePosition::VECIN, 1> vecInQueue1_;
    TQue<QuePosition::VECOUT, 1> vecOutQueueSmall_;

    static constexpr uint32_t PRE_BIAS_STATE_STRIDE = 64U;
    static constexpr uint32_t PRE_BIAS_STATE_BYTES = 2U * PRE_BIAS_STATE_STRIDE * sizeof(P);
    TBuf<TPosition::VECCALC> fp32TBuf_;
    TBuf<TPosition::VECCALC> waveCoeffTBuf_;
    TBuf<TPosition::VECCALC> preBiasStateTBuf_;
    uint32_t v0v1ScratchBytes_{DIRECT_CV_SCRATCH_BYTES};
    TBuf<TPosition::VECCALC> c0ResultTBuf_;
    bool c1CopyPending_[DOUBLE_BUFFER]{false, false};
    bool ordinaryBsMajor_{false};
    uint32_t ordinaryGammaStateOffset_{0U};
    LocalTensor<T> v2InputSlots_[DOUBLE_BUFFER];

    uint32_t hPreMaxBufLen_;
    uint32_t hPostMaxBufLen_;
    uint32_t gradHResBufLen_;
    uint32_t gradHPostOffset_;
    uint32_t hMixOffset_;
    uint32_t hFusionBufLen_;
    uint32_t vecDealChunk_;
    uint32_t v0XQueueBytes_{UB_MAIN_QUEUE_SLOT_BYTES};
    uint32_t v0GradQueueBytes_{UB_MAIN_QUEUE_SLOT_BYTES};

    uint16_t eleNumPerVf_;
    bool fullWaveRoute_{false};
    bool keepWaveCoefficients_{false};
    bool compensatePreBias_{false};
    uint32_t prologueWaveIndex_{0};
    uint64_t waveProducerRows_{0};
    float waveAlphaPre_{0};
    float waveAlphaPost_{0};
    float waveAlphaComb_{0};
    static constexpr uint32_t WAVE_BIAS_STATE_BYTES = ALPHA_GRAD_PADDING * sizeof(P);
    bool carryWaveBias_{false};
    bool withGamma_;
    bool withGradXPost_;
    float scaleMean_;
};

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::Init(InitParams initParams)
{
    InitGlobalBuffersAndTiling(initParams);
    InitUBAndAIVBuffers(initParams);
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::InitGlobalBuffersAndTiling(InitParams initParams)
{
    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(initParams.x));
    xGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    phiGm_.SetGlobalBuffer(reinterpret_cast<__gm__ P*>(initParams.phi));
    phiGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_PERSISTENT);
    alphaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ P*>(initParams.alpha));
    gradHInGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(initParams.grad_h_in));
    gradHPostGm_.SetGlobalBuffer(reinterpret_cast<__gm__ P*>(initParams.grad_h_post));
    gradHResGm_.SetGlobalBuffer(reinterpret_cast<__gm__ P*>(initParams.grad_h_res));
    invRmsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ P*>(initParams.inv_rms));
    hMixGm_.SetGlobalBuffer(reinterpret_cast<__gm__ P*>(initParams.h_mix));
    hPreGm_.SetGlobalBuffer(reinterpret_cast<__gm__ P*>(initParams.h_pre));
    hPostGm_.SetGlobalBuffer(reinterpret_cast<__gm__ P*>(initParams.h_post));
    xGradGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(initParams.grad_x));
    xGradGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    gradPhiGm_.SetGlobalBuffer(reinterpret_cast<__gm__ P*>(initParams.grad_phi));
    alphaGradGm_.SetGlobalBuffer(reinterpret_cast<__gm__ P*>(initParams.grad_alpha));
    gradBiasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ P*>(initParams.grad_bias));
    workSpaceGm_.SetGlobalBuffer(reinterpret_cast<__gm__ P*>(initParams.workspace));
    withGamma_ = (initParams.gamma != nullptr);
    withGradXPost_ = (initParams.grad_x_post_optional != nullptr);
    if (withGradXPost_) {
        gradXPostOptionalGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(initParams.grad_x_post_optional));
        gradXPostOptionalGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    }
    if (withGamma_) {
        gammaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ P*>(initParams.gamma));
        gammaGradGm_.SetGlobalBuffer(reinterpret_cast<__gm__ P*>(initParams.grad_gamma));
    }
    tiling_ = initParams.tilingData;
    mmConfigC0_ = tiling_->mmConfigC0;
    mmConfigC1_ = tiling_->mmConfigC1;
    nD_ = static_cast<uint32_t>(tiling_->nD);
    D_ = static_cast<uint32_t>(tiling_->D);
    dReciprocal_ = tiling_->dReciprocal;
    N_ = static_cast<uint32_t>(tiling_->N);
    fusionSize_ = static_cast<uint32_t>(tiling_->fusionSize);
    totalLength_ = tiling_->totalLength;
    hcEps_ = tiling_->hcEps;
    vecCoreNum_ = tiling_->vecCoreNum;
    scaleMean_ = (nD_ > 0) ? (1.0f / nD_) : 0.0f;
    eleNumPerVf_ = GetVRegSize() / sizeof(P);
    workspaceBuf_.Init(totalLength_, fusionSize_, vecCoreNum_);
    blockIdx_ = GetBlockIdx();
    InitNdPartition();
    fullWaveRoute_ = !USE_HF32 && tiling_->fullWaveRoute != 0U;
    compensatePreBias_ = tiling_->compensatePreBias != 0U;
    ordinaryGammaStateOffset_ = tiling_->gammaStateOffset;
    const uint32_t ordinaryColumns = dealStartND_ < dealEndND_ ? dealEndND_ - dealStartND_ : 0U;
    const uint32_t ordinaryTiles = CeilDiv(ordinaryColumns, uint32_t(ND_BLOCK_SIZE));
    ordinaryBsMajor_ = !fullWaveRoute_ && ordinaryColumns > 0U &&
                       ordinaryColumns % (ND_BLOCK_SIZE / NUMBER_TWO) == 0U &&
                       ordinaryTiles <= tiling_->bsMajorMaxTiles;
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::InitUBAndAIVBuffers(InitParams initParams)
{
    vecDealChunk_ = tiling_->vecDealChunk;
    carryWaveBias_ = tiling_->carryWaveBias != 0U;
    hPreMaxBufLen_ = vecDealChunk_ * N_;
    hPostMaxBufLen_ = hPreMaxBufLen_;
    hMixOffset_ = (hPreMaxBufLen_ + hPostMaxBufLen_) * sizeof(P);
    gradHPostOffset_ = hPreMaxBufLen_ * sizeof(P);
    gradHResBufLen_ = vecDealChunk_ * N_ * N_;
    hFusionBufLen_ = hPreMaxBufLen_ + hPostMaxBufLen_ + gradHResBufLen_;
    pipe_ = initParams.tPipeIn;
    if ASCEND_IS_AIC {
        cubeCompute_.Init(pipe_, tiling_);
    }
    if ASCEND_IS_AIV {
        v0XQueueBytes_ = tiling_->v0XQueueBytes;
        keepWaveCoefficients_ = tiling_->keepWaveCoefficients != 0U;
        v0GradQueueBytes_ = tiling_->v0GradQueueBytes;
        const uint32_t outputSlot = tiling_->v2OutputSlotBytes;
        pipe_->InitBuffer(vecInQueue0_, DOUBLE_BUFFER, v0XQueueBytes_);
        if (keepWaveCoefficients_) {
            pipe_->InitBuffer(waveCoeffTBuf_, BS_BLOCK_SIZE * (N_ + 1U) * sizeof(P));
        }
        pipe_->InitBuffer(vecOutQueue1_, DOUBLE_BUFFER, outputSlot);
        pipe_->InitBuffer(vecInQueue1_, DOUBLE_BUFFER, v0GradQueueBytes_);
        if (fullWaveRoute_) {
            // 队列占用 0~64 KiB，C0 结果占用 64~192 KiB，small/TBuf 占用 192~248 KiB。
            // 沿用原 compact V2 布局，适用于所有 wave。
            pipe_->InitBuffer(c0ResultTBuf_, tiling_->v2C0ResultBytes);
        }
        pipe_->InitBuffer(vecOutQueueSmall_, 1, UB_SMALL_QUEUE_BYTES);
        pipe_->InitBuffer(fp32TBuf_, tiling_->v0v1ScratchBytes);
        v0v1ScratchBytes_ = tiling_->v0v1ScratchBytes;
        if (compensatePreBias_) {
            pipe_->InitBuffer(preBiasStateTBuf_, PRE_BIAS_STATE_BYTES);
        }
        const uint64_t rowsPerCore = V0RowsPerCore(totalLength_, vecCoreNum_, USE_HF32);
        usedVecCoreNum_ = static_cast<uint32_t>(Min(CeilDiv(totalLength_, rowsPerCore), uint64_t(vecCoreNum_)));
        dealStartBS_ = rowsPerCore * blockIdx_;
        dealEndBS_ = dealStartBS_ + rowsPerCore;
        if (dealEndBS_ > totalLength_ || blockIdx_ == usedVecCoreNum_ - 1) {
            dealEndBS_ = totalLength_;
        }
    }
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::InitNdPartition()
{
    const uint32_t columnsPerCube = NdColumnsPerCore(nD_, GetBlockNum());
    v1UsedCubeCoreNum_ = CeilDiv(nD_, columnsPerCube);
    uint32_t cubeId = blockIdx_;
    if ASCEND_IS_AIV {
        cubeId = uint32_t(blockIdx_ / VEC_DEAL_VECIDX_DIV);
    }
    dealStartND_ = columnsPerCube * cubeId;
    dealEndND_ = dealStartND_ + columnsPerCube;
    if (dealEndND_ > nD_) {
        dealEndND_ = nD_;
    }
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::Process()
{
    if ASCEND_IS_AIC {
        if (blockIdx_ < v1UsedCubeCoreNum_ && dealStartND_ < dealEndND_) {
            const uint32_t columns = dealEndND_ - dealStartND_;
            cubeCompute_.PreparePhiForC0(mmConfigC0_, phiGm_[dealStartND_], Min(ND_BLOCK_SIZE, columns), fusionSize_,
                                         nD_, fullWaveRoute_ || ordinaryBsMajor_, 0U);
        }
    }
    if constexpr (!USE_HF32) {
        if (fullWaveRoute_) {
            ProcessBsWave();
            return;
        }
    }
    if ASCEND_IS_AIV {
        // 对每个 head 和每种分块模式，先累加 D 通道再做归约。
        ProcessV0Main();
    }

    SyncAll<false>();

    if ASCEND_IS_AIC {
        ProcessC0C1Pipeline();
    }

    bool splitV3 = false;
    bool earlyAlphaPrePost = false;
    LocalTensor<P> alphaGradOutLocal;
    const uint32_t alphaCore = GetBlockNum() - 1U;
    if ASCEND_IS_AIV {
        if constexpr (!USE_HF32) {
            splitV3 = tiling_->splitV3 != 0U;
        }
        ProcessV2Pipeline(splitV3 && blockIdx_ == vecCoreNum_ - 1U);
        if constexpr (!USE_HF32) {
            earlyAlphaPrePost = splitV3 && blockIdx_ == alphaCore && totalLength_ > 4U * BS_BLOCK_SIZE && N_ == 4U;
            if (earlyAlphaPrePost) {
                alphaGradOutLocal = ReduceV3AlphaPrePost();
            }
        }
    }

    if constexpr (USE_HF32) {
        if (withGamma_) {
            PipeBarrier<PIPE_ALL>();
            SyncAll<false>();
            if ASCEND_IS_AIV {
                FinishHf32Gamma();
            }
        }
    } else {
        const bool mergeGammaPartials = withGamma_;
        if (mergeGammaPartials || UsePhiPartials()) {
            PipeBarrier<PIPE_ALL>();
            SyncAll<false>();
            if ASCEND_IS_AIV {
                if (UsePhiPartials()) {
                    MergePhiPartials();
                }
                if (mergeGammaPartials) {
                    MergeGammaPartials();
                }
            }
        }
    }

    PrepareAlphaResDualPartials();
    if ASCEND_IS_AIV {
        if (blockIdx_ == alphaCore) {
            if (earlyAlphaPrePost) {
                ProcessV3AlphaGrad<false, true>({}, alphaGradOutLocal);
            } else if (splitV3) {
                ProcessV3AlphaGrad();
            } else {
                ProcessV3();
            }
        }
    }
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::VFDoPreProcessV0(
    __ubuf__ P* hPreGradAddr, __ubuf__ T* xB16InAddr, __ubuf__ T* gradHInB16InAddr, uint16_t curLenN, uint32_t lenD,
    uint64_t i, uint32_t j, uint64_t runBSStart)
{
    uint16_t eleNumPerVf = 64;
    uint16_t dLoopCnt = (lenD + eleNumPerVf - 1) / eleNumPerVf;
    __VEC_SCOPE__
    {
        Reg::RegTensor<P> sumReg;
        uint32_t offset = static_cast<uint32_t>((i - runBSStart) * N_ + j);
        for (uint16_t offsetN = 0; offsetN < curLenN; offsetN++) { // 输入形状：x为[curLenN, lenD]，hinGrad为[1, lenD]。
            Reg::Duplicate(sumReg, 0.0f);
            uint32_t curLenD = lenD;
            Reg::RegTensor<T> xInB16Reg, gradHInB16InReg;
            Reg::RegTensor<P> xFp32Reg, gradHInFp32Reg, mulReg, tmpSumPerVfReg;
            for (uint16_t vfBlockIdx = 0; vfBlockIdx < dLoopCnt; vfBlockIdx++) {
                Reg::MaskReg mask = Reg::UpdateMask<P>(curLenD);

                Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(
                    xInB16Reg, xB16InAddr + offsetN * lenD + vfBlockIdx * eleNumPerVf);
                Reg::Cast<float, T, ctHalf2Fp32Zero>(xFp32Reg, xInB16Reg, mask);

                Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(gradHInB16InReg,
                                                                  gradHInB16InAddr + vfBlockIdx * eleNumPerVf);
                Reg::Cast<float, T, ctHalf2Fp32Zero>(gradHInFp32Reg, gradHInB16InReg, mask);

                Reg::Mul(mulReg, xFp32Reg, gradHInFp32Reg, mask); // 乘积寄存器每次处理64个元素。
                Reg::Reduce<Reg::ReduceType::SUM>(tmpSumPerVfReg, mulReg,
                                                  mask); // 每个vfBlockIdx循环的临时求和，每64个元素的和
                Reg::Add(sumReg, sumReg, tmpSumPerVfReg, mask); // D方向上的reduceSum
            }
            uint32_t bufIdx = offset + offsetN;
            Reg::Store(hPreGradAddr + bufIdx, sumReg, 1);
        }
    }
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::VFDoPreProcessV0Hf32(__ubuf__ P* dstAddr,
                                                                                  __ubuf__ T* xB16InAddr,
                                                                                  __ubuf__ T* gradHInB16InAddr,
                                                                                  uint16_t curLenN, uint32_t lenD)
{
    constexpr uint16_t elementsPerVector = 64U;
    uint16_t dLoopCnt = (lenD + elementsPerVector - 1U) / elementsPerVector;
    uint16_t pairCount = curLenN / NUMBER_TWO;
    __VEC_SCOPE__
    {
        Reg::RegTensor<P> sum0, sum1, sumReg, xReg, gradReg;
        Reg::RegTensor<T> inputReg;
        for (uint16_t pair = 0; pair < pairCount; ++pair) {
            Reg::Duplicate(sum0, 0.0f);
            Reg::Duplicate(sum1, 0.0f);
            uint32_t remainingD = lenD;
            uint32_t head = pair * NUMBER_TWO;
            for (uint16_t dBlock = 0; dBlock < dLoopCnt; ++dBlock) {
                Reg::MaskReg mask = Reg::UpdateMask<P>(remainingD);
                uint32_t dOffset = dBlock * elementsPerVector;
                Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(inputReg, gradHInB16InAddr + dOffset);
                Reg::Cast<float, T, ctHalf2Fp32Zero>(gradReg, inputReg, mask);
                Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(inputReg, xB16InAddr + head * lenD + dOffset);
                Reg::Cast<float, T, ctHalf2Fp32Zero>(xReg, inputReg, mask);
                Reg::MulAddDst(sum0, xReg, gradReg, mask);
                Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(inputReg, xB16InAddr + (head + 1U) * lenD + dOffset);
                Reg::Cast<float, T, ctHalf2Fp32Zero>(xReg, inputReg, mask);
                Reg::MulAddDst(sum1, xReg, gradReg, mask);
            }
            uint32_t reduceCount = elementsPerVector;
            Reg::MaskReg reduceMask = Reg::UpdateMask<P>(reduceCount);
            Reg::Reduce<Reg::ReduceType::SUM>(sumReg, sum0, reduceMask);
            Reg::Store(dstAddr + head, sumReg, 1);
            Reg::Reduce<Reg::ReduceType::SUM>(sumReg, sum1, reduceMask);
            Reg::Store(dstAddr + head + 1U, sumReg, 1);
        }
        for (uint16_t head = pairCount * NUMBER_TWO; head < curLenN; ++head) {
            Reg::Duplicate(sum0, 0.0f);
            uint32_t remainingD = lenD;
            for (uint16_t dBlock = 0; dBlock < dLoopCnt; ++dBlock) {
                Reg::MaskReg mask = Reg::UpdateMask<P>(remainingD);
                uint32_t dOffset = dBlock * elementsPerVector;
                Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(inputReg, gradHInB16InAddr + dOffset);
                Reg::Cast<float, T, ctHalf2Fp32Zero>(gradReg, inputReg, mask);
                Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(inputReg, xB16InAddr + head * lenD + dOffset);
                Reg::Cast<float, T, ctHalf2Fp32Zero>(xReg, inputReg, mask);
                Reg::MulAddDst(sum0, xReg, gradReg, mask);
            }
            uint32_t reduceCount = elementsPerVector;
            Reg::MaskReg reduceMask = Reg::UpdateMask<P>(reduceCount);
            Reg::Reduce<Reg::ReduceType::SUM>(sumReg, sum0, reduceMask);
            Reg::Store(dstAddr + head, sumReg, 1);
        }
    }
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::VFDoPreProcessV0Rows(__ubuf__ P* hPreGradAddr,
                                                                                  __ubuf__ T* xB16InAddr,
                                                                                  __ubuf__ T* gradHInB16InAddr,
                                                                                  uint32_t rows, uint32_t lenD,
                                                                                  uint32_t rowStart)
{
    constexpr uint16_t elementsPerVector = 64U;
    uint16_t dLoopCnt = CeilDiv(lenD, static_cast<uint32_t>(elementsPerVector));
    __VEC_SCOPE__
    {
        Reg::RegTensor<P> sumReg, sumVec;
        for (uint16_t row = 0; row < rows; ++row) {
            uint32_t xRowOffset = row * N_ * lenD;
            uint32_t gradRowOffset = row * lenD;
            for (uint16_t head = 0; head < N_; ++head) {
                Reg::Duplicate(sumVec, 0.0f);

                uint32_t curLenD = lenD;
                Reg::RegTensor<T> xInB16Reg, gradHInB16InReg;
                Reg::RegTensor<P> xFp32Reg, gradHInFp32Reg;
                for (uint16_t vfBlockIdx = 0; vfBlockIdx < dLoopCnt; ++vfBlockIdx) {
                    Reg::MaskReg mask = Reg::UpdateMask<P>(curLenD);
                    uint32_t dOffset = vfBlockIdx * elementsPerVector;
                    Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(xInB16Reg,
                                                                      xB16InAddr + xRowOffset + head * lenD + dOffset);
                    Reg::Cast<float, T, ctHalf2Fp32Zero>(xFp32Reg, xInB16Reg, mask);
                    Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(gradHInB16InReg,
                                                                      gradHInB16InAddr + gradRowOffset + dOffset);
                    Reg::Cast<float, T, ctHalf2Fp32Zero>(gradHInFp32Reg, gradHInB16InReg, mask);

                    Reg::MulAddDst(sumVec, xFp32Reg, gradHInFp32Reg, mask);
                }

                uint32_t reduceCount = elementsPerVector;
                Reg::MaskReg reduceMask = Reg::UpdateMask<P>(reduceCount);
                Reg::Reduce<Reg::ReduceType::SUM>(sumReg, sumVec, reduceMask);

                Reg::Store(hPreGradAddr + (rowStart + row) * N_ + head, sumReg, 1);
            }
        }
    }
}

template <class T, class P, bool USE_HF32>
template <uint32_t firstHeads>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::VFDoPreProcessV0RowsN4(
    __ubuf__ P* hPreGradAddr, __ubuf__ T* xB16InAddr, __ubuf__ T* gradHInB16InAddr, uint32_t rows, uint32_t lenD,
    uint32_t rowStart, __ubuf__ T* tailHeadsAddr)
{
    // HF32连续整行保留原分块归约；分槽路径共用四个独立FMA累加器，各头lane顺序与原成对/单头路径相同。
    if constexpr (USE_HF32 && firstHeads == 4U) {
        constexpr uint16_t elementsPerVector = 64U;
        uint16_t dLoopCnt = CeilDiv(lenD, static_cast<uint32_t>(elementsPerVector));
        __VEC_SCOPE__
        {
            Reg::RegTensor<P> sumReg;
            for (uint16_t row = 0; row < rows; ++row) {
                for (uint16_t head = 0; head < 4U; ++head) {
                    Reg::Duplicate(sumReg, 0.0f);
                    uint32_t remainingD = lenD;
                    Reg::RegTensor<T> xInB16Reg, gradHInB16InReg;
                    Reg::RegTensor<P> xFp32Reg, gradHInFp32Reg, productReg, blockSumReg;
                    for (uint16_t dBlock = 0; dBlock < dLoopCnt; ++dBlock) {
                        Reg::MaskReg mask = Reg::UpdateMask<P>(remainingD);
                        uint32_t dOffset = dBlock * elementsPerVector;
                        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(
                            xInB16Reg, xB16InAddr + (row * 4U + head) * lenD + dOffset);
                        Reg::Cast<float, T, ctHalf2Fp32Zero>(xFp32Reg, xInB16Reg, mask);
                        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(gradHInB16InReg,
                                                                          gradHInB16InAddr + row * lenD + dOffset);
                        Reg::Cast<float, T, ctHalf2Fp32Zero>(gradHInFp32Reg, gradHInB16InReg, mask);
                        Reg::Mul(productReg, xFp32Reg, gradHInFp32Reg, mask);
                        Reg::Reduce<Reg::ReduceType::SUM>(blockSumReg, productReg, mask);
                        Reg::Add(sumReg, sumReg, blockSumReg, mask);
                    }
                    Reg::Store(hPreGradAddr + (rowStart + row) * 4U + head, sumReg, 1);
                }
            }
        }
    } else {
        constexpr uint16_t elementsPerVector = 64U;
        uint16_t dLoopCnt = CeilDiv(lenD, static_cast<uint32_t>(elementsPerVector));
        __VEC_SCOPE__
        {
            Reg::RegTensor<P> sum0, sum1, sum2, sum3, sumReg;
            Reg::RegTensor<T> xInB16Reg, gradHInB16InReg;
            Reg::RegTensor<P> xFp32Reg, gradHInFp32Reg;
            for (uint16_t row = 0; row < rows; ++row) {
                Reg::Duplicate(sum0, 0.0f);
                Reg::Duplicate(sum1, 0.0f);
                Reg::Duplicate(sum2, 0.0f);
                Reg::Duplicate(sum3, 0.0f);
                uint32_t remainingD = lenD;
                uint32_t xRowOffset = row * 4U * lenD;
                __ubuf__ T* xHead2 = firstHeads == 2U ? tailHeadsAddr : xB16InAddr + xRowOffset + 2U * lenD;
                __ubuf__ T* xHead3 = firstHeads == 3U ? tailHeadsAddr : xHead2 + lenD;
                for (uint16_t dBlock = 0; dBlock < dLoopCnt; ++dBlock) {
                    Reg::MaskReg mask = Reg::UpdateMask<P>(remainingD);
                    uint32_t dOffset = dBlock * elementsPerVector;
                    Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(gradHInB16InReg,
                                                                      gradHInB16InAddr + row * lenD + dOffset);
                    Reg::Cast<float, T, ctHalf2Fp32Zero>(gradHInFp32Reg, gradHInB16InReg, mask);

                    Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(xInB16Reg, xB16InAddr + xRowOffset + dOffset);
                    Reg::Cast<float, T, ctHalf2Fp32Zero>(xFp32Reg, xInB16Reg, mask);
                    Reg::MulAddDst(sum0, xFp32Reg, gradHInFp32Reg, mask);
                    Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(xInB16Reg,
                                                                      xB16InAddr + xRowOffset + lenD + dOffset);
                    Reg::Cast<float, T, ctHalf2Fp32Zero>(xFp32Reg, xInB16Reg, mask);
                    Reg::MulAddDst(sum1, xFp32Reg, gradHInFp32Reg, mask);
                    Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(xInB16Reg, xHead2 + dOffset);
                    Reg::Cast<float, T, ctHalf2Fp32Zero>(xFp32Reg, xInB16Reg, mask);
                    Reg::MulAddDst(sum2, xFp32Reg, gradHInFp32Reg, mask);
                    Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(xInB16Reg, xHead3 + dOffset);
                    Reg::Cast<float, T, ctHalf2Fp32Zero>(xFp32Reg, xInB16Reg, mask);
                    Reg::MulAddDst(sum3, xFp32Reg, gradHInFp32Reg, mask);
                }
                uint32_t reduceCount = elementsPerVector;
                Reg::MaskReg reduceMask = Reg::UpdateMask<P>(reduceCount);
                uint32_t outOffset = (rowStart + row) * 4U;
                Reg::Reduce<Reg::ReduceType::SUM>(sumReg, sum0, reduceMask);
                Reg::Store(hPreGradAddr + outOffset, sumReg, 1);
                Reg::Reduce<Reg::ReduceType::SUM>(sumReg, sum1, reduceMask);
                Reg::Store(hPreGradAddr + outOffset + 1U, sumReg, 1);
                Reg::Reduce<Reg::ReduceType::SUM>(sumReg, sum2, reduceMask);
                Reg::Store(hPreGradAddr + outOffset + 2U, sumReg, 1);
                Reg::Reduce<Reg::ReduceType::SUM>(sumReg, sum3, reduceMask);
                Reg::Store(hPreGradAddr + outOffset + 3U, sumReg, 1);
            }
        }
    }
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::LoadV0Rows(uint64_t row, uint32_t rows, uint32_t copySizeD,
                                                                        LocalTensor<T>& xInput)
{
    DataCopyParams params;
    params.blockCount = 1;
    params.blockLen = rows * copySizeD * sizeof(T);
    params.srcStride = 0;
    params.dstStride = 0;
    DataCopyPadParams pad;
    pad.isPad = false;

    auto grad = vecInQueue1_.AllocTensor<T>();
    DataCopyPad(grad, gradHInGm_[row * copySizeD], params, pad);
    vecInQueue1_.EnQue(grad);

    vecInQueue0_.AllocTensor<T>(xInput);
    params.blockLen = rows * N_ * copySizeD * sizeof(T);
    DataCopyPad(xInput, xGm_[row * N_ * copySizeD], params, pad);
    vecInQueue0_.EnQue(xInput);
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::PreProcessV0Impl(LocalTensor<P>& hPreGradBuf,
                                                                              uint64_t runBSStart, uint64_t runBSEnd)
{
    uint32_t maxDLen = MAX_D_LEN;
    uint32_t queueCopySize = v0XQueueBytes_ / sizeof(T);
    uint32_t copySizeD = D_ <= maxDLen ? D_ : maxDLen;
    uint32_t lenN = queueCopySize / copySizeD > N_ ? N_ : queueCopySize / copySizeD;
    AscendC::LocalTensor<T> bf16InputBuf;
    DataCopyParams dataCopyParams;
    DataCopyPadParams dataCopyPadParams;
    dataCopyPadParams.isPad = false;

    uint32_t rowElements = N_ * copySizeD;
    if (rowElements <= queueCopySize) {
        uint32_t rowsPerCopy = Min(queueCopySize / rowElements, v0GradQueueBytes_ / uint32_t(sizeof(T)) / copySizeD);
        for (uint64_t i = runBSStart; i < runBSEnd; i += rowsPerCopy) {
            uint32_t rows = static_cast<uint32_t>(Min(static_cast<uint64_t>(rowsPerCopy), runBSEnd - i));
            LocalTensor<T> xInput;
            LoadV0Rows(i, rows, copySizeD, xInput);
            auto gradHInInput = vecInQueue1_.DeQue<T>();
            vecInQueue0_.DeQue<T>(xInput);
            __ubuf__ T* gradAddr = (__ubuf__ T*)gradHInInput.GetPhyAddr();
            __ubuf__ T* xAddr = (__ubuf__ T*)xInput.GetPhyAddr();
            __ubuf__ P* dstAddr = (__ubuf__ P*)hPreGradBuf.GetPhyAddr();

            if (USE_HF32 && N_ == 4U && v0XQueueBytes_ > UB_MAIN_QUEUE_SLOT_BYTES) {
                VFDoPreProcessV0RowsN4<2U>(dstAddr, xAddr, gradAddr, rows, copySizeD,
                                           static_cast<uint32_t>(i - runBSStart), xAddr + NUMBER_TWO * copySizeD);
            } else if (N_ == 4U) {
                VFDoPreProcessV0RowsN4(dstAddr, xAddr, gradAddr, rows, copySizeD,
                                       static_cast<uint32_t>(i - runBSStart));
            } else {
                VFDoPreProcessV0Rows(dstAddr, xAddr, gradAddr, rows, copySizeD, static_cast<uint32_t>(i - runBSStart));
            }

            vecInQueue0_.FreeTensor(xInput);
            vecInQueue1_.FreeTensor(gradHInInput);
        }
        return;
    }

    const uint32_t halfRowElements = NUMBER_TWO * copySizeD;
    const bool splitRowN4 = N_ == 4U && halfRowElements <= queueCopySize;
    for (uint64_t i = runBSStart; i < runBSEnd; i++) {
        uint64_t inputOffset = i * N_ * copySizeD;
        dataCopyParams.blockLen = copySizeD * sizeof(T);
        dataCopyParams.blockCount = 1;
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;
        AscendC::LocalTensor<T> gradHInInput = vecInQueue1_.AllocTensor<T>();
        DataCopyPad(gradHInInput, gradHInGm_[i * copySizeD], dataCopyParams, dataCopyPadParams);
        vecInQueue1_.EnQue(gradHInInput);
        LocalTensor<T> gradHInInputBuf = vecInQueue1_.DeQue<T>();

        if (splitRowN4) {
            LocalTensor<T> first;
            LocalTensor<T> second;
            vecInQueue0_.AllocTensor<T>(first);
            vecInQueue0_.AllocTensor<T>(second);
            dataCopyParams.blockLen = halfRowElements * sizeof(T);
            DataCopyPad(first, xGm_[inputOffset], dataCopyParams, dataCopyPadParams);
            DataCopyPad(second, xGm_[inputOffset + halfRowElements], dataCopyParams, dataCopyPadParams);
            vecInQueue0_.EnQue(first);
            vecInQueue0_.EnQue(second);
            vecInQueue0_.DeQue<T>(first);
            vecInQueue0_.DeQue<T>(second);
            VFDoPreProcessV0RowsN4<2U>((__ubuf__ P*)hPreGradBuf.GetPhyAddr(), (__ubuf__ T*)first.GetPhyAddr(),
                                       (__ubuf__ T*)gradHInInputBuf.GetPhyAddr(), 1U, copySizeD,
                                       static_cast<uint32_t>(i - runBSStart), (__ubuf__ T*)second.GetPhyAddr());
            vecInQueue0_.FreeTensor(second);
            vecInQueue0_.FreeTensor(first);
            vecInQueue1_.FreeTensor(gradHInInputBuf);
            continue;
        }

        for (uint32_t j = 0; j < N_; j += lenN) {
            uint32_t curLenN = j + lenN > N_ ? N_ - j : lenN;
            dataCopyParams.blockLen = copySizeD * sizeof(T);
            dataCopyParams.blockCount = curLenN;
            dataCopyParams.srcStride = 0;
            dataCopyParams.dstStride = 0;

            vecInQueue0_.AllocTensor<T>(bf16InputBuf);
            DataCopyPad(bf16InputBuf, xGm_[inputOffset], dataCopyParams, dataCopyPadParams);
            vecInQueue0_.EnQue(bf16InputBuf);
            vecInQueue0_.DeQue<T>(bf16InputBuf);

            __ubuf__ T* xB16InAddr = (__ubuf__ T*)bf16InputBuf.GetPhyAddr();
            __ubuf__ T* gradHInB16InAddr = (__ubuf__ T*)gradHInInputBuf.GetPhyAddr();
            __ubuf__ P* hPreGradAddr = (__ubuf__ P*)hPreGradBuf.GetPhyAddr();
            if constexpr (USE_HF32) {
                auto dstAddr = hPreGradAddr + static_cast<uint32_t>((i - runBSStart) * N_ + j);
                VFDoPreProcessV0Hf32(dstAddr, xB16InAddr, gradHInB16InAddr, curLenN, copySizeD);
            } else {
                VFDoPreProcessV0(hPreGradAddr, xB16InAddr, gradHInB16InAddr, curLenN, copySizeD, i, j, runBSStart);
            }

            inputOffset += copySizeD * curLenN;
            vecInQueue0_.FreeTensor(bf16InputBuf);
        }
        vecInQueue1_.FreeTensor(gradHInInputBuf);
    }
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::ProcessV0Main()
{
    if (blockIdx_ >= usedVecCoreNum_) {
        return;
    }
    uint64_t dealBsNum = dealEndBS_ - dealStartBS_;
    uint64_t vecRunTimes = CeilDiv(dealBsNum, static_cast<uint64_t>(vecDealChunk_));
    float alphaPre = fullWaveRoute_ ? waveAlphaPre_ : alphaGm_.GetValue(0);
    float alphaPost = fullWaveRoute_ ? waveAlphaPost_ : alphaGm_.GetValue(1);
    float alphaComb = fullWaveRoute_ ? waveAlphaComb_ : alphaGm_.GetValue(2);
    const bool compensatedRes = fullWaveRoute_ && N_ == 4U;
    const uint32_t stateSize = compensatedRes ? ALPHA_GRAD_PADDING : fusionSize_;
    LocalTensor<P> sumBuf = fp32TBuf_.GetWithOffset<P>(stateSize, 0U);
    const uint32_t scratchOffset =
        MhcPreBackwardUtils::CeilAlign(uint32_t(stateSize * sizeof(P)), uint32_t(CEIL_ALIGN_DEFAULT)) +
        (carryWaveBias_ ? WAVE_BIAS_STATE_BYTES : 0U);
    if (compensatedRes && prologueWaveIndex_ % (BS_BLOCK_SIZE / vecCoreNum_) == 0U) {
        if (prologueWaveIndex_ == 0U || UseResidualGroups()) {
            Duplicate(sumBuf, ZERO, stateSize);
        } else {
            auto previous = vecInQueue1_.AllocTensor<P>();
            DataCopy(previous, workSpaceGm_[workspaceBuf_.GetAlphaGradOffset(blockIdx_)], ALPHA_GRAD_PADDING);
            vecInQueue1_.EnQue(previous);
            previous = vecInQueue1_.DeQue<P>();
            Adds(sumBuf[8], previous[16], ZERO, 16U);
            Adds(sumBuf[32], previous[32], ZERO, 16U);
            PipeBarrier<PIPE_V>();
            vecInQueue1_.FreeTensor(previous);
        }
        PipeBarrier<PIPE_V>();
    }
    ProcessV0MainLoop(vecRunTimes, alphaPre, alphaPost, alphaComb, sumBuf, scratchOffset);
    // V2 scratch 偏移之前的区域会跨生产者 tick 持续有效。
    // 每个 wave 归约并发布一次 alpha，而不是每个 micro-batch 发布一次。
    if (!fullWaveRoute_ || dealEndBS_ == totalLength_ ||
        (prologueWaveIndex_ % (BS_BLOCK_SIZE / vecCoreNum_)) + vecDealChunk_ == BS_BLOCK_SIZE / vecCoreNum_) {
        ProcessV0MainAlphaReduce(sumBuf, GetBlockIdx());
    }
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::ProcessV0MainLoop(uint64_t vecRunTimes, float alphaPre,
                                                                               float alphaPost, float alphaComb,
                                                                               LocalTensor<P>& sumBuf,
                                                                               uint32_t scratchOffset)
{
    for (uint64_t cIdx = 0; cIdx < vecRunTimes; cIdx++) {
        uint64_t runBSStart = cIdx * vecDealChunk_ + dealStartBS_;
        uint64_t runBSEnd = runBSStart + vecDealChunk_;
        if (runBSEnd > dealEndBS_) {
            runBSEnd = dealEndBS_;
        }
        V0V1Buffers<P> buffers;
        AllocV0V1Buffers(runBSStart, runBSEnd, buffers, scratchOffset);
        if (fullWaveRoute_) {
            PreProcessBsWave(buffers.hPreGradBuf, runBSStart, runBSEnd, scratchOffset);
        } else {
            PreProcessV0Impl(buffers.hPreGradBuf, runBSStart, runBSEnd);
        }
        ProcessV0(runBSStart, runBSEnd, buffers, alphaPre, alphaPost, alphaComb);
        ProcessV1(runBSStart, runBSEnd, buffers, cIdx + prologueWaveIndex_, sumBuf);
    }
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::ProcessV0MainAlphaReduce(LocalTensor<P>& sumBuf,
                                                                                      uint32_t coreId)
{
    AscendC::LocalTensor<P> alphaOutBuf = vecOutQueue1_.AllocTensor<P>();
    Duplicate(alphaOutBuf, static_cast<P>(0), ALPHA_GRAD_PADDING);
    PipeBarrier<PIPE_V>();
    uint32_t srcShape1[] = {1, N_};
    uint32_t srcShape2[] = {1, 2 * N_};
    uint32_t srcShape3[] = {1, fusionSize_};
    ReduceSum<float, Pattern::Reduce::AR, false>(alphaOutBuf, sumBuf, srcShape1, true);
    PipeBarrier<PIPE_V>();
    Muls(sumBuf, sumBuf, ZERO, N_);
    PipeBarrier<PIPE_V>();
    ReduceSum<float, Pattern::Reduce::AR, false>(alphaOutBuf[8], sumBuf, srcShape2, true);
    PipeBarrier<PIPE_V>();
    const bool compensatedRes = fullWaveRoute_ && N_ == 4U;
    if (compensatedRes) {
        if (prologueWaveIndex_ >= BS_BLOCK_SIZE / vecCoreNum_) {
            auto previous = vecInQueue1_.AllocTensor<P>();
            DataCopy(previous, workSpaceGm_[workspaceBuf_.GetAlphaGradOffset(coreId)], ALPHA_GRAD_PADDING);
            vecInQueue1_.EnQue(previous);
            previous = vecInQueue1_.DeQue<P>();
            Add(alphaOutBuf, alphaOutBuf, previous, ALPHA_GRAD_PADDING);
            PipeBarrier<PIPE_V>();
            vecInQueue1_.FreeTensor(previous);
        }
        Adds(alphaOutBuf[16], sumBuf[8], ZERO, 16U);
        Adds(alphaOutBuf[32], sumBuf[32], ZERO, 16U);
    } else if (N_ == 4U || N_ == 8U) {
        uint32_t tailShape[] = {1, N_ * N_};
        ReduceSum<float, Pattern::Reduce::AR, true>(alphaOutBuf[16], sumBuf[2 * N_], tailShape, true);
    } else {
        Muls(sumBuf, sumBuf, ZERO, N_ * 2);
        PipeBarrier<PIPE_V>();
        ReduceSum<float, Pattern::Reduce::AR, true>(alphaOutBuf[16], sumBuf, srcShape3, true);
    }
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    vecOutQueue1_.EnQue(alphaOutBuf);
    alphaOutBuf = vecOutQueue1_.DeQue<P>();
    DataCopyParams bsCopyParams;
    bsCopyParams.blockCount = 1;
    bsCopyParams.blockLen = ALPHA_GRAD_PADDING * sizeof(P);
    bsCopyParams.srcStride = 0;
    bsCopyParams.dstStride = 0;
    if (fullWaveRoute_ && !compensatedRes && prologueWaveIndex_ >= BS_BLOCK_SIZE / vecCoreNum_) {
        SetAtomicAdd<float>();
    }
    DataCopyPad(workSpaceGm_[workspaceBuf_.GetAlphaGradOffset(coreId)], alphaOutBuf, bsCopyParams);
    if (fullWaveRoute_ && !compensatedRes && prologueWaveIndex_ >= BS_BLOCK_SIZE / vecCoreNum_) {
        PipeBarrier<PIPE_MTE3>();
        SetAtomicNone();
    }
    vecOutQueue1_.FreeTensor(alphaOutBuf);
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::AllocV0V1Buffers(uint64_t runBSStart, uint64_t runBSEnd,
                                                                              V0V1Buffers<P>& buffers,
                                                                              uint32_t scratchOffset)
{
    buffers.stepLength = static_cast<uint32_t>((runBSEnd - runBSStart) * N_);
    uint32_t hMixLength = static_cast<uint32_t>((runBSEnd - runBSStart) * N_ * N_);
    buffers.gatherLength = buffers.stepLength * 2 + hMixLength;
    uint32_t stepOffset1 =
        MhcPreBackwardUtils::CeilAlign(uint32_t(buffers.stepLength * sizeof(P)), uint32_t(CEIL_ALIGN_DEFAULT));

    uint32_t hpreGradTotlenLen = MhcPreBackwardUtils::CeilAlign(buffers.stepLength, uint32_t(CEIL_ALIGN_DEFAULT));
    buffers.hPreGradBuf = fp32TBuf_.GetWithOffset<P>(hpreGradTotlenLen, scratchOffset);

    uint32_t ubOffset = scratchOffset + hpreGradTotlenLen * sizeof(P);
    uint32_t fusionOffset = ubOffset;

    buffers.hPreBufS1 = fp32TBuf_.GetWithOffset<P>(hPreMaxBufLen_, ubOffset);
    buffers.hPostBufS1 = fp32TBuf_.GetWithOffset<P>(hPostMaxBufLen_, ubOffset + gradHPostOffset_);
    buffers.hResBufS1 = fp32TBuf_.GetWithOffset<P>(gradHResBufLen_, ubOffset + hMixOffset_);
    buffers.hFusionBuf = fp32TBuf_.GetWithOffset<P>(hFusionBufLen_, fusionOffset);

    ubOffset += hFusionBufLen_ * sizeof(P);
    fusionOffset = ubOffset;

    buffers.hPreBufS2 = fp32TBuf_.GetWithOffset<P>(buffers.stepLength, ubOffset);
    ubOffset += stepOffset1;
    buffers.hPostBufS2 = fp32TBuf_.GetWithOffset<P>(buffers.stepLength, ubOffset);
    const uint32_t gatherElements = hFusionBufLen_ + V0_VECTOR_STORE_SLACK;
    buffers.gatherFusionOutBuf = fp32TBuf_.GetWithOffset<P>(gatherElements, fusionOffset);

    ubOffset = fusionOffset + gatherElements * sizeof(P);
    buffers.invRmsBuf = fp32TBuf_.GetWithOffset<P>(hFusionBufLen_, ubOffset);
    ubOffset += hFusionBufLen_ * sizeof(P);
    const uint32_t calcElements = hFusionBufLen_ + V0_VECTOR_STORE_SLACK;
    buffers.calcTmpBuf = fp32TBuf_.GetWithOffset<P>(calcElements, ubOffset);
    ubOffset += calcElements * sizeof(P);
    buffers.brcbTmpBuf = fp32TBuf_.GetWithOffset<uint8_t>(v0v1ScratchBytes_ - ubOffset, ubOffset);
}

template <class T, class P, bool USE_HF32>
template <bool RECOVER_UPPER_GRID>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::VFDoV0HPreGrad(__ubuf__ P* hPreBufS1Addr,
                                                                            __ubuf__ P* hPreAddr,
                                                                            __ubuf__ P* gradHInAddr, uint32_t totalElem)
{
    uint32_t eleNumPerVf = 64;
    uint16_t loopCnt = Ceil(totalElem, eleNumPerVf);
    uint32_t curElemCnt = totalElem;
    __VEC_SCOPE__
    {
        Reg::RegTensor<P> hPreReg, hInGradReg;
        Reg::RegTensor<P> s1Reg, s2Reg, mulReg, resReg;
        Reg::RegTensor<P> oneReg;
        Reg::MaskReg cachedAtUpperBound;
        const float cachedUpperBound = 1.0f + hcEps_;
        Reg::MaskReg mask = Reg::CreateMask<P, Reg::MaskPattern::ALL>();
        Reg::Duplicate(oneReg, 1.0f, mask);
        for (uint16_t vfBlockIdx = 0; vfBlockIdx < loopCnt; vfBlockIdx++) {
            mask = Reg::UpdateMask<P>(curElemCnt);
            Reg::LoadAlign(hPreReg, hPreAddr + vfBlockIdx * eleNumPerVf);
            Reg::LoadAlign(hInGradReg, gradHInAddr + vfBlockIdx * eleNumPerVf);
            Reg::Adds(s1Reg, hPreReg, -hcEps_, mask);
            // 缓存上端点减去eps后，结果可能比1低一个ULP。
            Reg::CompareScalar<P, CMPMODE::EQ>(cachedAtUpperBound, hPreReg, cachedUpperBound, mask);
            Reg::Select(s1Reg, oneReg, s1Reg, cachedAtUpperBound);
            if constexpr (RECOVER_UPPER_GRID) {
                // 接近1时使用舍入后的缓存偏移，避免直接减eps带来的网格偏差。
                Reg::RegTensor<P> upperRecovered;
                Reg::Adds(upperRecovered, hPreReg, -cachedUpperBound, mask);
                Reg::Adds(upperRecovered, upperRecovered, 1.0f, mask);
                Reg::CompareScalar<P, CMPMODE::GE>(cachedAtUpperBound, hPreReg, 1.0f, mask);
                Reg::Select(s1Reg, upperRecovered, s1Reg, cachedAtUpperBound);
            }
            Reg::Sub(s2Reg, oneReg, s1Reg, mask);
            // sigmoid梯度保持运算顺序：(dy * (1 - s)) * s。
            Reg::Mul(mulReg, hInGradReg, s2Reg, mask);
            Reg::Mul(resReg, mulReg, s1Reg, mask);

            Reg::StoreAlign(hPreBufS1Addr + vfBlockIdx * eleNumPerVf, resReg, mask);
        }
    }
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::ProcessV0(uint64_t runBSStart, uint64_t runBSEnd,
                                                                       V0V1Buffers<P>& buffers, float alphaPre,
                                                                       float alphaPost, float alphaComb)
{
    AscendC::LocalTensor<P> fp32InputBuf = vecInQueue1_.AllocTensor<P>();
    DataCopyParams dataCopyParams;
    dataCopyParams.blockCount = 1;
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = 0;
    DataCopyPadParams dataCopyPadParams;
    dataCopyPadParams.isPad = false;

    auto hMixGradBuf = buffers.calcTmpBuf;
    dataCopyParams.blockLen = buffers.stepLength * sizeof(P);

    PipeBarrier<PIPE_MTE2>();
    DataCopyPad(fp32InputBuf, hPreGm_[runBSStart * N_], dataCopyParams, dataCopyPadParams);
    vecInQueue1_.EnQue(fp32InputBuf);
    LocalTensor<P> hPre = vecInQueue1_.DeQue<P>();

    __ubuf__ P* hPreAddr = (__ubuf__ P*)hPre.GetPhyAddr();
    __ubuf__ P* gradHInAddr = (__ubuf__ P*)buffers.hPreGradBuf.GetPhyAddr();
    __ubuf__ P* hPreBufS1Addr = (__ubuf__ P*)buffers.hPreBufS1.GetPhyAddr();
    // eps来自运行时属性，默认eps的FP32缓存恢复在VF外分派；其他eps保留通用路径。
    if constexpr (USE_HF32) {
        VFDoV0HPreGrad<false>(hPreBufS1Addr, hPreAddr, gradHInAddr, buffers.stepLength);
    } else if (hcEps_ == 1.0e-6f) {
        VFDoV0HPreGrad<true>(hPreBufS1Addr, hPreAddr, gradHInAddr, buffers.stepLength);
    } else {
        VFDoV0HPreGrad<false>(hPreBufS1Addr, hPreAddr, gradHInAddr, buffers.stepLength);
    }
    vecInQueue1_.FreeTensor(hPre);

    fp32InputBuf = vecInQueue1_.AllocTensor<P>();
    DataCopyPad(fp32InputBuf, hPostGm_[runBSStart * N_], dataCopyParams, dataCopyPadParams);
    vecInQueue1_.EnQue(fp32InputBuf);
    AscendC::LocalTensor<P> gradHPost;
    vecInQueue0_.AllocTensor<P>(gradHPost);
    DataCopyPad(gradHPost, gradHPostGm_[runBSStart * N_], dataCopyParams, dataCopyPadParams);
    vecInQueue0_.EnQue(gradHPost);

    LocalTensor<P> hPost = vecInQueue1_.DeQue<P>();
    vecInQueue0_.DeQue<P>(gradHPost);

    AscendC::LocalTensor<P> gradHResBuf;
    vecInQueue0_.AllocTensor<P>(gradHResBuf);
    dataCopyParams.blockLen = buffers.stepLength * N_ * sizeof(P);
    DataCopyPad(gradHResBuf, gradHResGm_[runBSStart * N_ * N_], dataCopyParams, dataCopyPadParams);
    vecInQueue0_.EnQue(gradHResBuf);

    VFDoV0ProcessGradHPost((__ubuf__ P*)hPost.GetPhyAddr(), (__ubuf__ P*)gradHPost.GetPhyAddr(),
                           (__ubuf__ P*)buffers.hPostBufS1.GetPhyAddr(), buffers.stepLength);
    vecInQueue1_.FreeTensor(hPost);
    vecInQueue0_.FreeTensor(gradHPost);

    vecInQueue0_.DeQue<P>(gradHResBuf);

    Muls(buffers.hResBufS1, gradHResBuf, ONE, buffers.stepLength * N_);
    PipeBarrier<PIPE_V>();
    vecInQueue0_.FreeTensor(gradHResBuf);

    uint32_t currentDealBsNum = static_cast<uint32_t>(runBSEnd - runBSStart);
    AIV02Process(buffers, hMixGradBuf, currentDealBsNum, alphaPre, alphaPost, alphaComb);
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::VFDoV0ProcessGradHPost(__ubuf__ P* hPostIn,
                                                                                    __ubuf__ P* gradHPostIn,
                                                                                    __ubuf__ P* gradHPostOut,
                                                                                    uint32_t stepLen)
{
    uint16_t loopCnt = CeilDiv(stepLen, uint32_t(eleNumPerVf_));
    uint32_t curLen = stepLen;
    __VEC_SCOPE__
    {
        Reg::MaskReg mask = Reg::CreateMask<P, Reg::MaskPattern::ALL>();
        Reg::RegTensor<P> gradHPostReg, sigmoidReg, complementReg, oneReg;
        Reg::Duplicate(oneReg, ONE, mask);
        for (uint16_t vfBlockIdx = 0; vfBlockIdx < loopCnt; vfBlockIdx++) {
            mask = Reg::UpdateMask<P>(curLen);
            Reg::LoadAlign(sigmoidReg, hPostIn + vfBlockIdx * eleNumPerVf_);
            Reg::LoadAlign(gradHPostReg, gradHPostIn + vfBlockIdx * eleNumPerVf_);
            // hPost等于2*s，传入sigmoid的梯度为2*gradHPost。
            Reg::Muls(sigmoidReg, sigmoidReg, 0.5f, mask);
            Reg::Muls(gradHPostReg, gradHPostReg, 2.0f, mask);
            Reg::Sub(complementReg, oneReg, sigmoidReg, mask);
            Reg::Mul(gradHPostReg, gradHPostReg, complementReg, mask);
            Reg::Mul(gradHPostReg, gradHPostReg, sigmoidReg, mask);
            Reg::StoreAlign(gradHPostOut + vfBlockIdx * eleNumPerVf_, gradHPostReg, mask);
        }
    }
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::AIV02Process(V0V1Buffers<P>& buffers,
                                                                          LocalTensor<P>& hMixGradBuf,
                                                                          uint64_t currentDealBsNum, float alphaPre,
                                                                          float alphaPost, float alphaComb)
{
    __ubuf__ P* hPreBufAddr = (__ubuf__ P*)buffers.hPreBufS1.GetPhyAddr();
    __ubuf__ P* hPostBufAddr = (__ubuf__ P*)buffers.hPostBufS1.GetPhyAddr();
    __ubuf__ P* hResBufAddr = (__ubuf__ P*)buffers.hResBufS1.GetPhyAddr();
    __ubuf__ P* gatherFusionOutBufAddr = (__ubuf__ P*)buffers.gatherFusionOutBuf.GetPhyAddr();
    __ubuf__ P* hMixGradBufAddr = (__ubuf__ P*)hMixGradBuf.GetPhyAddr();

    uint32_t blockLenPre = N_;
    uint32_t blockLenPost = N_;
    uint32_t blockLenComb = N_ * N_;
    uint32_t totalBlockLen = blockLenPre + blockLenPost + blockLenComb;

    __VEC_SCOPE__
    {
        Reg::RegTensor<P> gatherReg;
        Reg::RegTensor<P> hMixGradReg;
        Reg::RegTensor<P> alphaPreReg;
        Reg::RegTensor<P> alphaPostReg;
        Reg::RegTensor<P> alphaCombReg;
        Reg::MaskReg maskPre = Reg::CreateMask<P, Reg::MaskPattern::ALL>();
        Reg::MaskReg maskPost = Reg::CreateMask<P, Reg::MaskPattern::ALL>();
        Reg::MaskReg maskComb = Reg::CreateMask<P, Reg::MaskPattern::ALL>();
        Reg::Duplicate<P>(alphaPreReg, alphaPre, maskPre);
        Reg::Duplicate<P>(alphaPostReg, alphaPost, maskPost);
        Reg::Duplicate<P>(alphaCombReg, alphaComb, maskComb);

        for (uint16_t bsIdx = 0; bsIdx < static_cast<uint16_t>(currentDealBsNum); bsIdx++) {
            uint32_t curLenPre = blockLenPre;
            uint32_t curLenPost = blockLenPost;
            uint32_t curLenComb = blockLenComb;
            uint32_t bsFusionOffset = bsIdx * totalBlockLen;

            uint32_t srcOffset = bsIdx * blockLenPre;
            uint32_t dstOffset = bsFusionOffset;
            maskPre = Reg::UpdateMask<P>(curLenPre);
            Reg::Load<P>(gatherReg, hPreBufAddr + srcOffset);
            Reg::Store<P>(gatherFusionOutBufAddr + dstOffset, gatherReg);
            Reg::Mul(hMixGradReg, gatherReg, alphaPreReg, maskPre);
            Reg::Store<P>(hMixGradBufAddr + dstOffset, hMixGradReg);

            uint32_t srcOffset1 = bsIdx * blockLenPre;
            uint32_t dstOffset1 = bsFusionOffset;
            maskPost = Reg::UpdateMask<P>(curLenPost);
            Reg::Load<P>(gatherReg, hPostBufAddr + srcOffset1);
            Reg::Store<P>(gatherFusionOutBufAddr + dstOffset1 + blockLenPre, gatherReg);
            Reg::Mul(hMixGradReg, gatherReg, alphaPostReg, maskPost);
            Reg::Store<P>(hMixGradBufAddr + dstOffset1 + blockLenPre, hMixGradReg);

            uint32_t srcOffset2 = bsIdx * blockLenComb;
            uint32_t dstOffset2 = bsFusionOffset + blockLenPre + blockLenPost;
            maskComb = Reg::UpdateMask<P>(curLenComb);
            Reg::Load<P>(gatherReg, hResBufAddr + srcOffset2);
            Reg::Store<P>(gatherFusionOutBufAddr + dstOffset2, gatherReg);
            Reg::Mul(hMixGradReg, gatherReg, alphaCombReg, maskComb);
            Reg::Store<P>(hMixGradBufAddr + dstOffset2, hMixGradReg);
        }
    }
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::ProcessV1Bias(V0V1Buffers<P>& buffers, uint32_t curBSSize,
                                                                           uint64_t vecRuntimesId)
{
    const bool lastWaveBias = vecRuntimesId + curBSSize == waveProducerRows_;
    const bool publish = !carryWaveBias_ || lastWaveBias;
    LocalTensor<P> fp32OutBuf;
    if (publish) {
        fp32OutBuf = vecOutQueue1_.AllocTensor<P>();
    }
    if (carryWaveBias_) {
        auto state = fp32TBuf_.GetWithOffset<P>(ALPHA_GRAD_PADDING, WAVE_BIAS_STATE_BYTES);
        auto destination = publish ? fp32OutBuf : state;
        auto out = (__ubuf__ P*)destination.GetPhyAddr();
        auto gather = (__ubuf__ P*)buffers.gatherFusionOutBuf.GetPhyAddr();
        // 在VF外选择是否接续上一组，首组仍从零开始累加。
        if (vecRuntimesId != 0U) {
            VFDoV1ProcessBiasGradForN4N6<true>(out, gather, curBSSize, (__ubuf__ P*)state.GetPhyAddr());
        } else {
            VFDoV1ProcessBiasGradForN4N6<false>(out, gather, curBSSize);
        }
        if (!publish) {
            return;
        }
    } else if (N_ == 8) {
        VFDoV1ProcessBiasGradForN8((__ubuf__ P*)fp32OutBuf.GetPhyAddr(),
                                   (__ubuf__ P*)buffers.gatherFusionOutBuf.GetPhyAddr(), curBSSize);
    } else {
        VFDoV1ProcessBiasGradForN4N6((__ubuf__ P*)fp32OutBuf.GetPhyAddr(),
                                     (__ubuf__ P*)buffers.gatherFusionOutBuf.GetPhyAddr(), curBSSize);
    }
    bool writeFinalPre = false;
    if (compensatePreBias_) {
        writeFinalPre = lastWaveBias;
        auto state = preBiasStateTBuf_.Get<P>();
        auto finalSum = fp32OutBuf[fusionSize_];
        auto stateAddr = (__ubuf__ P*)state.GetPhyAddr();
        auto finalAddr = (__ubuf__ P*)finalSum.GetPhyAddr();
        auto rowsAddr = (__ubuf__ P*)buffers.gatherFusionOutBuf.GetPhyAddr();
        // 首片初始化、末片输出由VF外分派，VF内只保留编译期策略。
        if (vecRuntimesId == 0U) {
            if (writeFinalPre) {
                VFAccumulatePreBias<true, true>(stateAddr, finalAddr, rowsAddr, curBSSize);
            } else {
                VFAccumulatePreBias<true, false>(stateAddr, finalAddr, rowsAddr, curBSSize);
            }
        } else if (writeFinalPre) {
            VFAccumulatePreBias<false, true>(stateAddr, finalAddr, rowsAddr, curBSSize);
        } else {
            VFAccumulatePreBias<false, false>(stateAddr, finalAddr, rowsAddr, curBSSize);
        }
    }
    vecOutQueue1_.EnQue(fp32OutBuf);
    LocalTensor<P> BiasOutBuf = vecOutQueue1_.DeQue<P>();

    DataCopyParams dataCopyParams{};
    dataCopyParams.blockCount = 1;
    uint32_t coreId = GetBlockIdx();
    dataCopyParams.blockLen = fusionSize_ * sizeof(P);
    if (!carryWaveBias_ && vecRuntimesId != 0) {
        SetAtomicAdd<float>();
        DataCopyPad(workSpaceGm_[workspaceBuf_.GetBiasGradOffset(coreId)], BiasOutBuf, dataCopyParams);
        PipeBarrier<PIPE_MTE3>();
        SetAtomicNone();
    } else {
        DataCopyPad(workSpaceGm_[workspaceBuf_.GetBiasGradOffset(coreId)], BiasOutBuf, dataCopyParams);
        PipeBarrier<PIPE_MTE3>();
    }
    if (writeFinalPre) {
        dataCopyParams.blockLen = N_ * sizeof(P);
        DataCopyPad(workSpaceGm_[workspaceBuf_.GetBiasGradOffset(coreId)], BiasOutBuf[fusionSize_], dataCopyParams);
        PipeBarrier<PIPE_MTE3>();
    }
    vecOutQueue1_.FreeTensor(BiasOutBuf);
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::ProcessV1(uint64_t runBSStart, uint64_t runBSEnd,
                                                                       V0V1Buffers<P>& buffers, uint64_t vecRuntimesId,
                                                                       LocalTensor<P>& sumBuf)
{
    uint32_t curBSSize = static_cast<uint32_t>(runBSEnd - runBSStart);
    constexpr bool isReuse = false;
    DataCopyParams dataCopyParams;
    dataCopyParams.blockCount = 1;
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = 0;
    DataCopyPadParams dataCopyPadParams;
    dataCopyPadParams.isPad = false;

    auto invRmsCoeff = vecOutQueueSmall_.AllocTensor<P>();
    ProcessV1Bias(buffers, curBSSize, vecRuntimesId);

    auto hMixGradBuf = buffers.calcTmpBuf;
    auto fp32OutBuf = vecOutQueue1_.AllocTensor<P>();
    dataCopyParams.blockLen = curBSSize * sizeof(P);
    AscendC::LocalTensor<P> fp32InputBuf = vecInQueue1_.AllocTensor<P>();
    DataCopyPad(fp32InputBuf, invRmsGm_[runBSStart], dataCopyParams, dataCopyPadParams);
    vecInQueue1_.EnQue(fp32InputBuf);
    LocalTensor<P> invRmsBufLocal = vecInQueue1_.DeQue<P>();

    const uint32_t xRowSumBroadCastDst[2] = {curBSSize, fusionSize_};
    const uint32_t xRowSumBroadCastSrc[2] = {curBSSize, 1};
    BroadCast<float, 2, 1>(buffers.invRmsBuf, invRmsBufLocal, xRowSumBroadCastDst, xRowSumBroadCastSrc,
                           buffers.brcbTmpBuf);
    PipeBarrier<PIPE_V>();

    LocalTensor<P> hMixBuf;
    vecInQueue0_.AllocTensor<P>(hMixBuf);
    dataCopyParams.blockLen = curBSSize * fusionSize_ * sizeof(P);
    DataCopyPad(hMixBuf, hMixGm_[runBSStart * fusionSize_], dataCopyParams, dataCopyPadParams);
    vecInQueue0_.EnQue(hMixBuf);
    vecInQueue0_.DeQue<P>(hMixBuf);

    PipeBarrier<PIPE_V>();
    VFDoV1Process((__ubuf__ P*)fp32OutBuf.GetPhyAddr(), (__ubuf__ P*)hMixGradBuf.GetPhyAddr(),
                  (__ubuf__ P*)buffers.hFusionBuf.GetPhyAddr(), (__ubuf__ P*)buffers.gatherFusionOutBuf.GetPhyAddr(),
                  (__ubuf__ P*)hMixBuf.GetPhyAddr(), (__ubuf__ P*)buffers.invRmsBuf.GetPhyAddr(), curBSSize);
    if (UseResidualGroups()) {
        SetFlag<HardEvent::V_MTE3>(EVENT_ID6);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID6);
        DataCopyExtParams copy{static_cast<uint16_t>(curBSSize), 16U * sizeof(P), 1U, 0U, 0U};
        DataCopyPad(workSpaceGm_[totalLength_ * fusionSize_ + runBSStart * 16U], buffers.hFusionBuf[8U], copy);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
    }
    if (fullWaveRoute_ && N_ == 4U && !UseResidualGroups()) {
        AccumulateAlphaResidual(sumBuf, buffers.gatherFusionOutBuf, hMixBuf, buffers.invRmsBuf, curBSSize);
    }

    vecOutQueue1_.EnQue(fp32OutBuf);
    LocalTensor<P> hMixGradOutBuf = vecOutQueue1_.DeQue<P>();
    dataCopyParams.blockLen = curBSSize * fusionSize_ * sizeof(P);
    DataCopyPad(workSpaceGm_[workspaceBuf_.GetHMixGradOffset(runBSStart)], hMixGradOutBuf, dataCopyParams);
    PipeBarrier<PIPE_V>();

    uint32_t shape[] = {curBSSize, fusionSize_};
    ReduceSum<float, AscendC::Pattern::Reduce::AR, isReuse>(invRmsCoeff, hMixGradBuf, buffers.brcbTmpBuf, shape, true);
    PipeBarrier<PIPE_V>();
    ComputeInvRmsCoeff(invRmsBufLocal, invRmsCoeff, curBSSize);
    vecInQueue1_.FreeTensor(invRmsBufLocal);
    vecOutQueueSmall_.EnQue(invRmsCoeff);
    invRmsCoeff = vecOutQueueSmall_.DeQue<P>();

    dataCopyParams.blockLen = curBSSize * sizeof(P);
    DataCopyPad(workSpaceGm_[workspaceBuf_.GetInvRmsCoeffOffset(runBSStart)], invRmsCoeff, dataCopyParams);
    ReduceSum<float, AscendC::Pattern::Reduce::RA, isReuse>(hMixGradBuf, buffers.hFusionBuf, buffers.brcbTmpBuf, shape,
                                                            true);
    PipeBarrier<PIPE_V>();
    vecOutQueue1_.FreeTensor(hMixGradOutBuf);
    vecOutQueueSmall_.FreeTensor(invRmsCoeff);
    vecInQueue0_.FreeTensor(hMixBuf);

    if ((fullWaveRoute_ && vecRuntimesId % (BS_BLOCK_SIZE / vecCoreNum_) == 0U) ||
        (!fullWaveRoute_ && vecRuntimesId == 0U)) {
        Adds(sumBuf, hMixGradBuf, ZERO, fullWaveRoute_ && N_ == 4U ? 8U : fusionSize_);
    } else {
        Add(sumBuf, hMixGradBuf, sumBuf, fullWaveRoute_ && N_ == 4U ? 8U : fusionSize_);
    }
    PipeBarrier<PIPE_V>();
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::AccumulateAlphaResidual(LocalTensor<P>& state,
                                                                                     LocalTensor<P>& gather,
                                                                                     LocalTensor<P>& mix,
                                                                                     LocalTensor<P>& inv, uint32_t rows)
{
    auto out = (__ubuf__ P*)state.GetPhyAddr();
    auto gate = (__ubuf__ P*)gather.GetPhyAddr();
    auto projected = (__ubuf__ P*)mix.GetPhyAddr();
    auto inverse = (__ubuf__ P*)inv.GetPhyAddr();
    __VEC_SCOPE__
    {
        uint32_t count = 16U;
        auto mask = Reg::UpdateMask<P>(count);
        Reg::RegTensor<P> sum, correction, a, b, product, adjusted, next, error;
        Reg::Load<P>(sum, out + 8U);
        Reg::Load<P>(correction, out + 32U);
        for (uint16_t row = 0U; row < rows; ++row) {
            const uint32_t offset = row * 24U + 8U;
            Reg::Load<P>(a, gate + offset);
            Reg::Load<P>(b, projected + offset);
            Reg::Mul(product, a, b, mask);
            Reg::Load<P>(b, inverse + offset);
            Reg::Mul(product, product, b, mask);
            Reg::Sub(adjusted, product, correction, mask);
            Reg::Add(next, sum, adjusted, mask);
            Reg::Sub(error, next, sum, mask);
            Reg::Sub(correction, error, adjusted, mask);
            Reg::Adds(sum, next, ZERO, mask);
        }
        Reg::StoreAlign(out + 8U, sum, mask);
        Reg::StoreAlign(out + 32U, correction, mask);
    }
    PipeBarrier<PIPE_V>();
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::ReduceAlphaResidual(__ubuf__ P* output,
                                                                                 __ubuf__ P* partials)
{
    auto scratch = fp32TBuf_.Get<P>();
    auto state = (__ubuf__ P*)scratch.GetPhyAddr();
    __VEC_SCOPE__
    {
        uint32_t count = 16U;
        auto mask = Reg::UpdateMask<P>(count);
        Reg::RegTensor<P> sum, correction, value, adjusted, next, error;
        Reg::Duplicate(sum, ZERO, mask);
        Reg::Duplicate(correction, ZERO, mask);
        for (uint16_t core = 0U; core < usedVecCoreNum_; ++core) {
            // 固定顺序合并sum和-correction，避免VF内按分段编号分支。
            Reg::Load<P>(value, partials + core * ALPHA_GRAD_PADDING + 16U);
            Reg::Sub(adjusted, value, correction, mask);
            Reg::Add(next, sum, adjusted, mask);
            Reg::Sub(error, next, sum, mask);
            Reg::Sub(correction, error, adjusted, mask);
            Reg::Adds(sum, next, ZERO, mask);
            Reg::Load<P>(value, partials + core * ALPHA_GRAD_PADDING + 32U);
            Reg::Muls(value, value, static_cast<P>(-1), mask);
            Reg::Sub(adjusted, value, correction, mask);
            Reg::Add(next, sum, adjusted, mask);
            Reg::Sub(error, next, sum, mask);
            Reg::Sub(correction, error, adjusted, mask);
            Reg::Adds(sum, next, ZERO, mask);
        }
        Reg::StoreAlign(state, sum, mask);
        Reg::StoreAlign(state + 16U, correction, mask);
    }
    PipeBarrier<PIPE_V>();
    __VEC_SCOPE__
    {
        uint32_t count = 1U;
        auto mask = Reg::UpdateMask<P>(count);
        Reg::RegTensor<P> sum, correction, value, adjusted, next, error;
        Reg::RegTensor<uint32_t> index;
        Reg::Duplicate(sum, ZERO, mask);
        Reg::Duplicate(correction, ZERO, mask);
        for (uint16_t channel = 0U; channel < 16U; ++channel) {
            Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(index), static_cast<int32_t>(channel));
            // 固定顺序合并sum和-correction，避免VF内按分段编号分支。
            Reg::Gather(value, state, index, mask);
            Reg::Sub(adjusted, value, correction, mask);
            Reg::Add(next, sum, adjusted, mask);
            Reg::Sub(error, next, sum, mask);
            Reg::Sub(correction, error, adjusted, mask);
            Reg::Adds(sum, next, ZERO, mask);
            Reg::Gather(value, state + 16U, index, mask);
            Reg::Muls(value, value, static_cast<P>(-1), mask);
            Reg::Sub(adjusted, value, correction, mask);
            Reg::Add(next, sum, adjusted, mask);
            Reg::Sub(error, next, sum, mask);
            Reg::Sub(correction, error, adjusted, mask);
            Reg::Adds(sum, next, ZERO, mask);
        }
        Reg::Store<P>(output + 16U, sum, 1U);
    }
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::VFDoV1Process(__ubuf__ P* gradHMixOut,
                                                                           __ubuf__ P* hMixGradBuf,
                                                                           __ubuf__ P* gradAlphaOut,
                                                                           __ubuf__ P* gatherIn, __ubuf__ P* hMixIn,
                                                                           __ubuf__ P* invRmsIn, uint32_t curBSSize)
{
    uint32_t totalElem = curBSSize * fusionSize_;
    uint16_t nLoopCnt = Ceil(totalElem, eleNumPerVf_);
    uint32_t curElemCnt = totalElem;

    __VEC_SCOPE__
    {
        for (uint16_t vfBlockIdx = 0; vfBlockIdx < nLoopCnt; ++vfBlockIdx) {
            uint32_t elemOffset = vfBlockIdx * eleNumPerVf_;
            Reg::MaskReg mask = Reg::UpdateMask<P>(curElemCnt);

            Reg::RegTensor<P> h1GradReg, invRmsReg, hMixReg, gatherReg;
            Reg::RegTensor<P> hMixGradReg, invRmsGradReg;
            Reg::RegTensor<P> hMul1Reg, hMul2Reg, hMul3Reg;

            Reg::LoadAlign(h1GradReg, hMixGradBuf + elemOffset);
            Reg::LoadAlign(invRmsReg, invRmsIn + elemOffset);

            Reg::Mul(hMixGradReg, h1GradReg, invRmsReg, mask);
            Reg::StoreAlign(gradHMixOut + elemOffset, hMixGradReg, mask);

            Reg::LoadAlign(hMixReg, hMixIn + elemOffset);
            Reg::Mul(hMul1Reg, h1GradReg, hMixReg, mask);
            Reg::StoreAlign(hMixGradBuf + elemOffset, hMul1Reg, mask);

            Reg::LoadAlign(gatherReg, gatherIn + elemOffset);
            Reg::Mul(hMul2Reg, invRmsReg, hMixReg, mask);
            Reg::Mul(hMul3Reg, hMul2Reg, gatherReg, mask);
            Reg::StoreAlign(gradAlphaOut + elemOffset, hMul3Reg, mask);
        }
    }
}

template <class T, class P, bool USE_HF32>
template <bool FIRST, bool LAST>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::VFAccumulatePreBias(__ubuf__ P* state,
                                                                                 __ubuf__ P* finalSum, __ubuf__ P* rows,
                                                                                 uint32_t rowCount)
{
    uint32_t preCount = N_;
    __VEC_SCOPE__
    {
        Reg::MaskReg mask = Reg::UpdateMask<P>(preCount);
        Reg::RegTensor<P> sum, correction, adjusted, next, delta, row;
        if constexpr (FIRST) {
            Reg::Duplicate(sum, ZERO, mask);
            Reg::Duplicate(correction, ZERO, mask);
        } else {
            Reg::LoadAlign(sum, state);
            Reg::LoadAlign(correction, state + PRE_BIAS_STATE_STRIDE);
        }
        for (uint16_t i = 0; i < static_cast<uint16_t>(rowCount); ++i) {
            Reg::LoadAlign(row, rows + i * fusionSize_);
            Reg::Sub(adjusted, row, correction, mask);
            Reg::Add(next, sum, adjusted, mask);
            Reg::Sub(delta, next, sum, mask);
            Reg::Sub(correction, delta, adjusted, mask);
            Reg::Adds(sum, next, ZERO, mask);
        }
        if constexpr (LAST) {
            Reg::StoreAlign(finalSum, sum, mask);
        } else {
            Reg::StoreAlign(state, sum, mask);
            Reg::StoreAlign(state + PRE_BIAS_STATE_STRIDE, correction, mask);
        }
    }
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::VFDoV1ProcessBiasGradForN8(__ubuf__ P* outBufDst,
                                                                                        __ubuf__ P* gatherFusion,
                                                                                        uint32_t curBSSize)
{
    __VEC_SCOPE__
    {
        Reg::RegTensor<P> sumReg1, sumReg2;
        Reg::Duplicate(sumReg1, 0);
        Reg::Duplicate(sumReg2, 0);
        uint32_t dealMask1 = eleNumPerVf_;
        uint32_t dealMask2 = fusionSize_ - eleNumPerVf_;
        Reg::MaskReg mask1 = Reg::UpdateMask<P>(dealMask1);
        Reg::MaskReg mask2 = Reg::UpdateMask<P>(dealMask2);
        for (uint16_t bsIdx = 0; bsIdx < static_cast<uint16_t>(curBSSize); ++bsIdx) {
            uint32_t elemOffset1 = bsIdx * fusionSize_;
            uint32_t elemOffset2 = bsIdx * fusionSize_ + eleNumPerVf_;
            Reg::RegTensor<P> gatherReg1, gatherReg2;

            Reg::LoadAlign(gatherReg1, gatherFusion + elemOffset1);
            Reg::LoadAlign(gatherReg2, gatherFusion + elemOffset2);

            Reg::Add(sumReg1, sumReg1, gatherReg1, mask1);
            Reg::Add(sumReg2, sumReg2, gatherReg2, mask2);
        }
        Reg::StoreAlign(outBufDst, sumReg1, mask1);
        Reg::StoreAlign(outBufDst + eleNumPerVf_, sumReg2, mask2);
    }
}

template <class T, class P, bool USE_HF32>
template <bool HAS_PREVIOUS>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::VFDoV1ProcessBiasGradForN4N6(__ubuf__ P* outBufDst,
                                                                                          __ubuf__ P* gatherFusion,
                                                                                          uint32_t curBSSize,
                                                                                          __ubuf__ P* state)
{
    __VEC_SCOPE__
    {
        Reg::RegTensor<P> sumReg;
        Reg::Duplicate(sumReg, 0);
        uint32_t dealMask = fusionSize_;
        Reg::MaskReg mask = Reg::UpdateMask<P>(dealMask);
        for (uint16_t bsIdx = 0; bsIdx < static_cast<uint16_t>(curBSSize); ++bsIdx) {
            uint32_t elemOffset1 = bsIdx * fusionSize_;
            Reg::RegTensor<P> gatherReg;

            Reg::LoadAlign(gatherReg, gatherFusion + elemOffset1);

            Reg::Add(sumReg, sumReg, gatherReg, mask);
        }
        if constexpr (HAS_PREVIOUS) {
            Reg::RegTensor<P> previous;
            Reg::LoadAlign(previous, state);
            Reg::Add(sumReg, previous, sumReg, mask);
        }
        Reg::StoreAlign(outBufDst, sumReg, mask);
    }
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::ProcessC0C1Pipeline()
{
    if (GetBlockIdx() >= v1UsedCubeCoreNum_) {
        // Init会在所有AIC上设置缓冲区令牌，未参与计算的AIC也必须回收，避免残留事件影响后续下发。
        cubeCompute_.End();
        return;
    }
    for (uint32_t slice = 0; slice < C1_L1_SLICE_COUNT; ++slice) {
        C1PublishSliceFree<PIPE_MTE1>(slice);
    }
    int64_t oriHf32Mode = 0;
    int64_t oriHf32TransMode = 0;
    if ASCEND_IS_AIC {
        if constexpr (USE_HF32) {
            oriHf32Mode = AscendC::GetCtrlSpr<AscendC::HF32_MODE_BIT, AscendC::HF32_MODE_BIT>();
            oriHf32TransMode = AscendC::GetCtrlSpr<AscendC::HF32_TRANS_MODE_BIT, AscendC::HF32_TRANS_MODE_BIT>();
            AscendC::SetHF32Mode(1);
        }
    }

    OrdinaryTile current{dealStartND_, Min(ND_BLOCK_SIZE, dealEndND_ - dealStartND_), 0U,
                         static_cast<uint32_t>(Min(uint64_t(BS_BLOCK_SIZE), totalLength_))};
    ProcessC0(current.nd, current.cols, current.bs, current.rows);
    bool hasNext = true;
    while (hasNext) {
        auto next = current;
        hasNext = AdvanceOrdinaryTile(next);
        if (hasNext) {
            ProcessC0(next.nd, next.cols, next.bs, next.rows);
        }
        ProcessC1(current.nd, current.cols, current.bs, current.rows);
        current = next;
    }
    for (uint32_t slot = 0; slot < C0_UB_SLOT_COUNT; ++slot) {
        C0WaitFreeSlot<PIPE_FIX>(slot);
    }
    cubeCompute_.End();
    PipeBarrier<PIPE_ALL>();

    if ASCEND_IS_AIC {
        if constexpr (USE_HF32) {
            AscendC::SetHF32TransMode(oriHf32TransMode);
            AscendC::SetHF32Mode(oriHf32Mode);
        }
    }
}

template <class T, class P, bool USE_HF32>
__aicore__ inline bool MhcPreBackwardKernel<T, P, USE_HF32>::AdvanceOrdinaryTile(OrdinaryTile& tile) const
{
    if (ordinaryBsMajor_) {
        tile.nd += ND_BLOCK_SIZE;
        if (tile.nd >= dealEndND_) {
            tile.nd = dealStartND_;
            tile.bs += BS_BLOCK_SIZE;
        }
    } else {
        tile.bs += BS_BLOCK_SIZE;
        if (tile.bs >= totalLength_) {
            tile.bs = 0U;
            tile.nd += ND_BLOCK_SIZE;
        }
    }
    if (tile.nd >= dealEndND_ || tile.bs >= totalLength_) {
        return false;
    }
    tile.cols = Min(ND_BLOCK_SIZE, dealEndND_ - tile.nd);
    tile.rows = static_cast<uint32_t>(Min(uint64_t(BS_BLOCK_SIZE), totalLength_ - tile.bs));
    return true;
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::SetCubeHf32Rounding(AscendC::HF32TransMode mode)
{
    if constexpr (USE_HF32) {
        // 切换舍入前完成已发MMAD，保留L0C累加器内容。
        event_t event = static_cast<event_t>(pipe_->FetchEventID(HardEvent::M_S));
        SetFlag<HardEvent::M_S>(event);
        WaitFlag<HardEvent::M_S>(event);
        AscendC::SetHF32TransMode(mode);
    }
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::ProcessC0(uint32_t offsetND, uint32_t currentNDBlock,
                                                                       uint64_t offsetBS, uint32_t currentBSBlock)
{
    SetCubeHf32Rounding(AscendC::HF32TransMode::NEAREST_ZERO);
    cubeCompute_.ProcessC0(mmConfigC0_, workSpaceGm_[workspaceBuf_.GetHMixGradOffset(offsetBS)], phiGm_[offsetND],
                           currentBSBlock, currentNDBlock, fusionSize_, nD_, fullWaveRoute_ || ordinaryBsMajor_,
                           (offsetND - dealStartND_) / ND_BLOCK_SIZE);
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::ProcessC1(uint32_t offsetND, uint32_t currentNDBlock,
                                                                       uint64_t offsetBS, uint32_t currentBSBlock)
{
    SetCubeHf32Rounding(AscendC::HF32TransMode::NEAREST_EVEN);
    const bool separatePhi = UsePhiPartials();
    auto phiOutput = gradPhiGm_[offsetND];
    if (separatePhi) {
        const uint64_t partialBase = workspaceBuf_.GetPhiPartialBaseOffset(nD_);
        phiOutput = workSpaceGm_[partialBase + (offsetBS / mmConfigC1_.l1K) * fusionSize_ * nD_ + offsetND];
    }
    const bool atomicAdd = !separatePhi && offsetBS != 0U;
    // V2持有共享L1分片，C1最后一次LoadData完成后释放。
    cubeCompute_.ProcessC1(mmConfigC1_, workSpaceGm_[workspaceBuf_.GetHMixGradOffset(offsetBS)], phiOutput, fusionSize_,
                           currentNDBlock, currentBSBlock, nD_, atomicAdd, tiling_->l1UsedBytes, separatePhi);
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::ProcessV2Pipeline(bool reduceBiasBeforeV2)
{
    PipeBarrier<PIPE_ALL>();
    pipe_->Reset();
    constexpr uint32_t inputSliceBytes = V2_CHUNK_ELEMENTS * sizeof(T);
    pipe_->InitBuffer(vecInQueue0_, DOUBLE_BUFFER, 2U * inputSliceBytes);
    pipe_->InitBuffer(vecOutQueue1_, DOUBLE_BUFFER, 8U * KIBIBYTE);
    pipe_->InitBuffer(vecInQueue1_, DOUBLE_BUFFER, 8U * KIBIBYTE);
    pipe_->InitBuffer(c0ResultTBuf_, tiling_->v2C0ResultBytes);
    pipe_->InitBuffer(vecOutQueueSmall_, 1, UB_SMALL_QUEUE_BYTES);
    pipe_->InitBuffer(fp32TBuf_, DIRECT_CV_SCRATCH_BYTES);
    const bool participatesInV2 = blockIdx_ < NUMBER_TWO * v1UsedCubeCoreNum_;
    if (participatesInV2) {
        for (uint32_t slot = 0; slot < C0_UB_SLOT_COUNT; ++slot) {
            CrossCoreSetFlag<4, PIPE_V>(C0UbFreeFlag(slot));
        }
    }
    if (reduceBiasBeforeV2) {
        ProcessV3BiasGrad();
        PipeBarrier<PIPE_ALL>();
    }
    if (!participatesInV2) {
        return;
    }
    if constexpr (USE_HF32) {
        const uint32_t gammaOffset = tiling_->hf32GammaInputOffset;
        if (gammaOffset != 0U) {
            const uint32_t columns = dealEndND_ - dealStartND_;
            auto gamma = fp32TBuf_.GetWithOffset<P>(columns, gammaOffset);
            const DataCopyExtParams copy{1U, static_cast<uint32_t>(columns * sizeof(P)), 0U, 0U, 0U};
            const DataCopyPadExtParams<P> pad{};
            // 首片输入出队时等待同一 MTE2 上的 gamma 搬运。
            DataCopyPad(gamma, gammaGm_[dealStartND_], copy, pad);
        }
    }
    if (ordinaryBsMajor_) {
        ProcessV2BsMajor();
    } else {
        ProcessV2NdMajor();
    }
    if constexpr (USE_HF32) {
        DrainV2C1Copies();
    }
    for (uint32_t slice = 0; slice < C1_L1_SLICE_COUNT; ++slice) {
        CrossCoreWaitFlag<4, PIPE_MTE3>(slice);
    }
    PipeBarrier<PIPE_ALL>();
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::ProcessV2NdMajor()
{
    const uint32_t vecIdx = blockIdx_ % NUMBER_TWO;
    const bool needGammaPartials = !USE_HF32 && withGamma_;
    for (uint32_t nd = dealStartND_; nd < dealEndND_; nd += ND_BLOCK_SIZE) {
        const uint32_t cols = Min(ND_BLOCK_SIZE, dealEndND_ - nd);
        LocalTensor<P> sumBuf;
        if (needGammaPartials) {
            sumBuf = vecOutQueueSmall_.AllocTensor<P>();
        }
        for (uint64_t bs = 0; bs < totalLength_; bs += BS_BLOCK_SIZE) {
            const uint32_t rows = static_cast<uint32_t>(Min(uint64_t(BS_BLOCK_SIZE), totalLength_ - bs));
            ProcessV2(nd, cols, bs, rows, sumBuf);
        }
        if (needGammaPartials) {
            vecOutQueueSmall_.EnQue(sumBuf);
            sumBuf = vecOutQueueSmall_.DeQue<P>();
            WriteGammaPartials(nd, cols, vecIdx, sumBuf);
            vecOutQueueSmall_.FreeTensor(sumBuf);
        }
    }
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::WriteGammaPartials(uint32_t nd, uint32_t cols,
                                                                                uint32_t vecIdx,
                                                                                const LocalTensor<P>& sum)
{
    DataCopyExtParams params{1U, static_cast<uint32_t>(cols * sizeof(P)), 0U, 0U, 0U};
    DataCopyPad(workSpaceGm_[workspaceBuf_.GetGammaPartialOffset(vecIdx, nd, nD_)], sum, params);
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::ProcessV2BsMajor()
{
    const uint32_t vecIdx = blockIdx_ % NUMBER_TWO;
    for (uint64_t bs = 0U; bs < totalLength_; bs += BS_BLOCK_SIZE) {
        const uint32_t rows = static_cast<uint32_t>(Min(uint64_t(BS_BLOCK_SIZE), totalLength_ - bs));
        uint32_t coefficientCols = 0U;
        for (uint32_t nd = dealStartND_; nd < dealEndND_; nd += ND_BLOCK_SIZE) {
            const uint32_t cols = Min(ND_BLOCK_SIZE, dealEndND_ - nd);
            LocalTensor<P> sum;
            if (!USE_HF32 && withGamma_) {
                // 每个ND独立保存和与补偿，内部BS累加顺序不变；此时V0/V1不再覆盖临时区。
                const uint32_t slot = (nd - dealStartND_) / ND_BLOCK_SIZE;
                sum = fp32TBuf_.GetWithOffset<P>(
                    NUMBER_TWO * ND_BLOCK_SIZE,
                    ordinaryGammaStateOffset_ + slot * NUMBER_TWO * ND_BLOCK_SIZE * sizeof(P));
            }
            const bool reuse = coefficientCols != 0U && (USE_HF32 || coefficientCols == cols);
            ProcessV2(nd, cols, bs, rows, sum, reuse);
            coefficientCols = cols;
            if (!USE_HF32 && withGamma_ && bs + rows == totalLength_) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
                WriteGammaPartials(nd, cols, vecIdx, sum);
            }
        }
    }
}

template <class T, class P, bool USE_HF32>
template <bool hasGamma>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::ProcessV2RowsByWidth(uint32_t nd, uint32_t cols,
                                                                                  uint64_t bsStart, uint32_t bsRows,
                                                                                  LocalTensor<P>& sum,
                                                                                  bool reuseRowCoefficients)
{
    // Host 保证 ND 分块只有 64 和 128 列，两路 AIV 均按行分工。
    if (cols == ND_BLOCK_SIZE / NUMBER_TWO) {
        ProcessV2Rows<ND_BLOCK_SIZE / NUMBER_TWO, hasGamma>(nd, bsStart, bsRows, sum, reuseRowCoefficients);
    } else {
        ProcessV2Rows<ND_BLOCK_SIZE, hasGamma>(nd, bsStart, bsRows, sum, reuseRowCoefficients);
    }
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::ProcessV2(uint32_t nd, uint32_t cols, uint64_t bsStart,
                                                                       uint32_t bsRows, LocalTensor<P>& sum,
                                                                       bool reuseRowCoefficients)
{
    if (withGamma_) {
        ProcessV2RowsByWidth<true>(nd, cols, bsStart, bsRows, sum, reuseRowCoefficients);
    } else {
        ProcessV2RowsByWidth<false>(nd, cols, bsStart, bsRows, sum, reuseRowCoefficients);
    }
}

template <class T, class P, bool USE_HF32>
template <bool hasGradXPost, uint16_t cols, bool hasGamma>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::VFDoV2CompactFused(
    __ubuf__ T* outputAddr, __ubuf__ P* c1InputAddr, __ubuf__ T* xAddr, __ubuf__ T* hInAddr, __ubuf__ T* postAddr,
    __ubuf__ P* c0Addr, __ubuf__ P* hPreAddr, __ubuf__ P* invRmsAddr, __ubuf__ P* gammaAddr, __ubuf__ P* sumAddr,
    uint32_t validRows, uint32_t secondHeadOffset)
{
    __VEC_SCOPE__
    {
        constexpr uint32_t nzGroupRows = V2_CHUNK_ELEMENTS / cols + 1U;
        Reg::RegTensor<T> inputReg, outputReg;
        Reg::RegTensor<P> xReg, gradReg, c0Reg, gammaReg, sumReg, correctionReg, adjustedReg, nextReg, errorReg,
            scalarReg, tmpReg;
        Reg::MaskReg mask = Reg::CreateMask<P, Reg::MaskPattern::ALL>();
        static constexpr Reg::CastTrait castFp32ToB16 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                                         Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        for (uint16_t col = 0; col < cols; col += ND_BLOCK_SIZE / NUMBER_TWO) {
            __ubuf__ P* columnHPre = hPreAddr + (col == ND_BLOCK_SIZE / NUMBER_TWO ? secondHeadOffset : 0U);
            if constexpr (hasGamma) {
                Reg::LoadAlign(gammaReg, gammaAddr + col);
            }
            if constexpr (hasGamma && !USE_HF32) {
                Reg::LoadAlign(sumReg, sumAddr + col);
                Reg::LoadAlign(correctionReg, sumAddr + cols + col);
            }
            for (uint16_t row = 0; row < validRows; ++row) {
                uint32_t offset = row * cols + col;
                Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(inputReg, hInAddr + offset);
                Reg::Cast<P, T, ctHalf2Fp32Zero>(gradReg, inputReg, mask);
                Reg::DataCopy<P, Reg::LoadDist::DIST_BRC_B32>(scalarReg, columnHPre + row * N_);
                Reg::Mul(gradReg, gradReg, scalarReg, mask);
                Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(inputReg, xAddr + offset);
                Reg::Cast<P, T, ctHalf2Fp32Zero>(xReg, inputReg, mask);
                if constexpr (hasGamma && !USE_HF32) {
                    Reg::Mul(tmpReg, gammaReg, xReg, mask);
                }
                auto& c1Input = hasGamma && !USE_HF32 ? tmpReg : xReg;
                // NZ 每组额外保留一行。
                Reg::StoreAlign<P, Reg::DataCopyMode::DATA_BLOCK_COPY>(
                    c1InputAddr + (col / 8U) * nzGroupRows * 8U + row * 8U, c1Input, nzGroupRows, mask);
                Reg::DataCopy<P, Reg::LoadDist::DIST_BRC_B32>(scalarReg, invRmsAddr + row);
                if constexpr (hasGamma) {
                    Reg::MulAddDst(gradReg, xReg, scalarReg, mask);
                    Reg::LoadAlign(c0Reg, c0Addr + offset);
                    Reg::MulAddDst(gradReg, gammaReg, c0Reg, mask);
                    if constexpr (!USE_HF32) {
                        Reg::Mul(tmpReg, xReg, c0Reg, mask);
                        Reg::Sub(adjustedReg, tmpReg, correctionReg, mask);
                        Reg::Add(nextReg, sumReg, adjustedReg, mask);
                        Reg::Sub(errorReg, nextReg, sumReg, mask);
                        Reg::Sub(correctionReg, errorReg, adjustedReg, mask);
                        Reg::Adds(sumReg, nextReg, ZERO, mask);
                    }
                } else {
                    // 保留无 gamma 路径的独立舍入点。
                    Reg::Mul(tmpReg, xReg, scalarReg, mask);
                    Reg::Add(gradReg, gradReg, tmpReg, mask);
                    Reg::LoadAlign(c0Reg, c0Addr + offset);
                    Reg::Add(gradReg, gradReg, c0Reg, mask);
                }
                if constexpr (hasGradXPost) {
                    Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(inputReg, postAddr + offset);
                    Reg::Cast<P, T, ctHalf2Fp32Zero>(tmpReg, inputReg, mask);
                    Reg::Add(gradReg, gradReg, tmpReg, mask);
                }
                Reg::Cast<T, P, castFp32ToB16>(outputReg, gradReg, mask);
                Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(outputAddr + offset, outputReg, mask);
            }
            if constexpr (hasGamma && !USE_HF32) {
                Reg::StoreAlign(sumAddr + cols + col, correctionReg, mask);
                Reg::StoreAlign(sumAddr + col, sumReg, mask);
            }
        }
    }
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::VFDoHf32Gamma(__ubuf__ P* u, __ubuf__ P* phi,
                                                                           __ubuf__ P* gamma, __ubuf__ P* gradGamma,
                                                                           uint32_t cols, uint32_t fusionRows)
{
    __VEC_SCOPE__
    {
        Reg::RegTensor<P> gammaReg, sumReg, uReg, phiReg;
        Reg::MaskReg mask = Reg::UpdateMask<P>(cols);
        Reg::LoadAlign(gammaReg, gamma);
        Reg::Duplicate(sumReg, static_cast<P>(0));
        for (uint16_t row = 0; row < fusionRows; ++row) {
            const uint32_t offset = row * (ND_BLOCK_SIZE / NUMBER_TWO);
            Reg::LoadAlign(uReg, u + offset);
            Reg::LoadAlign(phiReg, phi + offset);
            Reg::MulAddDst(sumReg, uReg, phiReg, mask);
            Reg::Mul(uReg, uReg, gammaReg, mask);
            Reg::StoreAlign(u + offset, uReg, mask);
        }
        Reg::StoreAlign(gradGamma, sumReg, mask);
    }
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::FinishHf32Gamma()
{
    if (blockIdx_ >= NUMBER_TWO * v1UsedCubeCoreNum_) {
        return;
    }
    // V2 已结束，复用 C0 的 UB 区域读取 C1 写入 gradPhi 的中间结果。
    constexpr uint32_t COLS = ND_BLOCK_SIZE / NUMBER_TWO;
    const uint32_t tile = fusionSize_ * COLS;
    auto u = c0ResultTBuf_.Get<P>();
    auto phi = u[tile];
    auto gamma = phi[tile];
    auto gradGamma = gamma[COLS];
    const DataCopyPadExtParams<P> pad{};
    const uint32_t first = dealStartND_ + (blockIdx_ % NUMBER_TWO) * COLS;
    for (uint32_t nd = first; nd < dealEndND_; nd += ND_BLOCK_SIZE) {
        const uint32_t cols = Min(COLS, dealEndND_ - nd);
        const uint32_t bytes = cols * sizeof(P);
        const uint32_t ubGap =
            (COLS * sizeof(P) - MhcPreBackwardUtils::CeilAlign(bytes, CUBE_BLOCK_BYTES)) / CUBE_BLOCK_BYTES;
        const uint32_t gmGap = (nD_ - cols) * sizeof(P);
        const auto rows = static_cast<uint16_t>(fusionSize_);
        const DataCopyExtParams read{rows, bytes, gmGap, ubGap, 0U};
        const DataCopyExtParams write{rows, bytes, ubGap, gmGap, 0U};
        const DataCopyExtParams column{1U, bytes, 0U, 0U, 0U};
        DataCopyPad(u, gradPhiGm_[nd], read, pad);
        DataCopyPad(phi, phiGm_[nd], read, pad);
        DataCopyPad(gamma, gammaGm_[nd], column, pad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
        VFDoHf32Gamma((__ubuf__ P*)u.GetPhyAddr(), (__ubuf__ P*)phi.GetPhyAddr(), (__ubuf__ P*)gamma.GetPhyAddr(),
                      (__ubuf__ P*)gradGamma.GetPhyAddr(), cols, fusionSize_);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
        DataCopyPad(gradPhiGm_[nd], u, write);
        DataCopyPad(gammaGradGm_[nd], gradGamma, column);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
    }
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::DrainV2C1Copies()
{
    for (uint32_t slot = 0; slot < DOUBLE_BUFFER; ++slot) {
        WaitV2C1CopySlot(slot);
    }
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::WaitV2C1CopySlot(uint32_t slot)
{
    if (c1CopyPending_[slot]) {
        const event_t event = GetV2C1CopyEvent(slot);
        WaitFlag<HardEvent::MTE3_V>(event);
        c1CopyPending_[slot] = false;
    }
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::ComputeInvRmsCoeff(LocalTensor<P>& invRms,
                                                                                LocalTensor<P>& coeff, uint32_t rows)
{
    auto* invRmsAddr = (__ubuf__ P*)invRms.GetPhyAddr();
    auto* coeffAddr = (__ubuf__ P*)coeff.GetPhyAddr();

    // Host 的 V1 批次最多 64 行，短批次只读取有效行。
    __VEC_SCOPE__
    {
        Reg::RegTensor<P> inv, grad, value, scale;
        Reg::RegTensor<uint32_t> indices;
        Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(indices), 0);
        auto mask = Reg::UpdateMask<P>(rows);
        Reg::Duplicate<P>(scale, -scaleMean_, mask);
        Reg::Gather(inv, invRmsAddr, indices, mask);
        Reg::Gather(grad, coeffAddr, indices, mask);
        Reg::Mul(value, inv, inv, mask);
        Reg::Mul(value, value, inv, mask);
        Reg::Mul(value, value, grad, mask);
        Reg::Mul(value, value, scale, mask);
        Reg::StoreAlign(coeffAddr, value, mask);
    }
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::MergeGammaPartials()
{
    if (blockIdx_ >= NUMBER_TWO * v1UsedCubeCoreNum_ || blockIdx_ % NUMBER_TWO != 0U) {
        return;
    }
    PipeBarrier<PIPE_ALL>();
    if (fullWaveRoute_ && UseResidualGroups() && !UsePhiPartials()) {
        // 提前残差归约会重置队列，保留后续 V3 所用布局。
        pipe_->Reset();
        pipe_->InitBuffer(vecInQueue0_, 1U, ND_BLOCK_SIZE * sizeof(P));
        pipe_->InitBuffer(vecInQueue1_, 1U, 64U * KIBIBYTE);
        pipe_->InitBuffer(vecOutQueueSmall_, 1U, UB_SMALL_QUEUE_BYTES);
        pipe_->InitBuffer(fp32TBuf_, DIRECT_CV_SCRATCH_BYTES);
    }
    constexpr uint32_t batchCols = 1024U;
    auto partials = fp32TBuf_.Get<P>();
    auto sum = partials[NUMBER_TWO * batchCols];
    const DataCopyPadExtParams<P> pad{false, 0U, 0U, ZERO};
    for (uint32_t nd = dealStartND_; nd < dealEndND_; nd += batchCols) {
        const uint32_t cols = Min(batchCols, dealEndND_ - nd);
        // wave 的每块和后面紧跟同宽补偿，只取和。末尾 64 列单独搬入。
        const uint32_t blockCols = fullWaveRoute_ ? Min(ND_BLOCK_SIZE, cols) : cols;
        const uint32_t blocks = cols / blockCols;
        const uint32_t copiedCols = blocks * blockCols;
        const uint32_t bytes = blockCols * sizeof(P);
        const DataCopyExtParams copy{static_cast<uint16_t>(blocks), bytes, fullWaveRoute_ ? bytes : 0U, 0U, 0U};
        for (uint32_t lane = 0U; lane < NUMBER_TWO; ++lane) {
            auto input = partials[lane * batchCols];
            const uint64_t offset = fullWaveRoute_ ? workspaceBuf_.GetGammaWaveStateOffset(lane, nd, nD_) :
                                                     workspaceBuf_.GetGammaPartialOffset(lane, nd, nD_);
            DataCopyPad(input, workSpaceGm_[offset], copy, pad);
            if (copiedCols < cols) {
                const DataCopyExtParams tail{1U, static_cast<uint32_t>((cols - copiedCols) * sizeof(P)), 0U, 0U, 0U};
                DataCopyPad(input[copiedCols], workSpaceGm_[offset + NUMBER_TWO * copiedCols], tail, pad);
            }
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
        Add(sum, partials, partials[batchCols], cols);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
        const DataCopyExtParams output{1U, static_cast<uint32_t>(cols * sizeof(P)), 0U, 0U, 0U};
        DataCopyPad(gammaGradGm_[nd], sum, output);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
    }
    PipeBarrier<PIPE_ALL>();
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::RestoreFullReductionQueues()
{
    PipeBarrier<PIPE_ALL>();
    pipe_->Reset();
    pipe_->InitBuffer(vecInQueue0_, DOUBLE_BUFFER, UB_MAIN_QUEUE_SLOT_BYTES);
    pipe_->InitBuffer(vecOutQueue1_, DOUBLE_BUFFER, UB_MAIN_QUEUE_SLOT_BYTES);
    pipe_->InitBuffer(vecInQueue1_, DOUBLE_BUFFER, UB_MAIN_QUEUE_SLOT_BYTES);
    pipe_->InitBuffer(vecOutQueueSmall_, 1, UB_SMALL_QUEUE_BYTES);
    pipe_->InitBuffer(fp32TBuf_, DIRECT_CV_SCRATCH_BYTES);
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::MergePhiPartials()
{
    RestoreFullReductionQueues();
    constexpr uint32_t maxColumns = 1024U;
    constexpr uint32_t vectorColumns = 64U;
    constexpr uint32_t batchPlanes = 8U;
    const uint64_t planeElements = fusionSize_ * nD_;
    const uint32_t colsPerCore = static_cast<uint32_t>(CeilDiv(planeElements, uint64_t(vecCoreNum_)));
    const uint32_t tileColumns = Min(maxColumns, MhcPreBackwardUtils::CeilAlign(colsPerCore, vectorColumns));
    const uint64_t partialBase = workspaceBuf_.GetPhiPartialBaseOffset(nD_);
    const uint32_t planes = static_cast<uint32_t>(CeilDiv(totalLength_, uint64_t(mmConfigC1_.l1K)));
    auto state = fp32TBuf_.Get<P>();
    for (uint64_t offset = uint64_t(blockIdx_) * tileColumns; offset < planeElements;
         offset += uint64_t(vecCoreNum_) * tileColumns) {
        const uint32_t columns = static_cast<uint32_t>(Min(uint64_t(tileColumns), planeElements - offset));
        Duplicate(state, static_cast<P>(0), NUMBER_TWO * columns);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID6);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID6);
        for (uint32_t first = 0; first < planes; first += batchPlanes) {
            const uint32_t count = Min(batchPlanes, planes - first);
            LocalTensor<P> input;
            vecInQueue0_.AllocTensor<P>(input);
            DataCopyExtParams params{};
            params.blockCount = count;
            params.blockLen = columns * sizeof(P);
            params.srcStride = (planeElements - columns) * sizeof(P);
            DataCopyPadExtParams<P> padding{false, 0, 0, 0};
            DataCopyPad(input, workSpaceGm_[partialBase + uint64_t(first) * planeElements + offset], params, padding);
            vecInQueue0_.EnQue(input);
            vecInQueue0_.DeQue<P>(input);
            __ubuf__ P* inputAddr = (__ubuf__ P*)input.GetPhyAddr();
            __ubuf__ P* stateAddr = (__ubuf__ P*)state.GetPhyAddr();
            __VEC_SCOPE__
            {
                Reg::MaskReg mask = Reg::CreateMask<P, Reg::MaskPattern::ALL>();
                Reg::RegTensor<P> sum, correction, value, adjusted, next, error;
                for (uint16_t col = 0U; col < columns; col += vectorColumns) {
                    Reg::LoadAlign(sum, stateAddr + col);
                    Reg::LoadAlign(correction, stateAddr + columns + col);
                    for (uint16_t plane = 0; plane < static_cast<uint16_t>(count); ++plane) {
                        Reg::LoadAlign(value, inputAddr + plane * columns + col);
                        Reg::Sub(adjusted, value, correction, mask);
                        Reg::Add(next, sum, adjusted, mask);
                        Reg::Sub(error, next, sum, mask);
                        Reg::Sub(correction, error, adjusted, mask);
                        Reg::Adds(sum, next, ZERO, mask);
                    }
                    Reg::StoreAlign(stateAddr + col, sum, mask);
                    Reg::StoreAlign(stateAddr + columns + col, correction, mask);
                }
            }
            vecInQueue0_.FreeTensor(input);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID6);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID6);
        DataCopyExtParams output{};
        output.blockCount = 1;
        output.blockLen = columns * sizeof(P);
        DataCopyPad(gradPhiGm_[offset], state, output);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
    }
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::ProcessResidualGroupPartial()
{
    const uint32_t slice = ResidualGroupLength();
    const uint64_t length = totalLength_ * 16U;
    const uint64_t begin = uint64_t(blockIdx_) * slice;
    if (begin >= length) {
        return;
    }
    PipeBarrier<PIPE_ALL>();
    pipe_->Reset();
    pipe_->InitBuffer(vecInQueue1_, 1U, 64U * KIBIBYTE);
    pipe_->InitBuffer(vecOutQueueSmall_, 1U, UB_SMALL_QUEUE_BYTES);
    pipe_->InitBuffer(fp32TBuf_, DIRECT_CV_SCRATCH_BYTES);
    auto input = vecInQueue1_.AllocTensor<P>();
    auto output = vecOutQueueSmall_.AllocTensor<P>();
    Duplicate(input, ZERO, MhcPreBackwardUtils::CeilAlign(slice, uint32_t(64U)));
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    const uint32_t count = static_cast<uint32_t>(Min(uint64_t(slice), length - begin));
    DataCopyExtParams copy{1U, static_cast<uint32_t>(count * sizeof(P)), 0U, 0U, 0U};
    DataCopyPadExtParams<P> padding{false, 0U, 0U, ZERO};
    DataCopyPad(input, workSpaceGm_[totalLength_ * fusionSize_ + begin], copy, padding);
    vecInQueue1_.EnQue(input);
    input = vecInQueue1_.DeQue<P>();
    uint32_t shape[2] = {1U, slice};
    auto scratch = fp32TBuf_.Get<uint8_t>();
    ReduceSum<P, Pattern::Reduce::AR, true>(output, input, scratch, shape, false);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    copy.blockLen = sizeof(P);
    DataCopyPad(workSpaceGm_[workspaceBuf_.GetAlphaGradOffset(blockIdx_) + ALPHA_RES_GROUP_PARTIAL_OFFSET], output,
                copy);
    PipeBarrier<PIPE_MTE3>();
    vecInQueue1_.FreeTensor(input);
    vecOutQueueSmall_.FreeTensor(output);
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::VFReduceResidualGroups(__ubuf__ P* output,
                                                                                    __ubuf__ P* partials)
{
    // 保持原RA树上半折叠到下半的顺序；组标量和一次收集后在寄存器中归约。
    __VEC_SCOPE__
    {
        uint32_t count = FP32_WAVE_RESIDUAL_CORES;
        auto full = Reg::UpdateMask<P>(count);
        Reg::RegTensor<uint32_t> index, wrapMask;
        Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(index), 0);
        for (uint16_t shift = 0U; shift < 3U; ++shift) {
            Reg::Add(index, index, index, full);
        }
        Reg::RegTensor<P> sums, upper;
        Reg::Gather(sums, partials, index, full);
        Reg::Duplicate(wrapMask, uint32_t(FP32_WAVE_RESIDUAL_CORES - 1U), full);
        for (uint16_t half = FP32_WAVE_RESIDUAL_CORES / 2U; half > 0U; half /= 2U) {
            Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(index), static_cast<int32_t>(half));
            Reg::And(index, index, wrapMask, full);
            Reg::Gather(upper, sums, index);
            uint32_t active = half;
            auto mask = Reg::UpdateMask<P>(active);
            Reg::Add(sums, sums, upper, mask);
        }
        Reg::Store<P>(output, sums, 1U);
    }
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::ProcessV3()
{
    if (tiling_->packedV3 != 0U) {
        const uint32_t alphaElements = usedVecCoreNum_ * ALPHA_GRAD_PADDING;
        const uint32_t inputElements = tiling_->v3InputElements;
        const uint32_t inputOffset = tiling_->v3InputOffset;
        auto input = fp32TBuf_.GetWithOffset<P>(inputElements, inputOffset);
        DataCopyExtParams copy{1U, static_cast<uint32_t>(inputElements * sizeof(P)), 0U, 0U, 0U};
        DataCopyPadExtParams<P> pad{};
        DataCopyPad(input, workSpaceGm_[workspaceBuf_.GetAlphaGradOffset(0)], copy, pad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
        ProcessV3AlphaGrad<true>(input);
        ProcessV3BiasGrad<true>(input[alphaElements]);
        return;
    }
    if (tiling_->v3FullQueues != 0U) {
        // V2 的 BF16 输入占用 8 KiB。V3 则从所有 Vector 核
        // 汇聚 FP32 归约结果，因此在需要汇聚时恢复完整队列。
        RestoreFullReductionQueues();
    }
    ProcessV3AlphaGrad();
    ProcessV3BiasGrad();
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::PrepareAlphaResDualPartials(bool dphiReady)
{
    if constexpr (!USE_HF32) {
        PipeBarrier<PIPE_ALL>();
        const bool twoOrFourGroups = totalLength_ == 2U * BS_BLOCK_SIZE || totalLength_ == 4U * BS_BLOCK_SIZE;
        const bool useCubeReady = !withGamma_ && !withGradXPost_ && totalLength_ >= 4U * BS_BLOCK_SIZE &&
                                  !UsePhiPartials() && vecCoreNum_ == NUMBER_TWO * GetBlockNum();
        const bool usePostCubeReady =
            !withGamma_ && withGradXPost_ && twoOrFourGroups && vecCoreNum_ == NUMBER_TWO * GetBlockNum();
        uint64_t start = 0;
        uint64_t end = 0;
        LocalTensor<P> prefetchedPhi;
        bool usePrefetchedPhi = false;
        if ASCEND_IS_AIV {
            if (blockIdx_ < usedVecCoreNum_) {
                const uint64_t length = static_cast<uint64_t>(N_) * N_ * nD_;
                const uint64_t blocks = CeilDiv(length, uint64_t(ALPHA_RES_LANES));
                const uint64_t perCore = CeilDiv(blocks, uint64_t(usedVecCoreNum_));
                start = static_cast<uint64_t>(blockIdx_) * perCore * ALPHA_RES_LANES;
                end = Min(length, start + perCore * ALPHA_RES_LANES);
                const uint64_t c0Elements = BS_BLOCK_SIZE * (ND_BLOCK_SIZE / NUMBER_TWO);
                usePrefetchedPhi =
                    !withGamma_ && (twoOrFourGroups || useCubeReady) && start < end && end - start <= c0Elements;
                if (usePrefetchedPhi) {
                    prefetchedPhi = c0ResultTBuf_.Get<P>();
                    DataCopyExtParams copy{1U, static_cast<uint32_t>((end - start) * sizeof(P)), 0U, 0U, 0U};
                    DataCopyPadExtParams<P> pad{};
                    DataCopyPad(prefetchedPhi, phiGm_[2U * N_ * nD_ + start], copy, pad);
                }
            }
        }
        if (!dphiReady && (useCubeReady || usePostCubeReady)) {
            constexpr uint16_t CUBE_SYNC = 11U;
            constexpr uint16_t DPHI_READY = 15U;
            if ASCEND_IS_AIC {
                // 原补偿区间跨多个 AIC 的列。收齐所有 Fixpipe 写回后，再通知配对 AIV。
                CrossCoreSetFlag<0, PIPE_FIX>(CUBE_SYNC);
                CrossCoreWaitFlag<0, PIPE_S>(CUBE_SYNC);
                CrossCoreSetFlag<4, PIPE_S>(DPHI_READY);
                CrossCoreSetFlag<4, PIPE_S>(DPHI_READY + AIV_SECOND_FLAG_OFFSET);
            }
            if ASCEND_IS_AIV {
                CrossCoreWaitFlag<4, PIPE_MTE2>(DPHI_READY);
            }
        } else if (!dphiReady) {
            SyncAll<false>();
        }
        if ASCEND_IS_AIV {
            if (blockIdx_ < usedVecCoreNum_) {
                // 无 post 的 Cube 就绪路径直接写回分道部分和，带 post 的就绪通知仅用于同步。
                ProcessAlphaResDualPartials(start, end, prefetchedPhi, usePrefetchedPhi, useCubeReady);
            }
        }
        PipeBarrier<PIPE_ALL>();
        SyncAll<false>();
    }
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::ProcessAlphaResDualPartials(uint64_t start, uint64_t end,
                                                                                         LocalTensor<P> prefetchedPhi,
                                                                                         bool usePrefetchedPhi,
                                                                                         bool writeLanePartials)
{
    constexpr uint32_t LANES = ALPHA_RES_LANES;
    constexpr uint32_t TILE = 8U * KIBIBYTE / sizeof(P);
    auto state = fp32TBuf_.GetWithOffset<P>(4U * LANES, 0U);
    Duplicate(state, static_cast<P>(0), 4U * LANES);
    PipeBarrier<PIPE_V>();
    for (uint64_t offset = start; offset < end; offset += TILE) {
        const uint32_t count = static_cast<uint32_t>(Min(uint64_t(TILE), end - offset));
        LocalTensor<P> phi;
        auto grad = vecInQueue1_.AllocTensor<P>();
        DataCopyExtParams copy{1U, static_cast<uint32_t>(count * sizeof(P)), 0U, 0U, 0U};
        DataCopyPadExtParams<P> pad;
        if (usePrefetchedPhi) {
            phi = prefetchedPhi[offset - start];
        } else {
            vecInQueue0_.AllocTensor<P>(phi);
            DataCopyPad(phi, phiGm_[2U * N_ * nD_ + offset], copy, pad);
        }
        DataCopyPad(grad, gradPhiGm_[2U * N_ * nD_ + offset], copy, pad);
        if (!usePrefetchedPhi) {
            vecInQueue0_.EnQue(phi);
        }
        vecInQueue1_.EnQue(grad);
        if (!usePrefetchedPhi) {
            vecInQueue0_.DeQue<P>(phi);
        }
        grad = vecInQueue1_.DeQue<P>();
        auto ptr = (__ubuf__ P*)state.GetPhyAddr();
        auto p = (__ubuf__ P*)phi.GetPhyAddr();
        auto g = (__ubuf__ P*)grad.GetPhyAddr();
        __VEC_SCOPE__
        {
            Reg::RegTensor<P> sum, correction, absolute, absoluteProducts, x, y, product, adjusted, next, error;
            Reg::RegTensor<P> splitX, splitY, highX, highY, lowX, lowY, productError, temp;
            Reg::LoadAlign(sum, ptr);
            Reg::LoadAlign(correction, ptr + LANES);
            Reg::LoadAlign(absolute, ptr + 2U * LANES);
            Reg::LoadAlign(absoluteProducts, ptr + 3U * LANES);
            uint32_t remaining = count;
            for (uint16_t i = 0U; i < (count + LANES - 1U) / LANES; ++i) {
                auto mask = Reg::UpdateMask<P>(remaining);
                Reg::LoadAlign(x, p + i * LANES);
                Reg::LoadAlign(y, g + i * LANES);
                Reg::Mul(product, x, y, mask);
                Reg::Sub(adjusted, product, correction, mask);
                Reg::Add(next, sum, adjusted, mask);
                Reg::Sub(error, next, sum, mask);
                Reg::Sub(correction, error, adjusted, mask);
                Reg::Adds(sum, next, ZERO, mask);
                // Dekker分解恢复乘积低位；Kahan只补偿相加，不能恢复已舍入乘积。
                Reg::Muls(splitX, x, static_cast<P>(4097.0f), mask);
                Reg::Muls(splitY, y, static_cast<P>(4097.0f), mask);
                Reg::Sub(temp, splitX, x, mask);
                Reg::Sub(highX, splitX, temp, mask);
                Reg::Sub(lowX, x, highX, mask);
                Reg::Sub(temp, splitY, y, mask);
                Reg::Sub(highY, splitY, temp, mask);
                Reg::Sub(lowY, y, highY, mask);
                Reg::Mul(productError, highX, highY, mask);
                Reg::Sub(productError, productError, product, mask);
                Reg::Mul(temp, highX, lowY, mask);
                Reg::Add(productError, productError, temp, mask);
                Reg::Mul(temp, lowX, highY, mask);
                Reg::Add(productError, productError, temp, mask);
                Reg::Mul(temp, lowX, lowY, mask);
                Reg::Add(productError, productError, temp, mask);
                Reg::Sub(adjusted, productError, correction, mask);
                Reg::Add(next, sum, adjusted, mask);
                Reg::Sub(error, next, sum, mask);
                Reg::Sub(correction, error, adjusted, mask);
                Reg::Adds(sum, next, ZERO, mask);
                Reg::Abs(error, product, mask);
                Reg::Add(absoluteProducts, absoluteProducts, error, mask);
                Reg::Abs(x, x, mask);
                Reg::Add(absolute, absolute, x, mask);
            }
            auto full = Reg::CreateMask<P, Reg::MaskPattern::ALL>();
            Reg::StoreAlign(ptr, sum, full);
            Reg::StoreAlign(ptr + LANES, correction, full);
            Reg::StoreAlign(ptr + 2U * LANES, absolute, full);
            Reg::StoreAlign(ptr + 3U * LANES, absoluteProducts, full);
        }
        PipeBarrier<PIPE_V>();
        if (!usePrefetchedPhi) {
            vecInQueue0_.FreeTensor(phi);
        }
        vecInQueue1_.FreeTensor(grad);
    }
    const uint64_t output = workspaceBuf_.GetAlphaGradOffset(blockIdx_) + ALPHA_GRAD_SHAPE_3_OFFSET;
    auto stateAddr = (__ubuf__ P*)state.GetPhyAddr();
    const bool useTree = !withGamma_ && !withGradXPost_ && totalLength_ == 2U * BS_BLOCK_SIZE;
    if (useTree || writeLanePartials) {
        constexpr uint32_t PARTIAL_OFFSET = 4U * LANES * sizeof(P);
        auto partial = fp32TBuf_.GetWithOffset<P>(8U, PARTIAL_OFFSET);
        auto partialAddr = (__ubuf__ P*)partial.GetPhyAddr();
        if (useTree) {
            VFReduceAlphaResDualLanes<LANES, true>(stateAddr, partialAddr);
        } else {
            VFReduceAlphaResDualLanes<LANES, false>(stateAddr, partialAddr);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        DataCopyExtParams copy{1U, 4U * sizeof(P), 0U, 0U, 0U};
        // 保留 GM 首元素。UB 暂存区由第二道同步前的流水排空保护。
        DataCopyPad(workSpaceGm_[output + 1U], partial, copy);
        return;
    }

    auto partial = vecInQueue1_.AllocTensor<P>();
    DataCopyExtParams copy{1U, 8U * sizeof(P), 0U, 0U, 0U};
    DataCopyPadExtParams<P> pad;
    DataCopyPad(partial, workSpaceGm_[output], copy, pad);
    vecInQueue1_.EnQue(partial);
    partial = vecInQueue1_.DeQue<P>();
    // 复用 alpha 第三组的对齐 padding，保留原 alpha[2]。
    Adds(partial, partial, ZERO, 8U);
    PipeBarrier<PIPE_V>();
    VFReduceAlphaResDualLanes<LANES, false>(stateAddr, (__ubuf__ P*)partial.GetPhyAddr() + 1U);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    DataCopyPad(workSpaceGm_[output], partial, copy);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    vecInQueue1_.FreeTensor(partial);
}

template <class T, class P, bool USE_HF32>
template <uint32_t LANES, bool USE_TREE>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::VFReduceAlphaResDualLanes(__ubuf__ P* stateAddr,
                                                                                       __ubuf__ P* outputAddr)
{
    __VEC_SCOPE__
    {
        uint32_t oneLane = 1U;
        auto one = Reg::UpdateMask<P>(oneLane);
        auto full = Reg::CreateMask<P, Reg::MaskPattern::ALL>();
        Reg::RegTensor<P> sum, correction, next;
        if constexpr (USE_TREE) {
            Reg::RegTensor<uint32_t> indices, shifted;
            Reg::RegTensor<P> right, rightCorrection, virtualRight, error, rightError;
            Reg::LoadAlign(sum, stateAddr);
            Reg::LoadAlign(correction, stateAddr + LANES);
            Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(indices), 0);
            Reg::Duplicate(shifted, 0U, full);
            // 每层用 TwoSum 保留两个部分和相加产生的舍入余量，再合并原有补偿。
            for (uint16_t stride = LANES / 2U; stride != 0U; stride >>= 1U) {
                uint32_t active = stride;
                auto mask = Reg::UpdateMask<P>(active);
                Reg::Adds(shifted, indices, static_cast<uint32_t>(stride), mask);
                Reg::Gather(right, sum, shifted);
                Reg::Gather(rightCorrection, correction, shifted);
                Reg::Add(next, sum, right, mask);
                Reg::Sub(virtualRight, next, sum, mask);
                Reg::Sub(error, next, virtualRight, mask);
                Reg::Sub(error, sum, error, mask);
                Reg::Sub(rightError, right, virtualRight, mask);
                Reg::Add(error, error, rightError, mask);
                Reg::Add(correction, correction, rightCorrection, mask);
                Reg::Sub(correction, correction, error, mask);
                Reg::Adds(sum, next, ZERO, mask);
            }
        } else {
            Reg::RegTensor<uint32_t> index;
            Reg::RegTensor<P> value, adjusted, delta;
            Reg::Duplicate(sum, ZERO, one);
            Reg::Duplicate(correction, ZERO, one);
            for (uint16_t lane = 0U; lane < LANES; ++lane) {
                Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(index), static_cast<int32_t>(lane));
                // 固定顺序合并sum和-correction，避免VF内按分段编号分支。
                Reg::Gather(value, stateAddr, index, one);
                Reg::Sub(adjusted, value, correction, one);
                Reg::Add(next, sum, adjusted, one);
                Reg::Sub(delta, next, sum, one);
                Reg::Sub(correction, delta, adjusted, one);
                Reg::Add(sum, sum, adjusted, one);
                Reg::Gather(value, stateAddr + LANES, index, one);
                Reg::Muls(value, value, static_cast<P>(-1), one);
                Reg::Sub(adjusted, value, correction, one);
                Reg::Add(next, sum, adjusted, one);
                Reg::Sub(delta, next, sum, one);
                Reg::Sub(correction, delta, adjusted, one);
                Reg::Add(sum, sum, adjusted, one);
            }
        }
        Reg::Store<P>(outputAddr, sum, 1U);
        Reg::Muls(correction, correction, static_cast<P>(-1), one);
        Reg::Store<P>(outputAddr + 3U, correction, 1U);
        Reg::RegTensor<P> absolute, reduced;
        Reg::LoadAlign(absolute, stateAddr + 2U * LANES);
        Reg::Reduce<Reg::ReduceType::SUM>(reduced, absolute, full);
        Reg::Store<P>(outputAddr + 1U, reduced, 1U);
        Reg::LoadAlign(absolute, stateAddr + 3U * LANES);
        Reg::Reduce<Reg::ReduceType::SUM>(reduced, absolute, full);
        Reg::Store<P>(outputAddr + 2U, reduced, 1U);
    }
}

template <class T, class P, bool USE_HF32>
__aicore__ inline LocalTensor<P> MhcPreBackwardKernel<T, P, USE_HF32>::ReduceV3AlphaPrePost()
{
    constexpr uint32_t PRE_POST_COLS = ALPHA_GRAD_SHAPE_3_OFFSET;
    auto input = vecInQueue1_.AllocTensor<P>();
    auto output = vecOutQueueSmall_.AllocTensor<P>();
    DataCopyExtParams copy{static_cast<uint16_t>(usedVecCoreNum_), static_cast<uint32_t>(PRE_POST_COLS * sizeof(P)),
                           static_cast<uint32_t>((ALPHA_GRAD_PADDING - PRE_POST_COLS) * sizeof(P)), 0U, 0U};
    DataCopyPadExtParams<P> pad{};
    DataCopyPad(input, workSpaceGm_[workspaceBuf_.GetAlphaGradOffset(0)], copy, pad);
    vecInQueue1_.EnQue(input);
    input = vecInQueue1_.DeQue<P>();
    VFDoV3ProcessAlphaGrad<PRE_POST_COLS>((__ubuf__ P*)output.GetPhyAddr(), (__ubuf__ P*)input.GetPhyAddr());
    PipeBarrier<PIPE_V>();
    vecInQueue1_.FreeTensor(input);
    return output;
}

template <class T, class P, bool USE_HF32>
template <bool PRELOADED, bool PRE_POST_REDUCED>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::ProcessV3AlphaGrad(LocalTensor<P> alphaGradInLocal,
                                                                                LocalTensor<P> alphaGradOutLocal)
{
    constexpr uint32_t RES_OFFSET = ALPHA_GRAD_SHAPE_3_OFFSET;
    constexpr uint32_t RES_COLS = ALPHA_GRAD_PADDING - RES_OFFSET;
    DataCopyParams dataCopyParams;
    if constexpr (!PRELOADED) {
        alphaGradInLocal = vecInQueue1_.AllocTensor<P>();
    }
    if constexpr (!PRE_POST_REDUCED) {
        alphaGradOutLocal = vecOutQueueSmall_.AllocTensor<P>();
    }
    if constexpr (!PRELOADED) {
        if constexpr (PRE_POST_REDUCED) {
            DataCopyExtParams copy{static_cast<uint16_t>(usedVecCoreNum_), static_cast<uint32_t>(RES_COLS * sizeof(P)),
                                   static_cast<uint32_t>(RES_OFFSET * sizeof(P)), 0U, 0U};
            DataCopyPadExtParams<P> pad{};
            DataCopyPad(alphaGradInLocal, workSpaceGm_[workspaceBuf_.GetAlphaGradOffset(0) + RES_OFFSET], copy, pad);
        } else {
            dataCopyParams.blockCount = 1;
            dataCopyParams.blockLen = usedVecCoreNum_ * ALPHA_GRAD_PADDING * sizeof(P);
            dataCopyParams.srcStride = 0;
            dataCopyParams.dstStride = 0;
            DataCopyPadParams dataCopyPadParams;
            dataCopyPadParams.isPad = false;
            DataCopyPad(alphaGradInLocal, workSpaceGm_[workspaceBuf_.GetAlphaGradOffset(0)], dataCopyParams,
                        dataCopyPadParams);
        }
        vecInQueue1_.EnQue(alphaGradInLocal);
        alphaGradInLocal = vecInQueue1_.DeQue<P>();
    }
    auto out = (__ubuf__ P*)alphaGradOutLocal.GetPhyAddr();
    auto in = (__ubuf__ P*)alphaGradInLocal.GetPhyAddr();
    if constexpr (PRE_POST_REDUCED) {
        VFDoV3ProcessAlphaGrad<RES_COLS>(out + RES_OFFSET, in);
    } else {
        VFDoV3ProcessAlphaGrad(out, in);
    }
    if (UseResidualGroups()) {
        const uint32_t groups = static_cast<uint32_t>(CeilDiv(totalLength_ * 16U, uint64_t(ResidualGroupLength())));
        LocalTensor<P> partial;
        vecInQueue0_.AllocTensor<P>(partial);
        constexpr uint32_t GROUP_UB_COLS = 8U;
        Duplicate(partial, ZERO, FP32_WAVE_RESIDUAL_CORES * GROUP_UB_COLS);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        DataCopyExtParams copy{static_cast<uint16_t>(groups), sizeof(P),
                               static_cast<uint32_t>((ALPHA_GRAD_PADDING - 1U) * sizeof(P)), 0U, 0U};
        DataCopyPadExtParams<P> pad{true, 0U, 0U, ZERO};
        DataCopyPad(partial, workSpaceGm_[workspaceBuf_.GetAlphaGradOffset(0U) + ALPHA_RES_GROUP_PARTIAL_OFFSET], copy,
                    pad);
        vecInQueue0_.EnQue(partial);
        vecInQueue0_.DeQue<P>(partial);
        VFReduceResidualGroups((__ubuf__ P*)alphaGradOutLocal[16U].GetPhyAddr(), (__ubuf__ P*)partial.GetPhyAddr());
        PipeBarrier<PIPE_V>();
        vecInQueue0_.FreeTensor(partial);
    } else if (fullWaveRoute_ && N_ == 4U) {
        ReduceAlphaResidual((__ubuf__ P*)alphaGradOutLocal.GetPhyAddr(), (__ubuf__ P*)alphaGradInLocal.GetPhyAddr());
    }
    SetFlag<HardEvent::V_S>(EVENT_ID2);
    WaitFlag<HardEvent::V_S>(EVENT_ID2);
    alphaGradOutLocal.SetValue(1, alphaGradOutLocal.GetValue(ALPHA_GRAD_SHAPE_2_OFFSET));
    P resGradient = alphaGradOutLocal.GetValue(ALPHA_GRAD_SHAPE_3_OFFSET);
    if constexpr (!USE_HF32) {
        const P scale = alphaGm_.GetValue(2U);
        const P absScale = scale < ZERO ? -scale : scale;
        constexpr P MIN_NORMAL = static_cast<P>(1.17549435e-38f);
        constexpr P MAX_FINITE = static_cast<P>(3.402823466e38f);
        if (!(fullWaveRoute_ && N_ == 4U) && absScale >= MIN_NORMAL && absScale <= MAX_FINITE) {
            const P dot = alphaGradOutLocal.GetValue(ALPHA_GRAD_SHAPE_3_OFFSET + 1U) +
                          alphaGradOutLocal.GetValue(ALPHA_GRAD_SHAPE_3_OFFSET + 4U);
            const P dual = dot / scale;
            const P absDot = dot < ZERO ? -dot : dot;
            const P absProducts = alphaGradOutLocal.GetValue(ALPHA_GRAD_SHAPE_3_OFFSET + 3U);
            const P absPhi = alphaGradOutLocal.GetValue(ALPHA_GRAD_SHAPE_3_OFFSET + 2U);
            const P absGradient = resGradient < ZERO ? -resGradient : resGradient;
            // 缩放梯度可能下溢时保留原路径；该保护依据FP32舍入尺度，不依赖精度验收门限。
            const P underflowBound = 2U * MIN_NORMAL * (absPhi / absScale);
            // 无明显相消时，额外收缩可能放大C1逐元素舍入，保留原归约。
            // 条件数sum(abs(phi*dphi))/abs(sum(phi*dphi))>2表示至少一半幅值被相消。
            const bool cancellation = absProducts <= MAX_FINITE && absProducts > absDot * static_cast<P>(2.0f);
            if (cancellation && dual >= -MAX_FINITE && dual <= MAX_FINITE && absGradient <= MAX_FINITE &&
                underflowBound <= absGradient * static_cast<P>(5.960464477539063e-8f)) {
                resGradient = dual;
            }
        }
    }
    alphaGradOutLocal.SetValue(2, resGradient);
    vecOutQueueSmall_.EnQue(alphaGradOutLocal);
    alphaGradOutLocal = vecOutQueueSmall_.DeQue<P>();
    PipeBarrier<PIPE_V>();
    dataCopyParams.blockCount = 1;
    dataCopyParams.blockLen = ALPHA_GRAD_LAST_DIM_SIZE * sizeof(P);
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = 0;
    DataCopyPad(alphaGradGm_, alphaGradOutLocal, dataCopyParams);
    if constexpr (!PRELOADED) {
        vecInQueue1_.FreeTensor(alphaGradInLocal);
    }
    vecOutQueueSmall_.FreeTensor(alphaGradOutLocal);
}

template <class T, class P, bool USE_HF32>
template <bool PRELOADED>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::ProcessV3BiasGrad(LocalTensor<P> biasGradInLocal)
{
    LocalTensor<uint8_t> tmpLocal = fp32TBuf_.GetWithOffset<uint8_t>(V3BiasScratchBytes(N_, fusionSize_), 0U);
    constexpr bool isReuse = false;
    if constexpr (!PRELOADED) {
        biasGradInLocal = vecInQueue1_.AllocTensor<P>();
    }
    LocalTensor<P> biasGradOutLocal = vecOutQueueSmall_.AllocTensor<P>();
    DataCopyParams dataCopyParams;
    dataCopyParams.blockCount = 1;
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = 0;
    if constexpr (!PRELOADED) {
        dataCopyParams.blockLen = fusionSize_ * usedVecCoreNum_ * sizeof(P);
        DataCopyPadParams dataCopyPadParams;
        dataCopyPadParams.isPad = false;
        DataCopyPad(biasGradInLocal, workSpaceGm_[workspaceBuf_.GetBiasGradOffset(0)], dataCopyParams,
                    dataCopyPadParams);
        vecInQueue1_.EnQue(biasGradInLocal);
        biasGradInLocal = vecInQueue1_.DeQue<P>();
    }
    uint32_t biasGradShapeSrc[] = {usedVecCoreNum_, fusionSize_};
    ReduceSum<P, AscendC::Pattern::Reduce::RA, isReuse>(biasGradOutLocal, biasGradInLocal, tmpLocal, biasGradShapeSrc,
                                                        true);
    if constexpr (!USE_HF32) {
        if (usedVecCoreNum_ > 1U) {
            PipeBarrier<PIPE_V>();
            VFAccumulatePreBias<true, true>(nullptr, (__ubuf__ P*)biasGradOutLocal.GetPhyAddr(),
                                            (__ubuf__ P*)biasGradInLocal.GetPhyAddr(), usedVecCoreNum_);
        }
    }
    vecOutQueueSmall_.EnQue(biasGradOutLocal);
    biasGradOutLocal = vecOutQueueSmall_.DeQue<P>();
    dataCopyParams.blockCount = 1;
    dataCopyParams.blockLen = fusionSize_ * sizeof(P);
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = 0;
    DataCopyPad(gradBiasGm_[0], biasGradOutLocal, dataCopyParams);
    if constexpr (!PRELOADED) {
        vecInQueue1_.FreeTensor(biasGradInLocal);
    }
    vecOutQueueSmall_.FreeTensor(biasGradOutLocal);
}

template <class T, class P, bool USE_HF32>
template <uint32_t COLS>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::VFDoV3ProcessAlphaGrad(__ubuf__ P* alphaGradOut,
                                                                                    __ubuf__ P* alphaGradIn)
{
    __VEC_SCOPE__
    {
        Reg::RegTensor<P> sumReg, correctionReg, adjustedReg, nextReg, errorReg;
        Reg::Duplicate(sumReg, 0);
        Reg::Duplicate(correctionReg, 0);
        uint32_t dealMask = COLS;
        Reg::MaskReg mask = Reg::UpdateMask<P>(dealMask);
        for (uint16_t vcIdx = 0; vcIdx < static_cast<uint16_t>(usedVecCoreNum_); ++vcIdx) {
            uint32_t elemOffset = vcIdx * COLS;
            Reg::RegTensor<P> alphaGradInReg;
            Reg::LoadAlign(alphaGradInReg, alphaGradIn + elemOffset);
            Reg::Sub(adjustedReg, alphaGradInReg, correctionReg, mask);
            Reg::Add(nextReg, sumReg, adjustedReg, mask);
            Reg::Sub(errorReg, nextReg, sumReg, mask);
            Reg::Sub(correctionReg, errorReg, adjustedReg, mask);
            Reg::Adds(sumReg, nextReg, ZERO, mask);
        }
        Reg::StoreAlign(alphaGradOut, sumReg, mask);
    }
}

template <class T, class P, bool USE_HF32>
__aicore__ inline uint32_t MhcPreBackwardKernel<T, P, USE_HF32>::HeadIndex(uint32_t nd) const
{
    // Host 保证 D<=16384、N<=8。对 0<=nd<N*D，ceil(2^32/D) 的误差小于相邻商的间距，
    // 因而乘法高位与 nd/D 严格相同，不改变 head 边界和输入地址。
    return static_cast<uint32_t>((static_cast<uint64_t>(nd) * dReciprocal_) >> 32U);
}

template <class T, class P, bool USE_HF32>
__aicore__ inline uint32_t MhcPreBackwardKernel<T, P, USE_HF32>::HeadColumn(uint32_t nd) const
{
    return nd - HeadIndex(nd) * D_;
}

template <class T, class P, bool USE_HF32>
template <uint16_t cols>
__aicore__ inline typename MhcPreBackwardKernel<T, P, USE_HF32>::V2RowSlice
MhcPreBackwardKernel<T, P, USE_HF32>::GetV2RowSlice(uint32_t bsRows, uint32_t paddedRows, uint32_t chunk,
                                                    bool pairGrad) const
{
    constexpr uint32_t ROWS = V2_CHUNK_ELEMENTS / cols;
    constexpr uint32_t PARTS = V2_TILE_ROWS_PER_AIV / ROWS;
    const uint32_t tile = chunk / PARTS;
    const uint32_t part = chunk % PARTS;
    const uint32_t halfRows =
        Min(uint32_t(MATMUL_WRITE_OFFSET_M), paddedRows - tile * MATMUL_WRITE_OFFSET_M) / NUMBER_TWO;
    const uint32_t row = tile * MATMUL_WRITE_OFFSET_M + (blockIdx_ % NUMBER_TWO) * halfRows + part * ROWS;
    const uint32_t copyRows = Min(ROWS, halfRows - part * ROWS);
    const uint32_t validRows = row < bsRows ? Min(copyRows, bsRows - row) : 0U;
    // pairGrad 仅用于完整 512 行组、无 post、同 head 的 128 列块。
    // 首片搬入并出队，次片使用高半槽并归还。
    const uint32_t gradSlot = (pairGrad ? tile : chunk) % DOUBLE_BUFFER;
    const uint32_t gradOffset = pairGrad ? part * V2_CHUNK_ELEMENTS : 0U;
    return {tile,
            part,
            row,
            copyRows,
            validRows,
            (part + 1U) * ROWS >= halfRows,
            gradSlot,
            gradOffset,
            pairGrad ? NUMBER_TWO * ROWS : validRows,
            !pairGrad || part == 1U};
}

template <class T, class P, bool USE_HF32>
template <uint16_t cols>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::PrefetchV2Rows(uint32_t nd, uint64_t bsStart,
                                                                            uint32_t headColumn,
                                                                            const V2RowSlice& slice)
{
    if (slice.validRows == 0U) {
        return;
    }
    constexpr uint32_t COLS = cols;
    const uint64_t row = bsStart + slice.row;
    DataCopyExtParams params{};
    params.blockCount = slice.validRows;
    params.blockLen = COLS * sizeof(T);
    params.srcStride = (nD_ - COLS) * sizeof(T);
    params.dstStride = 0;
    DataCopyPadExtParams<T> pad;
    if (slice.gradOffset == 0U) {
        auto& input = v2InputSlots_[slice.gradSlot];
        vecInQueue0_.AllocTensor<T>(input);
        auto gradParams = params;
        gradParams.blockCount = slice.gradRows;
        if (headColumn + COLS <= D_) {
            gradParams.srcStride = (D_ - COLS) * sizeof(T);
            DataCopyPad(input, gradHInGm_[row * D_ + headColumn], gradParams, pad);
        } else {
            constexpr uint32_t HEAD_COLS = ND_BLOCK_SIZE / NUMBER_TWO;
            gradParams.blockLen = HEAD_COLS * sizeof(T);
            gradParams.srcStride = (D_ - HEAD_COLS) * sizeof(T);
            // GM 到 UB 的目标间隔以 32 字节块计。
            gradParams.dstStride = (COLS - HEAD_COLS) * sizeof(T) / CUBE_BLOCK_BYTES;
            for (uint32_t col = 0; col < COLS; col += HEAD_COLS) {
                DataCopyPad(input[col], gradHInGm_[row * D_ + HeadColumn(nd + col)], gradParams, pad);
            }
        }
        if (withGradXPost_) {
            DataCopyPad(input[V2_CHUNK_ELEMENTS], gradXPostOptionalGm_[row * nD_ + nd], params, pad);
        }
        vecInQueue0_.EnQue(input);
    }
    auto x = vecInQueue1_.AllocTensor<T>();
    DataCopyPad(x, xGm_[row * nD_ + nd], params, pad);
    vecInQueue1_.EnQue(x);
}

template <class T, class P, bool USE_HF32>
template <uint16_t cols, bool hasGamma>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::ProcessV2Rows(uint32_t nd, uint64_t bsStart,
                                                                           uint32_t bsRows, LocalTensor<P>& sum,
                                                                           bool reuseRowCoefficients)
{
    constexpr uint32_t COLS = cols;
    constexpr uint32_t ROWS = V2_CHUNK_ELEMENTS / COLS;
    // HF32 的两种列宽共用双槽起址，跨块只等待即将复用的槽。
    constexpr uint32_t SLOT_COLS = USE_HF32 ? ND_BLOCK_SIZE : COLS;
    constexpr uint32_t C1_SLOT_BYTES = V2NzSlotBytes(SLOT_COLS, sizeof(P));
    constexpr uint32_t COEFF_OFFSET = V2CoefficientOffset(SLOT_COLS, sizeof(P));
    constexpr uint32_t PARTS = V2_TILE_ROWS_PER_AIV / ROWS;
    const uint32_t paddedRows = MhcPreBackwardUtils::CeilAlign(bsRows, DIRECT_TOKEN_ALIGNMENT);
    const uint32_t fullTiles = paddedRows / MATMUL_WRITE_OFFSET_M;
    const uint32_t tailRows = paddedRows % MATMUL_WRITE_OFFSET_M;
    const uint32_t chunks = fullTiles * PARTS + CeilDiv(tailRows / NUMBER_TWO, ROWS);
    // 多个 C0 包用同一源步长，最后一包不完整时只在单包路径截取有效行。
    const bool partitionCoefficients =
        USE_HF32 && (bsRows <= MATMUL_WRITE_OFFSET_M || bsRows % MATMUL_WRITE_OFFSET_M == 0U);
    const uint32_t coefficientRows = partitionCoefficients ? BS_BLOCK_SIZE / NUMBER_TWO : BS_BLOCK_SIZE;
    const bool keepCoefficients = !hasGamma && keepWaveCoefficients_;
    LocalTensor<P> invRmsCoeffUb;
    LocalTensor<P> hPreUb;
    if (keepCoefficients) {
        invRmsCoeffUb = waveCoeffTBuf_.GetWithOffset<P>(BS_BLOCK_SIZE, 0U);
        hPreUb = waveCoeffTBuf_.GetWithOffset<P>(BS_BLOCK_SIZE * N_, BS_BLOCK_SIZE * sizeof(P));
    } else {
        invRmsCoeffUb = fp32TBuf_.GetWithOffset<P>(coefficientRows, COEFF_OFFSET);
        hPreUb = fp32TBuf_.GetWithOffset<P>(coefficientRows * N_, COEFF_OFFSET + coefficientRows * sizeof(P));
    }
    const uint32_t head = HeadIndex(nd);
    const uint32_t headColumn = nd - head * D_;
    const bool pairGrad =
        USE_HF32 && !withGradXPost_ && COLS == ND_BLOCK_SIZE && bsRows == BS_BLOCK_SIZE && headColumn + COLS <= D_;
    const auto first = GetV2RowSlice<cols>(bsRows, paddedRows, 0U, pairGrad);
    const uint32_t gammaOffset = USE_HF32 && hasGamma ? tiling_->hf32GammaInputOffset : 0U;
    const bool loadGamma = hasGamma && gammaOffset == 0U && (!USE_HF32 || ordinaryBsMajor_ || bsStart == 0U);
    if (!USE_HF32 || (first.validRows != 0U && (!reuseRowCoefficients || loadGamma))) {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
    }
    DataCopyExtParams coeff{1U, 0U, 0U, 0U, 0U};
    DataCopyPadExtParams<P> pad{false, 0U, 0U, static_cast<P>(0)};
    LocalTensor<P> gammaInput;
    if (first.validRows != 0U) {
        // 系数与首片输入共用MTE2，首片出队等待两者就绪。
        if constexpr (hasGamma) {
            constexpr uint32_t gammaSlotBytes = ND_BLOCK_SIZE * sizeof(P);
            const uint32_t offset = gammaOffset == 0U ? gammaSlotBytes : gammaOffset + (nd - dealStartND_) * sizeof(P);
            gammaInput = fp32TBuf_.GetWithOffset<P>(COLS, offset);
            // HF32 ND 主序下，低位 gamma 槽在同一列块的后续 BS 组复用。
            if (loadGamma) {
                coeff.blockLen = COLS * sizeof(P);
                DataCopyPad(gammaInput, gammaGm_[nd], coeff, pad);
            }
        }
        if (!reuseRowCoefficients) {
            const uint32_t ownedRows = Min(paddedRows, MATMUL_WRITE_OFFSET_M) / NUMBER_TWO;
            const uint32_t rowsPerCopy = partitionCoefficients ? Min(ownedRows, bsRows - first.row) : bsRows;
            const uint64_t sourceRow = bsStart + (partitionCoefficients ? first.row : 0U);
            coeff.blockCount = partitionCoefficients && fullTiles > 1U ? fullTiles : 1U;
            coeff.blockLen = rowsPerCopy * N_ * sizeof(P);
            coeff.srcStride = partitionCoefficients ? coeff.blockLen : 0U;
            DataCopyPad(hPreUb, hPreGm_[sourceRow * N_], coeff, pad);
            coeff.blockLen = rowsPerCopy * sizeof(P);
            coeff.srcStride = partitionCoefficients ? coeff.blockLen : 0U;
            DataCopyPad(invRmsCoeffUb, workSpaceGm_[workspaceBuf_.GetInvRmsCoeffOffset(sourceRow)], coeff, pad);
        }
    }
    if constexpr (hasGamma && !USE_HF32) {
        if (bsStart == 0U) {
            Duplicate(sum, static_cast<P>(0), NUMBER_TWO * COLS);
            PipeBarrier<PIPE_V>();
        }
    }
    const uint32_t secondHeadOffset =
        COLS > ND_BLOCK_SIZE / NUMBER_TWO ? HeadIndex(nd + ND_BLOCK_SIZE / NUMBER_TWO) - head : 0U;
    PrefetchV2Rows<cols>(nd, bsStart, headColumn, first);
    for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
        const auto slice = GetV2RowSlice<cols>(bsRows, paddedRows, chunk, pairGrad);
        const uint32_t slot = chunk % DOUBLE_BUFFER;
        if (slice.part == 0U) {
            CrossCoreWaitFlag<4, PIPE_MTE3>(slice.tile);
            CrossCoreWaitFlag<4, PIPE_V>(CROSS_CORE_WAIT_FLAG_C0);
        }
        auto& input = v2InputSlots_[slice.gradSlot];
        LocalTensor<T> x;
        LocalTensor<T> output;
        if (slice.validRows > 0U) {
            if (slice.gradOffset == 0U) {
                vecInQueue0_.DeQue<T>(input);
            }
            x = vecInQueue1_.DeQue<T>();
        }
        if (chunk + 1U < chunks) {
            const auto next = GetV2RowSlice<cols>(bsRows, paddedRows, chunk + 1U, pairGrad);
            PrefetchV2Rows<cols>(nd, bsStart, headColumn, next);
        }
        WaitV2C1CopySlot(slot);
        auto c1InputPacked = fp32TBuf_.GetWithOffset<P>((ROWS + 1U) * COLS, V2_NZ_OFFSET_BYTES + slot * C1_SLOT_BYTES);
        if (slice.copyRows > slice.validRows) {
            // C1 读取补齐行。只有后续 VF 会改写有效行时才需要 V 内屏障。
            Duplicate(c1InputPacked, static_cast<P>(0), (ROWS + 1U) * COLS);
            if (slice.validRows != 0U) {
                PipeBarrier<PIPE_V>();
            }
        }
        if (slice.validRows > 0U) {
            output = vecOutQueue1_.AllocTensor<T>();
            LocalTensor<P> c0(TPosition::VECIN,
                              C0UbSlotOffset(slice.tile % C0_UB_SLOT_COUNT) + slice.part * ROWS * COLS * sizeof(P),
                              ROWS * COLS);
            const uint32_t coefficientRow = partitionCoefficients ? chunk * ROWS : slice.row;
            auto hpre = hPreUb[coefficientRow * N_ + head];
            auto inv = invRmsCoeffUb[coefficientRow];
            __ubuf__ P* gamma = nullptr;
            __ubuf__ P* gammaSum = nullptr;
            if constexpr (hasGamma) {
                gamma = (__ubuf__ P*)gammaInput.GetPhyAddr();
            }
            if constexpr (hasGamma && !USE_HF32) {
                gammaSum = (__ubuf__ P*)sum.GetPhyAddr();
            }
            auto* grad = (__ubuf__ T*)input.GetPhyAddr();
            if (withGradXPost_) {
                VFDoV2CompactFused<true, COLS, hasGamma>(
                    (__ubuf__ T*)output.GetPhyAddr(), (__ubuf__ P*)c1InputPacked.GetPhyAddr(),
                    (__ubuf__ T*)x.GetPhyAddr(), grad, grad + V2_CHUNK_ELEMENTS, (__ubuf__ P*)c0.GetPhyAddr(),
                    (__ubuf__ P*)hpre.GetPhyAddr(), (__ubuf__ P*)inv.GetPhyAddr(), gamma, gammaSum, slice.validRows,
                    secondHeadOffset);
            } else {
                grad += slice.gradOffset;
                VFDoV2CompactFused<false, COLS, hasGamma>(
                    (__ubuf__ T*)output.GetPhyAddr(), (__ubuf__ P*)c1InputPacked.GetPhyAddr(),
                    (__ubuf__ T*)x.GetPhyAddr(), grad, grad, (__ubuf__ P*)c0.GetPhyAddr(),
                    (__ubuf__ P*)hpre.GetPhyAddr(), (__ubuf__ P*)inv.GetPhyAddr(), gamma, gammaSum, slice.validRows,
                    secondHeadOffset);
            }
            if (slice.releaseGrad) {
                vecInQueue0_.FreeTensor(input);
            }
            vecInQueue1_.FreeTensor(x);
        }
        if (slice.lastPart) {
            // 仅处理填充行的AIV仍参与两路事件协议。
            CrossCoreSetFlag<4, PIPE_V>(C0UbFreeFlag(slice.tile % C0_UB_SLOT_COUNT));
        }
        const event_t event = GetV2C1CopyEvent(slot);
        if (slice.validRows > 0U) {
            // 同一个 VF 写出 dx 和 NZ，复用输出队列的 V→MTE3 交接。
            vecOutQueue1_.EnQue(output);
            output = vecOutQueue1_.DeQue<T>();
        } else {
            SetFlag<HardEvent::V_MTE3>(event);
            WaitFlag<HardEvent::V_MTE3>(event);
        }
        constexpr uint32_t publishedRows = MATMUL_WRITE_OFFSET_M; // C1 按 128 行发布，可分两次 K64 读取。
        constexpr uint32_t NZ_BLOCK = 32U / sizeof(P);
        const uint32_t l1SpanElems = ((COLS / NZ_BLOCK - 1U) * publishedRows + slice.copyRows) * NZ_BLOCK;
        const uint32_t panelOffset = (slice.row / publishedRows) * publishedRows * ND_BLOCK_SIZE;
        const uint32_t rowOffset = (slice.row % publishedRows) * NZ_BLOCK;
        LocalTensor<P> dst(TPosition::A1, tiling_->l1UsedBytes + (panelOffset + rowOffset) * sizeof(P), l1SpanElems);
        DataCopyParams copy;
        copy.blockCount = COLS / NZ_BLOCK;
        copy.blockLen = slice.copyRows;
        copy.srcStride = ROWS + 1U - slice.copyRows;
        copy.dstStride = publishedRows - slice.copyRows;
        DataCopy(dst, c1InputPacked, copy);
        SetFlag<HardEvent::MTE3_V>(event);
        c1CopyPending_[slot] = true;
        if (slice.validRows > 0U) {
            DataCopyExtParams params;
            params.blockCount = slice.validRows;
            params.blockLen = COLS * sizeof(T);
            params.srcStride = 0;
            params.dstStride = (nD_ - COLS) * sizeof(T);
            DataCopyPad(xGradGm_[(bsStart + slice.row) * nD_ + nd], output, params);
            vecOutQueue1_.FreeTensor(output);
        }
        if (slice.lastPart) {
            CrossCoreSetFlag<2, PIPE_MTE3>(CROSS_CORE_WAIT_FLAG_C1);
        }
    }
    if constexpr (!USE_HF32) {
        DrainV2C1Copies();
    }
}

} // namespace MhcPreBackward

#include "mhc_pre_backward_schedule_fp32_wave.h"

#endif // __mhc_pre_backward_KERNEL_H_
