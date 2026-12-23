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
 * \file moe_v3_full_load_base.h
 * \brief
 */
#ifndef MOE_V3_FULL_LOAD_BASE_H
#define MOE_V3_FULL_LOAD_BASE_H

#include "moe_v3_common.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_warp_functions.h"

namespace MoeInitRoutingV3 {
using namespace AscendC;

__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM) inline void FullLoadComputeExpertFirstIndexSimt(
    int32_t elementNum, int32_t expertStart, int32_t expertEnd, __ubuf__ int32_t* sortedExpertIdLocalAddr,
    __ubuf__ int32_t* expertFirstIndexLocalAddr)
{
    for (auto i = static_cast<int32_t>(threadIdx.x); i < elementNum; i += static_cast<int32_t>(blockDim.x)) {
        auto currExpertId = sortedExpertIdLocalAddr[i];
        if (currExpertId < expertStart) {
            continue;
        }
        if (currExpertId >= expertEnd) {
            break;
        }
        auto prevExpertId = (i == 0 ? -1 : sortedExpertIdLocalAddr[i - 1]);
        if (currExpertId != prevExpertId) {
            expertFirstIndexLocalAddr[currExpertId - expertStart] = i;
        }
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM) inline void FullLoadComputeExpertCountOutSimt(
    int32_t elementNum, int32_t expertStart, int32_t expertEnd, __ubuf__ int32_t* sortedExpertIdLocalAddr,
    __ubuf__ int32_t* expertFirstIndexLocalAddr, __ubuf__ int32_t* expertCountOutLocalAddr)
{
    for (auto i = static_cast<int32_t>(threadIdx.x); i < elementNum; i += static_cast<int32_t>(blockDim.x)) {
        auto currExpertId = sortedExpertIdLocalAddr[i];
        if (currExpertId < expertStart) {
            continue;
        }
        if (currExpertId >= expertEnd) {
            break;
        }
        if (i == elementNum - 1 || currExpertId != sortedExpertIdLocalAddr[i + 1]) {
            expertCountOutLocalAddr[currExpertId - expertStart] =
                i + 1 - expertFirstIndexLocalAddr[currExpertId - expertStart];
        }
    }
}

// One SIMT warp; asc_shfl_up scans the 32 lanes without cross-warp synchronization.
constexpr int32_t FULLLOAD_EXPERT_SCAN_THREADS = 32;

// Computes the inclusive prefix sum of expert token counts into cumsumLocalAddr using one SIMT warp:
//   1. Split the experts into 32 contiguous chunks (ceil(expertCount / 32) experts per chunk).
//   2. Sum each lane's chunk, then run a Hillis-Steele inclusive scan over the 32 lane sums via asc_shfl_up.
//   3. Subtract the lane's own chunk sum to get the exclusive prefix for that chunk, then write the
//      per-expert cumsum values inside the chunk.
// Trailing lanes beyond expertCount own empty chunks and contribute 0, so the last lane's inclusive sum
// is the total token count for all experts.
//
// Example: expertCount = 32, chunk = 1, one expert per lane (counts alternate 1, 2):
//   lane           :   0   1   2   3   4   5   6   7 ...  30  31
//   localSum       :   1   2   1   2   1   2   1   2 ...   1   2
//   inclusiveSum   :   1   3   4   6   7   9  10  12 ...  46  48
//   prefix         :   0   1   3   4   6   7   9  10 ...  45  46
//   cumsum[l]      :   1   3   4   6   7   9  10  12 ...  46  48
// After delta = 1, 2, 4, 8, 16, lane l has accumulated chunks [max(0, l - 2*delta + 1) .. l];
// at delta = 16 every lane has accumulated up to 32 chunks, so lane 31 holds the total 48.
__simt_vf__ __aicore__ LAUNCH_BOUND(FULLLOAD_EXPERT_SCAN_THREADS) inline void FullLoadCumsumExpertCountSimt(
    int32_t expertCount, const __ubuf__ int32_t* expertCountLocalAddr, __ubuf__ int64_t* cumsumLocalAddr)
{
    int32_t lane = static_cast<int32_t>(threadIdx.x);
    // Split experts into 32 contiguous chunks; lanes past expertCount get an empty range [begin, end).
    int32_t chunk = (expertCount + FULLLOAD_EXPERT_SCAN_THREADS - 1) / FULLLOAD_EXPERT_SCAN_THREADS;
    int32_t begin = lane * chunk;
    int32_t end = begin + chunk < expertCount ? begin + chunk : expertCount;
    int64_t localSum = 0;
    // Step 1: sum the token counts in this lane's chunk.
    for (int32_t i = begin; i < end; i++) {
        localSum += static_cast<int64_t>(expertCountLocalAddr[i]);
    }
    // Step 2: Hillis-Steele inclusive scan across the 32 lanes; delta doubles each round (1, 2, 4, 8, 16).
    // asc_shfl_up reads the value from lane - delta within the warp; lanes with lane < delta have no source lane
    // and keep their current sum, so the update is guarded by lane >= delta.
    int64_t inclusiveSum = localSum;
    for (uint32_t delta = 1; delta < static_cast<uint32_t>(FULLLOAD_EXPERT_SCAN_THREADS); delta <<= 1) {
        int64_t previousSum = asc_shfl_up(inclusiveSum, delta, FULLLOAD_EXPERT_SCAN_THREADS);
        if (lane >= static_cast<int32_t>(delta)) {
            inclusiveSum += previousSum;
        }
    }
    // Step 3: subtract this lane's own sum to get the exclusive prefix before this chunk, then add the counts
    // back one by one so each expert position receives its cumulative total.
    int64_t prefix = inclusiveSum - localSum;
    for (int32_t i = begin; i < end; i++) {
        prefix += static_cast<int64_t>(expertCountLocalAddr[i]);
        cumsumLocalAddr[i] = prefix;
    }
}

// Builds the compact KEY_VALUE expert-token pairs with one SIMT warp. Each output element is an int64 pair
// [expertId, tokenCount] (KEY_VALUE_MODE == 2); only experts with non-zero counts are written, in order.
// The caller zeroes the whole GM output region before copying, so the tail (including the (0, 0) sentinel)
// stays zero without being written here.
//   1. Split the experts into 32 contiguous chunks and let each lane sum its counts and non-zero experts.
//   2. Run a Hillis-Steele inclusive scan over both lane totals via asc_shfl_up.
//   3. pairIdx = inclusiveNonZero - localNonZero is the first output pair index owned by this lane.
//   4. Write [expertStart + expertIndex, count] for each non-zero expert in this lane's chunk.
//   5. The last lane writes summary {totalTokens, nonZeroExperts}.
//
// Example: expertCount = 32, chunk = 1, counts = [2, 0, 2, 0, ..., 2, 0] (16 non-zero experts), expertStart = 0:
//   lane              :   0   1   2   3   4   5 ...  30  31
//   count             :   2   0   2   0   2   0 ...   2   0
//   localNonZeroNum   :   1   0   1   0   1   0 ...   1   0
//   inclusiveNonZero  :   1   1   2   2   3   3 ...  16  16
//   pairIdx           :   0   1   1   2   2   3 ...  15  16
//   write pair index  :   0   -   1   -   2   - ...  15   -     -> [(0,2), (2,2), (4,2), ..., (30,2)]
//   last lane         : summary = {32, 16}
__simt_vf__ __aicore__ LAUNCH_BOUND(FULLLOAD_EXPERT_SCAN_THREADS) inline void FullLoadBuildExpertKeyValueSimt(
    int32_t expertCount, int32_t expertStart, const __ubuf__ int32_t* expertCountLocalAddr,
    __ubuf__ int64_t* keyValuePairLocalAddr, __ubuf__ int64_t* summaryLocalAddr)
{
    int32_t lane = static_cast<int32_t>(threadIdx.x);
    // Split experts into 32 contiguous chunks; lanes past expertCount get an empty range [begin, end).
    int32_t chunk = (expertCount + FULLLOAD_EXPERT_SCAN_THREADS - 1) / FULLLOAD_EXPERT_SCAN_THREADS;
    int32_t begin = lane * chunk;
    int32_t end = begin + chunk < expertCount ? begin + chunk : expertCount;
    int64_t localSum = 0;
    int32_t localNonZeroNum = 0;
    // Step 1: count both the total tokens and the non-zero experts in this lane's chunk.
    for (int32_t i = begin; i < end; i++) {
        int32_t expertCountValue = expertCountLocalAddr[i];
        localSum += static_cast<int64_t>(expertCountValue);
        localNonZeroNum += expertCountValue != 0 ? 1 : 0;
    }
    // Step 2: Hillis-Steele inclusive scan of the two per-lane totals across the 32 lanes.
    // asc_shfl_up reads lane - delta; lanes with lane < delta have no source lane and are guarded.
    int64_t inclusiveSum = localSum;
    int32_t inclusiveNonZeroNum = localNonZeroNum;
    for (uint32_t delta = 1; delta < static_cast<uint32_t>(FULLLOAD_EXPERT_SCAN_THREADS); delta <<= 1) {
        int64_t previousSum = asc_shfl_up(inclusiveSum, delta, FULLLOAD_EXPERT_SCAN_THREADS);
        int32_t previousNonZeroNum = asc_shfl_up(inclusiveNonZeroNum, delta, FULLLOAD_EXPERT_SCAN_THREADS);
        if (lane >= static_cast<int32_t>(delta)) {
            inclusiveSum += previousSum;
            inclusiveNonZeroNum += previousNonZeroNum;
        }
    }
    // Step 3: exclusive prefix of the non-zero expert count gives this lane's first output pair index.
    int32_t pairIdx = inclusiveNonZeroNum - localNonZeroNum;
    // Step 4: emit [expertId, count] pairs in expert order, skipping zero-count experts.
    for (int32_t i = begin; i < end; i++) {
        int32_t expertCountValue = expertCountLocalAddr[i];
        if (expertCountValue != 0) {
            keyValuePairLocalAddr[pairIdx * KEY_VALUE_MODE] = static_cast<int64_t>(expertStart + i);
            keyValuePairLocalAddr[pairIdx * KEY_VALUE_MODE + 1] = static_cast<int64_t>(expertCountValue);
            pairIdx++;
        }
    }
    // Step 5: the last lane owns the full totals and writes the summary.
    if (lane == FULLLOAD_EXPERT_SCAN_THREADS - 1) {
        summaryLocalAddr[0] = inclusiveSum;
        summaryLocalAddr[1] = static_cast<int64_t>(inclusiveNonZeroNum);
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM) inline void FullLoadComputeActualIdxNumSimt(
    int32_t elementNum, int32_t expertStart, int32_t expertEnd, __ubuf__ int32_t* sortedExpertIdLocalAddr,
    __ubuf__ int32_t* actualIdxNumAddr)
{
    int32_t localCount = 0;
    for (auto i = static_cast<int32_t>(threadIdx.x); i < elementNum; i += static_cast<int32_t>(blockDim.x)) {
        auto currExpertId = sortedExpertIdLocalAddr[i];
        if (currExpertId >= expertStart && currExpertId < expertEnd) {
            localCount++;
        }
    }
    asc_atomic_add(actualIdxNumAddr, localCount);
}

__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM) inline void FullLoadBuildGatherRowIdxSimt(
    int32_t validNum, const __ubuf__ int32_t* sortedRowIdx, __ubuf__ int32_t* expandedRowIdx)
{
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < validNum; i += static_cast<int32_t>(blockDim.x)) {
        expandedRowIdx[sortedRowIdx[i]] = i;
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM) inline void FullLoadBuildDropPadRowIdxSimt(
    int32_t validNum, int32_t expertStart, int32_t expertEnd, int64_t expertCapacity,
    const __ubuf__ int32_t* sortedExpertIdx, const __ubuf__ int32_t* sortedRowIdx,
    const __ubuf__ int32_t* expertFirstIdx, __ubuf__ int32_t* expandedRowIdx)
{
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < validNum; i += static_cast<int32_t>(blockDim.x)) {
        int32_t expertId = sortedExpertIdx[i];
        if (expertId < expertStart || expertId >= expertEnd) {
            continue;
        }
        int32_t rank = i - expertFirstIdx[expertId - expertStart];
        if (rank < expertCapacity) {
            expandedRowIdx[sortedRowIdx[i]] = static_cast<int32_t>(expertId * expertCapacity + rank);
        }
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM) inline void FullLoadTopkWeightGatherSimt(
    int64_t elements, int64_t indexBase, int64_t totalLength, int64_t expertStart, int64_t expertEnd,
    __ubuf__ int32_t* sortedRowIdx, __ubuf__ int32_t* sortedExpertIdx, __gm__ float* topkWeight,
    __gm__ volatile float* expandedTopkWeight)
{
    for (int64_t index = static_cast<int64_t>(threadIdx.x); index < elements;
         index += static_cast<int64_t>(blockDim.x)) {
        int64_t dstIndex = indexBase + index;
        int32_t expertId = sortedExpertIdx[dstIndex];
        int32_t srcIndex = sortedRowIdx[dstIndex];
        if (expertId >= expertStart && expertId < expertEnd && srcIndex >= 0 && srcIndex < totalLength) {
            expandedTopkWeight[dstIndex] = topkWeight[srcIndex];
        }
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM) inline void FullLoadTopkWeightScatterSimt(
    int64_t elements, int64_t indexBase, int64_t outputRows, __ubuf__ int32_t* srcToDstRow, __gm__ float* topkWeight,
    __gm__ volatile float* expandedTopkWeight)
{
    for (int64_t index = static_cast<int64_t>(threadIdx.x); index < elements;
         index += static_cast<int64_t>(blockDim.x)) {
        int64_t srcIndex = indexBase + index;
        int32_t dstIndex = srcToDstRow[srcIndex];
        if (dstIndex >= 0 && dstIndex < outputRows) {
            expandedTopkWeight[dstIndex] = topkWeight[srcIndex];
        }
    }
}

template <typename T>
class MoeV3FullLoadBase {
public:
    __aicore__ inline MoeV3FullLoadBase(){};
    __aicore__ inline void Init(GM_ADDR expertIdx, GM_ADDR expandedRowIdx, GM_ADDR expertTokensCountOrCumsum,
                                GM_ADDR topkWeight, GM_ADDR expandedTopkWeight, GM_ADDR workspace,
                                const MoeInitRoutingV3Arch35TilingData* tilingData, TPipe* tPipe);

protected:
    __aicore__ inline void CopyIn();
    __aicore__ inline void InitGlobalBuffers(GM_ADDR expertIdx, GM_ADDR expandedRowIdx,
                                             GM_ADDR expertTokensCountOrCumsum, GM_ADDR topkWeight,
                                             GM_ADDR expandedTopkWeight, GM_ADDR workspace);
    __aicore__ inline void InitQueBuffers();
    __aicore__ inline void SortCompute();
    __aicore__ inline void FilterExpertIdx(LocalTensor<int32_t>& expertIdxLocal,
                                           LocalTensor<float>& expertIdxLocalFp32);
    __aicore__ inline void ComputeGatherIdx();
    __aicore__ inline void ComputeGatherIdxWithCapacity();
    __aicore__ inline void CopyOutRowIdx();
    __aicore__ inline void ComputeExpertTokenCount();
    __aicore__ inline void CopyExpertCountToOutput();
    __aicore__ inline bool GetScatterOutXRowRange(int64_t& startRow, int64_t& endRow) const;
    __aicore__ inline void FreeLocalTensor();
    __aicore__ inline void TopkWeightScatterOut();
    __aicore__ inline void TopkWeightGatherOut();
    __aicore__ inline void TopkWeightZeroOut();

protected:
    int64_t sortNum_;
    const MoeV3Arch35GatherOutComputeTilingData* gatherOutTilingData_;
    int64_t blockIdx_;
    int64_t needCoreNum_;
    int64_t coreIndicesElements_;
    int64_t perCoreIndicesElements_;
    int64_t k_;
    int64_t n_;
    int64_t cols_;
    int64_t activeNum_;
    int64_t dropPadMode_ = 0;
    int64_t expertCapacity_ = 0;
    int64_t outputRows_ = 0;
    int64_t expertNum_;
    int64_t expertStart_ = 0;
    int64_t expertEnd_ = 0;
    int64_t bufferNum_ = 1;
    int64_t kvFactor_ = 2;
    int64_t totalLength_;
    int64_t tileLength_;
    int64_t expertTokensNumType_ = 0;
    int64_t expertTokensNumFlag_ = 0;
    int64_t rowIdxType_ = 0;
    int64_t actualExpertNum_ = 0;
    int64_t actualExpertIdxNum_ = 0;
    int64_t expertCountElements_ = 0;
    int64_t expertTokensGmElements_ = 0;
    int64_t actualExpertTotalNum_ = 0;
    int64_t curIndexStart_;
    int64_t startXRow_;
    int64_t endXRow_;
    int64_t isInputScale_ = 0;
    int64_t epFullload_ = 0;
    int64_t isInputTopkWeight_ = 0;

    static constexpr int64_t DST_BLK_STRIDE = 1;
    static constexpr int64_t DST_REP_STRIDE = 8;
    static constexpr int64_t MASK_STRIDE = 64;

    TQue<QuePosition::VECOUT, 1> sortDataCopyInQueue_;
    TQue<QuePosition::VECOUT, 1> sortedExpertIdxQueue_;
    TQue<QuePosition::VECOUT, 1> sortedRowIdxQueue_;
    TQue<QuePosition::VECOUT, 1> expandedRowIdxQueue_;
    TQue<QuePosition::VECOUT, 1> expertTokensCopyOutQueue_;

    TBuf<TPosition::VECCALC> tempBuffer_;
    TBuf<TPosition::VECCALC> sortedBuffer_;
    TBuf<TPosition::VECCALC> expertCountBuf_;

    GlobalTensor<int32_t> expertIdxGm_;
    GlobalTensor<int32_t> expandedRowIdxGm_;
    GlobalTensor<int64_t> expertTokensCountOrCumsumGm_;
    GlobalTensor<int32_t> expertTotalCountGm_;

    GlobalTensor<float> topkWeightGm_;
    GlobalTensor<float> expandedTopkWeightGm_;

    TPipe* pipe_;
};

template <typename T>
__aicore__ inline void MoeV3FullLoadBase<T>::Init(GM_ADDR expertIdx, GM_ADDR expandedRowIdx,
                                                  GM_ADDR expertTokensCountOrCumsum, GM_ADDR topkWeight,
                                                  GM_ADDR expandedTopkWeight, GM_ADDR workspace,
                                                  const MoeInitRoutingV3Arch35TilingData* tilingData, TPipe* tPipe)
{
    this->gatherOutTilingData_ = &(tilingData->gatherOutComputeParamsOp);
    this->blockIdx_ = GetBlockIdx();
    this->n_ = tilingData->n;
    this->k_ = tilingData->k;
    this->cols_ = tilingData->cols;
    this->expertStart_ = tilingData->expertStart;
    this->expertEnd_ = tilingData->expertEnd;
    this->needCoreNum_ = this->gatherOutTilingData_->needCoreNum;

    this->perCoreIndicesElements_ = this->gatherOutTilingData_->perCoreIndicesElements;
    this->activeNum_ = tilingData->activeNum;
    this->dropPadMode_ = tilingData->dropPadMode;
    this->expertCapacity_ = tilingData->expertCapacity;
    this->outputRows_ =
        this->dropPadMode_ == DROP_PAD_MODE ? tilingData->expertNum * tilingData->expertCapacity : this->activeNum_;
    if (this->blockIdx_ == this->gatherOutTilingData_->needCoreNum - 1) {
        this->coreIndicesElements_ = this->gatherOutTilingData_->lastCoreIndicesElements;
    } else {
        this->coreIndicesElements_ = this->gatherOutTilingData_->perCoreIndicesElements;
    }
    this->expertTokensNumType_ = tilingData->expertTokensNumType;
    this->expertTokensNumFlag_ = tilingData->expertTokensNumFlag;
    this->expertNum_ = tilingData->expertNum;
    this->totalLength_ = tilingData->n * tilingData->k;
    this->isInputScale_ = tilingData->isInputScale;
    this->tileLength_ = Align(tilingData->vbsComputeParamsOp.lastCorePerLoopElements, sizeof(int32_t));
    this->sortNum_ = Ceil(this->tileLength_, ONE_REPEAT_SORT_NUM) * ONE_REPEAT_SORT_NUM;
    this->rowIdxType_ = tilingData->rowIdxType;
    this->actualExpertNum_ = tilingData->actualExpertNum;
    this->epFullload_ = tilingData->epFullload;
    this->pipe_ = tPipe;
    isInputTopkWeight_ = tilingData->isInputTopkWeight;

    if (expertTokensNumType_ == EXPERT_TOKENS_KEY_VALUE) {
        expertCountElements_ = actualExpertNum_ * EXPERT_TOKENS_KEY_VALUE;
        expertTokensGmElements_ = expertNum_ * EXPERT_TOKENS_KEY_VALUE;
    } else {
        expertCountElements_ = actualExpertNum_;
        expertTokensGmElements_ = actualExpertNum_;
    }

    curIndexStart_ = this->blockIdx_ * this->perCoreIndicesElements_;
    startXRow_ = curIndexStart_ / this->k_;
    endXRow_ = (curIndexStart_ + this->coreIndicesElements_ - 1) / this->k_;

    InitGlobalBuffers(expertIdx, expandedRowIdx, expertTokensCountOrCumsum, topkWeight, expandedTopkWeight, workspace);
}

template <typename T>
__aicore__ inline void MoeV3FullLoadBase<T>::InitGlobalBuffers(GM_ADDR expertIdx, GM_ADDR expandedRowIdx,
                                                               GM_ADDR expertTokensCountOrCumsum, GM_ADDR topkWeight,
                                                               GM_ADDR expandedTopkWeight, GM_ADDR workspace)
{
    expertIdxGm_.SetGlobalBuffer((__gm__ int32_t*)expertIdx, this->tileLength_);
    expandedRowIdxGm_.SetGlobalBuffer((__gm__ int32_t*)expandedRowIdx, this->tileLength_);

    if (this->expertTokensNumFlag_ > 0) {
        expertTokensCountOrCumsumGm_.SetGlobalBuffer((__gm__ int64_t*)expertTokensCountOrCumsum);
    }

    expertTotalCountGm_.SetGlobalBuffer((__gm__ int32_t*)workspace + Align(this->totalLength_, sizeof(int32_t)) * 2 +
                                            Align(this->actualExpertNum_, sizeof(int32_t)),
                                        1);

    if (isInputTopkWeight_ == 1) {
        topkWeightGm_.SetGlobalBuffer((__gm__ float*)topkWeight, totalLength_);
        expandedTopkWeightGm_.SetGlobalBuffer((__gm__ float*)expandedTopkWeight,
                                              (dropPadMode_ == DROP_PAD_MODE) ? outputRows_ : totalLength_);
    }
}

template <typename T>
__aicore__ inline void MoeV3FullLoadBase<T>::InitQueBuffers()
{
    int64_t buffSize = this->sortNum_ * sizeof(int32_t);
    pipe_->InitBuffer(sortDataCopyInQueue_, bufferNum_, buffSize * kvFactor_);
    pipe_->InitBuffer(sortedExpertIdxQueue_, bufferNum_, buffSize);
    pipe_->InitBuffer(sortedRowIdxQueue_, bufferNum_, buffSize);
    pipe_->InitBuffer(expandedRowIdxQueue_, bufferNum_, buffSize);
    pipe_->InitBuffer(expertTokensCopyOutQueue_, bufferNum_, AlignBytes(expertCountElements_, sizeof(int64_t)));
    pipe_->InitBuffer(tempBuffer_, buffSize * kvFactor_);
    pipe_->InitBuffer(sortedBuffer_, buffSize * kvFactor_);
    pipe_->InitBuffer(expertCountBuf_, AlignBytes(actualExpertNum_, sizeof(int32_t)));
}

template <typename T>
__aicore__ inline void MoeV3FullLoadBase<T>::CopyIn()
{
    LocalTensor<int32_t> inLocal = sortDataCopyInQueue_.AllocTensor<int32_t>();
    DataCopyExtParams dataCopyParams{static_cast<uint16_t>(1), static_cast<uint32_t>(totalLength_ * sizeof(int32_t)), 0,
                                     0, 0};
    DataCopyPadExtParams<int32_t> dataCopyPadParams{false, 0, 0, 0};
    DataCopyPad(inLocal[0], expertIdxGm_, dataCopyParams, dataCopyPadParams);
    ArithProgression<int32_t>(inLocal[this->sortNum_], 0, 1, this->sortNum_);
    sortDataCopyInQueue_.EnQue(inLocal);
}

template <typename T>
__aicore__ inline void MoeV3FullLoadBase<T>::SortCompute()
{
    LocalTensor<int32_t> inLocal = sortDataCopyInQueue_.DeQue<int32_t>();
    LocalTensor<int32_t> expertIdxLocal = inLocal[0];
    LocalTensor<float> expertIdxLocalFp32 = expertIdxLocal.ReinterpretCast<float>();
    FilterExpertIdx(expertIdxLocal, expertIdxLocalFp32);

    int64_t duplicateNum = totalLength_ % ONE_REPEAT_SORT_NUM;
    if (duplicateNum > 0) {
        int duplicateIndex = totalLength_ - duplicateNum;
        uint64_t mask0 = (UINT64_MAX << duplicateNum) & (UINT64_MAX >> ONE_REPEAT_SORT_NUM);
        uint64_t mask[2] = {mask0, 0};
        Duplicate(expertIdxLocalFp32[duplicateIndex], MIN_FP32, mask, 1, DST_BLK_STRIDE, DST_REP_STRIDE);
    }

    LocalTensor<float> concatLocal;
    LocalTensor<float> tempTensor = tempBuffer_.Get<float>(GetSortLen<float>(this->sortNum_));
    Concat(concatLocal, expertIdxLocalFp32, tempTensor, this->sortNum_ / ONE_REPEAT_SORT_NUM);

    LocalTensor<uint32_t> rowIdxLocal = inLocal[this->sortNum_].template ReinterpretCast<uint32_t>();
    LocalTensor<float> sortedLocal = sortedBuffer_.Get<float>(GetSortLen<float>(this->sortNum_));
    Sort<float, true>(sortedLocal, concatLocal, rowIdxLocal, tempTensor, this->sortNum_ / ONE_REPEAT_SORT_NUM);

    LocalTensor<float> sortedExpertForSourceRowLocal = sortedExpertIdxQueue_.AllocTensor<float>();
    LocalTensor<uint32_t> expandDstToSrcRowLocal = sortedRowIdxQueue_.AllocTensor<uint32_t>();
    Extract(sortedExpertForSourceRowLocal, expandDstToSrcRowLocal, sortedLocal, this->sortNum_ / ONE_REPEAT_SORT_NUM);
    Muls(sortedExpertForSourceRowLocal, sortedExpertForSourceRowLocal, static_cast<float>(-1), this->tileLength_);

    LocalTensor<int32_t> sortedExpertIdxLocal = sortedExpertForSourceRowLocal.ReinterpretCast<int32_t>();
    Cast(sortedExpertIdxLocal, sortedExpertForSourceRowLocal, RoundMode::CAST_ROUND, this->tileLength_);
    PipeBarrier<PIPE_V>();

    LocalTensor<int32_t> expertCountLocal = expertCountBuf_.Get<int32_t>(actualExpertNum_);
    Duplicate(expertCountLocal, static_cast<int32_t>(0), static_cast<int32_t>(1));
    __ubuf__ int32_t* sortedExpertIdxLocalAddr = (__ubuf__ int32_t*)sortedExpertIdxLocal.GetPhyAddr();
    __ubuf__ int32_t* actualIdxNumAddr = (__ubuf__ int32_t*)expertCountLocal.GetPhyAddr();
    asc_vf_call<FullLoadComputeActualIdxNumSimt>(dim3{SIMT_THREAD_NUM, 1, 1}, static_cast<int32_t>(totalLength_),
                                                 static_cast<int32_t>(expertStart_), static_cast<int32_t>(expertEnd_),
                                                 sortedExpertIdxLocalAddr, actualIdxNumAddr);
    actualExpertIdxNum_ = static_cast<int64_t>(expertCountLocal.GetValue(0));

    sortedExpertIdxQueue_.EnQue<int32_t>(sortedExpertIdxLocal);
    sortedRowIdxQueue_.EnQue<uint32_t>(expandDstToSrcRowLocal);

    if (this->dropPadMode_ == DROP_PAD_MODE) {
        ComputeGatherIdxWithCapacity();
        sortDataCopyInQueue_.FreeTensor(inLocal);
        return;
    }

    // EP dropless uses the first sort for scatter and builds the inverse map in CopyOutRowIdx.
    if (epFullload_) {
        sortDataCopyInQueue_.FreeTensor(inLocal);
        return;
    }

    ComputeGatherIdx();
    sortDataCopyInQueue_.FreeTensor(inLocal);
}

template <typename T>
__aicore__ inline void MoeV3FullLoadBase<T>::FilterExpertIdx(LocalTensor<int32_t>& expertIdxLocal,
                                                             LocalTensor<float>& expertIdxLocalFp32)
{
    Cast(expertIdxLocalFp32, expertIdxLocal, RoundMode::CAST_ROUND, this->tileLength_);

    uint16_t repeatTimes = Ceil(this->tileLength_, FLOAT_REG_TENSOR_LENGTH);
    uint32_t sreg = static_cast<uint32_t>(this->tileLength_);
    __ubuf__ float* inUbAddr = (__ubuf__ float*)expertIdxLocalFp32.GetPhyAddr();
    float cmpScalar = static_cast<float>(expertStart_);
    float negOne = static_cast<float>(-1);

    __VEC_SCOPE__
    {
        Reg::MaskReg maskRegLoop, cmpMaskReg;
        Reg::MaskReg pregMain = Reg::CreateMask<float, Reg::MaskPattern::ALL>();

        Reg::RegTensor<float> inRegToFloat, infFloat, vDstReg0;
        Duplicate(infFloat, static_cast<float>(MIN_FP32), pregMain);

        for (uint16_t i = 0; i < repeatTimes; i++) {
            maskRegLoop = Reg::UpdateMask<float>(sreg);
            Reg::LoadAlign(inRegToFloat, inUbAddr + i * FLOAT_REG_TENSOR_LENGTH);
            Reg::Compares<float, CMPMODE::LT>(cmpMaskReg, inRegToFloat, cmpScalar, maskRegLoop);
            Reg::Muls(inRegToFloat, inRegToFloat, negOne, maskRegLoop);
            Reg::Select(vDstReg0, infFloat, inRegToFloat, cmpMaskReg);
            Reg::StoreAlign(inUbAddr + i * FLOAT_REG_TENSOR_LENGTH, vDstReg0, maskRegLoop);
        }
    }
}

template <typename T>
__aicore__ inline void MoeV3FullLoadBase<T>::ComputeGatherIdx()
{
    LocalTensor<int32_t> expandedRowIdx = expandedRowIdxQueue_.AllocTensor<int32_t>();
    if (actualExpertIdxNum_ < totalLength_) {
        Duplicate(expandedRowIdx, static_cast<int32_t>(-1), static_cast<int32_t>(totalLength_));
    }
    if (actualExpertIdxNum_ > 0) {
        // Reuse the valid sorted prefix to build the inverse map for the EP=0 copy path.
        LocalTensor<int32_t> sortedRowIdx = sortedRowIdxQueue_.DeQue<int32_t>();
        PipeBarrier<PIPE_V>();
        const uint32_t threadNum = static_cast<uint32_t>(Min(actualExpertIdxNum_, SIMT_THREAD_NUM));
        asc_vf_call<FullLoadBuildGatherRowIdxSimt>(dim3{threadNum, 1, 1}, static_cast<int32_t>(actualExpertIdxNum_),
                                                   (__ubuf__ int32_t*)sortedRowIdx.GetPhyAddr(),
                                                   (__ubuf__ int32_t*)expandedRowIdx.GetPhyAddr());
        sortedRowIdxQueue_.EnQue<int32_t>(sortedRowIdx);
    }
    SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
    expandedRowIdxQueue_.EnQue<int32_t>(expandedRowIdx);
}

template <typename T>
__aicore__ inline void MoeV3FullLoadBase<T>::ComputeGatherIdxWithCapacity()
{
    LocalTensor<int32_t> sortedRowIdx = sortedRowIdxQueue_.DeQue<int32_t>();
    LocalTensor<int32_t> sortedExpertIdx = sortedExpertIdxQueue_.DeQue<int32_t>();
    LocalTensor<int32_t> expandedRowIdx = expandedRowIdxQueue_.AllocTensor<int32_t>();
    Duplicate(expandedRowIdx, static_cast<int32_t>(-1), static_cast<int32_t>(this->totalLength_));
    if (actualExpertIdxNum_ > 0) {
        // The valid route total is already saved. Reuse its UB for the first position of each expert.
        LocalTensor<int32_t> expertFirstIdx = expertCountBuf_.Get<int32_t>(actualExpertNum_);
        __ubuf__ int32_t* expertFirstIdxAddr = (__ubuf__ int32_t*)expertFirstIdx.GetPhyAddr();
        __ubuf__ int32_t* sortedExpertIdxAddr = (__ubuf__ int32_t*)sortedExpertIdx.GetPhyAddr();
        const int32_t validNum = static_cast<int32_t>(actualExpertIdxNum_);
        const int32_t expertStart = static_cast<int32_t>(expertStart_);
        const int32_t expertEnd = static_cast<int32_t>(expertEnd_);
        const uint32_t threadNum = static_cast<uint32_t>(Min(actualExpertIdxNum_, SIMT_THREAD_NUM));

        asc_vf_call<FullLoadComputeExpertFirstIndexSimt>(dim3{threadNum, 1, 1}, validNum, expertStart, expertEnd,
                                                         sortedExpertIdxAddr, expertFirstIdxAddr);
        PipeBarrier<PIPE_V>();
        asc_vf_call<FullLoadBuildDropPadRowIdxSimt>(dim3{threadNum, 1, 1}, validNum, expertStart, expertEnd,
                                                    expertCapacity_, sortedExpertIdxAddr,
                                                    (__ubuf__ int32_t*)sortedRowIdx.GetPhyAddr(), expertFirstIdxAddr,
                                                    (__ubuf__ int32_t*)expandedRowIdx.GetPhyAddr());
    }
    SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);

    expandedRowIdxQueue_.EnQue<int32_t>(expandedRowIdx);
    sortedRowIdxQueue_.EnQue<int32_t>(sortedRowIdx);
    sortedExpertIdxQueue_.EnQue<int32_t>(sortedExpertIdx);
}

template <typename T>
__aicore__ inline void MoeV3FullLoadBase<T>::CopyOutRowIdx()
{
    LocalTensor<int32_t> sortedRowIdx = sortedRowIdxQueue_.DeQue<int32_t>();
    if (this->rowIdxType_ == SCATTER) {
        DataCopyExtParams copyParams{static_cast<uint16_t>(1), static_cast<uint32_t>(totalLength_ * sizeof(int32_t)), 0,
                                     0, 0};
        DataCopyPad(expandedRowIdxGm_, sortedRowIdx, copyParams);
    } else {
        if (this->epFullload_) {
            LocalTensor<int32_t> expandedRowIdx = expandedRowIdxQueue_.AllocTensor<int32_t>();
            Duplicate(expandedRowIdx, static_cast<int32_t>(-1), static_cast<int32_t>(totalLength_));
            if (actualExpertIdxNum_ > 0) {
                // Valid routes occupy the sorted prefix and have unique original route indices.
                PipeBarrier<PIPE_V>();
                uint32_t threadNum = static_cast<uint32_t>(Min(actualExpertIdxNum_, SIMT_THREAD_NUM));
                asc_vf_call<FullLoadBuildGatherRowIdxSimt>(
                    dim3{threadNum, 1, 1}, static_cast<int32_t>(actualExpertIdxNum_),
                    (__ubuf__ int32_t*)sortedRowIdx.GetPhyAddr(), (__ubuf__ int32_t*)expandedRowIdx.GetPhyAddr());
            }
            SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
            DataCopyExtParams copyParams{static_cast<uint16_t>(1),
                                         static_cast<uint32_t>(totalLength_ * sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(expandedRowIdxGm_, expandedRowIdx, copyParams);
            expandedRowIdxQueue_.FreeTensor(expandedRowIdx);
        } else {
            LocalTensor<int32_t> expandedRowIdx = expandedRowIdxQueue_.DeQue<int32_t>();
            SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
            DataCopyExtParams copyParams{static_cast<uint16_t>(1),
                                         static_cast<uint32_t>(totalLength_ * sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(expandedRowIdxGm_, expandedRowIdx, copyParams);
            expandedRowIdxQueue_.EnQue<int32_t>(expandedRowIdx);
        }
    }
    sortedRowIdxQueue_.EnQue<int32_t>(sortedRowIdx);
}

template <typename T>
__aicore__ inline void MoeV3FullLoadBase<T>::ComputeExpertTokenCount()
{
    LocalTensor<int32_t> sortedExpertIdx = sortedExpertIdxQueue_.DeQue<int32_t>();
    LocalTensor<int32_t> expertCountLocal = expertCountBuf_.Get<int32_t>(actualExpertNum_);
    Duplicate(expertCountLocal, static_cast<int32_t>(0), actualExpertNum_);

    __ubuf__ int32_t* sortedExpertIdxLocalAddr = (__ubuf__ int32_t*)sortedExpertIdx.GetPhyAddr();
    __ubuf__ int32_t* expertCountOutLocalAddr = (__ubuf__ int32_t*)expertCountLocal.GetPhyAddr();

    asc_vf_call<FullLoadComputeExpertFirstIndexSimt>(
        dim3{SIMT_THREAD_NUM, 1, 1}, static_cast<int32_t>(totalLength_), static_cast<int32_t>(expertStart_),
        static_cast<int32_t>(expertEnd_), sortedExpertIdxLocalAddr, expertCountOutLocalAddr);
    asc_vf_call<FullLoadComputeExpertCountOutSimt>(
        dim3{SIMT_THREAD_NUM, 1, 1}, static_cast<int32_t>(totalLength_), static_cast<int32_t>(expertStart_),
        static_cast<int32_t>(expertEnd_), sortedExpertIdxLocalAddr, expertCountOutLocalAddr, expertCountOutLocalAddr);

    sortedExpertIdxQueue_.EnQue<int32_t>(sortedExpertIdx);
}

template <typename T>
__aicore__ inline void MoeV3FullLoadBase<T>::CopyExpertCountToOutput()
{
    PipeBarrier<PIPE_ALL>();
    LocalTensor<int32_t> expertCountLocal = expertCountBuf_.Get<int32_t>(actualExpertNum_);
    LocalTensor<int64_t> expertTokensOutLocal = expertTokensCopyOutQueue_.AllocTensor<int64_t>();

    if (expertTokensNumType_ == EXPERT_TOKENS_KEY_VALUE) {
        // UB 里只写紧凑键值对，不写结束标记：GM 输出区在拷贝之前整体清零，
        // 紧凑键值对之后的位置（包括结束标记 [0, 0]）都保持为 0
        LocalTensor<int64_t> summaryLocal = tempBuffer_.Get<int64_t>();
        asc_vf_call<FullLoadBuildExpertKeyValueSimt>(
            dim3{FULLLOAD_EXPERT_SCAN_THREADS, 1, 1}, static_cast<int32_t>(actualExpertNum_),
            static_cast<int32_t>(expertStart_), (__ubuf__ int32_t*)expertCountLocal.GetPhyAddr(),
            (__ubuf__ int64_t*)expertTokensOutLocal.GetPhyAddr(), (__ubuf__ int64_t*)summaryLocal.GetPhyAddr());
        SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
        actualExpertTotalNum_ = summaryLocal.GetValue(0);
        const int64_t nonZeroExpertNum = summaryLocal.GetValue(1);
        expertCountElements_ = Min(expertCountElements_, nonZeroExpertNum * KEY_VALUE_MODE);
    } else if (expertTokensNumType_ == EXPERT_TOKENS_COUNT) {
        Cast(expertTokensOutLocal, expertCountLocal, RoundMode::CAST_NONE, actualExpertNum_);
        // SortCompute already counted all routes in the active expert range.
        actualExpertTotalNum_ = actualExpertIdxNum_;
    } else {
        asc_vf_call<FullLoadCumsumExpertCountSimt>(
            dim3{FULLLOAD_EXPERT_SCAN_THREADS, 1, 1}, static_cast<int32_t>(actualExpertNum_),
            (__ubuf__ int32_t*)expertCountLocal.GetPhyAddr(), (__ubuf__ int64_t*)expertTokensOutLocal.GetPhyAddr());
        SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
        if (actualExpertNum_ > 0) {
            actualExpertTotalNum_ = expertTokensOutLocal.GetValue(actualExpertNum_ - 1);
        }
    }
    if (expertTokensNumType_ == EXPERT_TOKENS_KEY_VALUE) {
        InitGlobalMemory(expertTokensCountOrCumsumGm_, expertTokensGmElements_, static_cast<int64_t>(0));
    }
    SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
    event_t eventIDSToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
    SetFlag<HardEvent::S_MTE3>(eventIDSToMte3);
    WaitFlag<HardEvent::S_MTE3>(eventIDSToMte3);
    // KEY_VALUE 模式下所有专家都没有 token 时拷贝长度为 0，此时 GM 输出区已由上面的清零置为全 0，
    // 不需要再搬运
    if (expertCountElements_ > 0) {
        DataCopyExtParams copyParams{static_cast<uint16_t>(1),
                                     static_cast<uint32_t>(expertCountElements_ * sizeof(int64_t)), 0, 0, 0};
        DataCopyPad(expertTokensCountOrCumsumGm_, expertTokensOutLocal, copyParams);
    }
    expertTokensCopyOutQueue_.FreeTensor(expertTokensOutLocal);

    expertTotalCountGm_.SetValue(0, static_cast<int32_t>(actualExpertTotalNum_));
    AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(
        expertTotalCountGm_);
}

template <typename T>
__aicore__ inline bool MoeV3FullLoadBase<T>::GetScatterOutXRowRange(int64_t& startRow, int64_t& endRow) const
{
    const int64_t outputRows = Min(actualExpertIdxNum_, activeNum_);
    if (outputRows == 0) {
        return false;
    }
    if (epFullload_) {
        const int64_t rowsPerCore = Ceil(outputRows, needCoreNum_);
        startRow = blockIdx_ * rowsPerCore;
        endRow = Min(startRow + rowsPerCore, outputRows);
    } else {
        startRow = blockIdx_ * perCoreIndicesElements_;
        endRow = Min(startRow + coreIndicesElements_, outputRows);
    }
    return startRow < endRow;
}

template <typename T>
__aicore__ inline void MoeV3FullLoadBase<T>::FreeLocalTensor()
{
    LocalTensor<int32_t> sortedExpertIdx = sortedExpertIdxQueue_.DeQue<int32_t>();
    LocalTensor<uint32_t> sortedRowIdx = sortedRowIdxQueue_.DeQue<uint32_t>();
    sortedExpertIdxQueue_.FreeTensor(sortedExpertIdx);
    sortedRowIdxQueue_.FreeTensor(sortedRowIdx);

    if (!epFullload_ || dropPadMode_ == DROP_PAD_MODE) {
        LocalTensor<int32_t> expandedRowIdx = expandedRowIdxQueue_.DeQue<int32_t>();
        expandedRowIdxQueue_.FreeTensor(expandedRowIdx);
    }
}

template <typename T>
__aicore__ inline void MoeV3FullLoadBase<T>::TopkWeightScatterOut()
{
    LocalTensor<int32_t> sortedRowIdx = sortedRowIdxQueue_.DeQue<int32_t>();
    LocalTensor<int32_t> sortedExpertIdx = sortedExpertIdxQueue_.DeQue<int32_t>();

    int64_t startRowIdx = blockIdx_ * perCoreIndicesElements_;
    int64_t endRowIdx = Min(startRowIdx + coreIndicesElements_, activeNum_);
    int64_t elements = endRowIdx - startRowIdx;
    if (elements > 0) {
        uint32_t threadNum = static_cast<uint32_t>(Min(elements, SIMT_THREAD_NUM));
        asc_vf_call<FullLoadTopkWeightGatherSimt>(
            dim3{threadNum, 1, 1}, elements, startRowIdx, totalLength_, expertStart_, expertEnd_,
            (__ubuf__ int32_t*)sortedRowIdx.GetPhyAddr(), (__ubuf__ int32_t*)sortedExpertIdx.GetPhyAddr(),
            (__gm__ float*)topkWeightGm_.GetPhyAddr(), (__gm__ volatile float*)expandedTopkWeightGm_.GetPhyAddr());
    }

    sortedRowIdxQueue_.EnQue<int32_t>(sortedRowIdx);
    sortedExpertIdxQueue_.EnQue<int32_t>(sortedExpertIdx);
}

template <typename T>
__aicore__ inline void MoeV3FullLoadBase<T>::TopkWeightGatherOut()
{
    LocalTensor<int32_t> expandedRowIdx = expandedRowIdxQueue_.DeQue<int32_t>();

    int64_t startRowIdx = blockIdx_ * perCoreIndicesElements_;
    int64_t endRowIdx = startRowIdx + coreIndicesElements_;
    int64_t outputRows = (dropPadMode_ == DROP_PAD_MODE) ? outputRows_ : Min(actualExpertIdxNum_, activeNum_);
    int64_t elements = endRowIdx - startRowIdx;
    if (elements > 0) {
        uint32_t threadNum = static_cast<uint32_t>(Min(elements, SIMT_THREAD_NUM));
        asc_vf_call<FullLoadTopkWeightScatterSimt>(
            dim3{threadNum, 1, 1}, elements, startRowIdx, outputRows, (__ubuf__ int32_t*)expandedRowIdx.GetPhyAddr(),
            (__gm__ float*)topkWeightGm_.GetPhyAddr(), (__gm__ volatile float*)expandedTopkWeightGm_.GetPhyAddr());
    }

    expandedRowIdxQueue_.EnQue<int32_t>(expandedRowIdx);
}

template <typename T>
__aicore__ inline void MoeV3FullLoadBase<T>::TopkWeightZeroOut()
{
    int64_t perCoreRows = Ceil(outputRows_, needCoreNum_);
    int64_t startRow = blockIdx_ * perCoreRows;
    int64_t endRow = Min(startRow + perCoreRows, outputRows_);
    if (startRow >= endRow) {
        return;
    }
    int64_t rowCount = endRow - startRow;
    GlobalTensor<float> topkWeightZeroGm;
    topkWeightZeroGm.SetGlobalBuffer((__gm__ float*)expandedTopkWeightGm_.GetPhyAddr() + startRow, rowCount);
    SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
    InitGlobalMemory(topkWeightZeroGm, rowCount, 0.0f);
}

} // namespace MoeInitRoutingV3
#endif // MOE_V3_FULL_LOAD_BASE_H
