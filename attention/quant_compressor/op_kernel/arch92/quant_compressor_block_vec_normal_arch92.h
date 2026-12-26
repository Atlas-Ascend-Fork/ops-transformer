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
 * \file quant_compressor_block_vec_normal.h
 * \brief 量化 Compressor Vec NORMAL 变体 —— 继承自 QuantCompressorBlockVector 基类。
 *        参照非量化版本 compressor_block_vec_normal.h 的模式。
 */

#ifndef QUANT_COMPRESSOR_BLOCK_VEC_NORMAL_H
#define QUANT_COMPRESSOR_BLOCK_VEC_NORMAL_H

#include "quant_compressor_block_vec_arch92.h"
#include "quant_compressor_tools_arch92.h"
#include "vf/vf_softmax_quant_compressor_arch92.h"
#include "vf/vf_add_quant_compressor_arch92.h"
#include "vf/vf_mul_quant_compressor_arch92.h"
#include "vf/vf_dequant_quant_compressor_arch92.h"

using namespace AscendC;

namespace QuantCompressor {
using AscendC::CrossCoreSetFlag;
using AscendC::CrossCoreWaitFlag;

template <typename COMP>
class QuantCompressorBlockVectorNormal : public QuantCompressorBlockVector<COMP> {
public:
    using Base = QuantCompressorBlockVector<COMP>;
    using T = typename Base::T;
    using O_T = typename Base::O_T;

    __aicore__ inline QuantCompressorBlockVectorNormal(){};
    // =================================资源管理=================================
    __aicore__ inline void InitBuffers();
    // =================================执行计算=================================
    __aicore__ inline void ComputeVec1(const Vec1RunInfo& info);

private:
    __aicore__ inline void CopyInApe(const LocalTensor<T>& apeUb, uint32_t dStartIdx, uint32_t dDealSize);
    __aicore__ inline void AddApeToScore(const LocalTensor<T>& scoreLocal, const LocalTensor<T>& apeUb,
                                         const Vec1SliceInfo& sliceInfo, uint32_t dDealSize);
    __aicore__ inline void AddSingleApeToScore(const LocalTensor<T>& scoreLocal, const LocalTensor<T>& apeUb,
                                               const Vec1SliceInfo& sliceInfo, uint32_t dDealSize);
    template <bool IS_SCORE>
    __aicore__ inline void OverLap(const LocalTensor<T>& dstLocal, const LocalTensor<T>& srcLocal,
                                   const GlobalTensor<T>& srcGm, const GlobalTensor<T>& stateGm,
                                   const GlobalTensor<int32_t>& blockTableGm, const GlobalTensor<T>& cacheTcGm,
                                   const Vec1RunInfo& info, const Vec1SliceInfo& sliceInfo, const LoopInfo& loopInfo,
                                   uint32_t dStartIdx, uint32_t globalSeqIdx, uint32_t dDealSize);
    __aicore__ inline void OverLapScoreKv(const LocalTensor<T>& scoreLocal, const LocalTensor<T>& kvLocal,
                                          const Vec1RunInfo& info, const LoopInfo& loopInfo,
                                          const StatisticInfo& statisticInfo, const Vec1SliceInfo& originSliceInfo,
                                          uint32_t dStartIdx, uint32_t dDealSize, uint32_t dBaseSize,
                                          uint32_t needDealTcSize);
    __aicore__ inline void DealVec1BaseBlock(const Vec1RunInfo& info,
                                             QuantCompressorVec1SliceIterator<COMP>& sliceIterator,
                                             const LoopInfo& loopInfo, uint32_t dStartIdx, uint32_t dDealSize,
                                             uint32_t dBaseSize);
    __aicore__ inline void CalcGroupInfo(const Vec1RunInfo& info, Vec1SplitInfo& splitInfo);
    __aicore__ inline void CalcTaskDistribution(const Vec1RunInfo& info, Vec1SplitInfo& splitInfo);
    __aicore__ inline void UpdateIteratorState(const Vec1RunInfo& info, Vec1SplitInfo& splitInfo);
    __aicore__ inline Vec1SplitInfo SplitCoreV1(const Vec1RunInfo& info);
    __aicore__ inline bool IsVecSplitByBatch() const;
    __aicore__ inline void ComputeBatchTiles(const Vec1RunInfo& info, const Vec1SplitInfo& splitInfo,
                                             LoopInfo& loopInfo, uint32_t dStartIdx, uint32_t dDealSize);

    // ================================NORMAL 独有成员====================================
    uint32_t prevApeDStartIdx_ = 0;
    uint32_t prevApeDDealSize_ = 0;
    bool apeIsLoad_ = false;
    MSplitInfo mSplitInfo = {};
    bool rawBatchLoaded_ = false;
    uint32_t rawSeqStart_ = 0;
    uint32_t totalBatchNum_ = 0;
    LocalTensor<T> scoreResUb;
    LocalTensor<T> kvResUb;
};

template <typename COMP>
__aicore__ inline void QuantCompressorBlockVectorNormal<COMP>::InitBuffers()
{
    this->InitStaticTensors();
    this->InitVecSync();
    if constexpr (COMP::quantMode == QUANT_MODE::A8W8_A_HIFP8_PER_TENSOR_W_HIFP8_PER_CHANNEL) {
        this->LoadDescale();
    }
    PipeBarrier<PIPE_V>();
}

template <typename COMP>
__aicore__ inline void QuantCompressorBlockVectorNormal<COMP>::CopyInApe(const LocalTensor<T>& apeUb,
                                                                         uint32_t dStartIdx, uint32_t dDealSize)
{
    if (apeIsLoad_ && prevApeDStartIdx_ == dStartIdx && prevApeDDealSize_ == dDealSize) {
        return;
    }

    uint32_t copyRowCount = this->coff_ * this->cmpRatio_;
    uint32_t copyColCount = dDealSize;
    uint32_t dstSingleRowCount = dDealSize;
    uint32_t srcSingleRowCount = this->constInfo_.headDim;

    uint64_t gmOffset = dStartIdx;

    this->DataCopyWithInputQue(this->apeUb, this->apeGm_[gmOffset], copyRowCount, copyColCount, srcSingleRowCount,
                               dstSingleRowCount);

    prevApeDStartIdx_ = dStartIdx;
    prevApeDDealSize_ = dDealSize;
    apeIsLoad_ = true;
}

template <typename COMP>
__aicore__ inline void QuantCompressorBlockVectorNormal<COMP>::AddApeToScore(const LocalTensor<T>& scoreLocal,
                                                                             const LocalTensor<T>& apeUb,
                                                                             const Vec1SliceInfo& sliceInfo,
                                                                             uint32_t dDealSize)
{
    uint32_t singleRowElemNum = dDealSize * this->coff_;
    uint64_t scoreOffset = sliceInfo.dealedSeqCnt * singleRowElemNum;

    uint32_t tcDealSize = sliceInfo.dealTcSize;
    if (sliceInfo.headHolderSeqCnt > 0) {
        uint64_t apeOffset = sliceInfo.headHolderSeqCnt * singleRowElemNum;
        uint32_t row = tcDealSize == 1 ? sliceInfo.validSeqCnt : (this->cmpRatio_ - sliceInfo.headHolderSeqCnt);
        AddVF(scoreLocal[scoreOffset], this->apeUb[apeOffset], this->coff_ * row, dDealSize, dDealSize);
        scoreOffset += row * singleRowElemNum;
        tcDealSize -= 1;
    }
    if (tcDealSize == 0) {
        return;
    }
    if (sliceInfo.tailHolderSeqCnt > 0) {
        tcDealSize -= 1;
        uint64_t apeOffset = 0;
        uint32_t row = this->cmpRatio_ - sliceInfo.tailHolderSeqCnt;
        uint32_t tailScoreOffset = scoreOffset + tcDealSize * this->cmpRatio_ * singleRowElemNum;
        AddVF(scoreLocal[tailScoreOffset], this->apeUb[apeOffset], this->coff_ * row, dDealSize, dDealSize);
    }
    if (tcDealSize == 0) {
        return;
    }
    uint32_t row = this->cmpRatio_;
    for (uint32_t r = 0; r < tcDealSize; r++) {
        AddVF(scoreLocal[scoreOffset + r * row * singleRowElemNum], this->apeUb, this->coff_ * row, dDealSize,
              dDealSize);
    }
}

template <typename COMP>
__aicore__ inline void QuantCompressorBlockVectorNormal<COMP>::AddSingleApeToScore(const LocalTensor<T>& scoreLocal,
                                                                                   const LocalTensor<T>& apeUb,
                                                                                   const Vec1SliceInfo& sliceInfo,
                                                                                   uint32_t dDealSize)
{
    uint32_t singleRowElemNum = dDealSize * this->coff_;
    uint32_t dealRowCount = min(sliceInfo.sIdx, this->cmpRatio_);
    uint64_t scoreOffset = (this->cmpRatio_ - dealRowCount) * singleRowElemNum;
    uint64_t apeOffset = (this->cmpRatio_ - dealRowCount) * singleRowElemNum;
    AddVF(scoreLocal[scoreOffset], this->apeUb[apeOffset], dealRowCount, dDealSize, singleRowElemNum);
}

template <typename COMP>
template <bool IS_SCORE>
__aicore__ inline void QuantCompressorBlockVectorNormal<COMP>::OverLap(
    const LocalTensor<T>& dstLocal, const LocalTensor<T>& srcLocal, const GlobalTensor<T>& srcGm,
    const GlobalTensor<T>& stateGm, const GlobalTensor<int32_t>& blockTableGm, const GlobalTensor<T>& cacheTcGm,
    const Vec1RunInfo& info, const Vec1SliceInfo& sliceInfo, const LoopInfo& loopInfo, uint32_t dStartIdx,
    uint32_t globalSeqIdx, uint32_t dDealSize)
{
    if (sliceInfo.dealTcSize == 0) {
        return;
    }

    if constexpr (IS_SCORE) {
        AddApeToScore(srcLocal, this->apeUb, sliceInfo, dDealSize);
        PipeBarrier<PIPE_V>();
    }
    this->SaveState(srcLocal, stateGm, blockTableGm, sliceInfo, dStartIdx, dDealSize, dDealSize,
                    static_cast<uint32_t>(IS_SCORE));
    this->template ReadState<IS_SCORE>(dstLocal, stateGm, blockTableGm, sliceInfo, dStartIdx, dDealSize,
                                       static_cast<uint32_t>(IS_SCORE));

    if constexpr (COMP::coff == COFF::OVERLAP) {
        uint32_t nextC1V1DbIdx = (info.c1v1DbIdx + 1) % this->constInfo_.dbWorkspaceRatio;
        GlobalTensor<T> nextCacheTcGm = cacheTcGm[nextC1V1DbIdx * this->cmpRatio_ * this->constInfo_.headDim];
        this->SaveToWorkSpace(srcLocal, nextCacheTcGm, sliceInfo, loopInfo, dStartIdx, dDealSize);
    }
    if (sliceInfo.compressTcSize > 0) {
        this->PadAlign(dstLocal, srcLocal, sliceInfo, 0, dDealSize, dDealSize);
        if constexpr (COMP::coff == COFF::OVERLAP) {
            GlobalTensor<T> curCacheTcGm = cacheTcGm[info.c1v1DbIdx * this->cmpRatio_ * this->constInfo_.headDim];
            this->template LoadFromWorkSpace<IS_SCORE>(dstLocal, curCacheTcGm, srcGm, srcLocal, sliceInfo, loopInfo,
                                                       dStartIdx, globalSeqIdx, dDealSize);
        }
    }
}

template <typename COMP>
__aicore__ inline void QuantCompressorBlockVectorNormal<COMP>::OverLapScoreKv(
    const LocalTensor<T>& scoreLocal, const LocalTensor<T>& kvLocal, const Vec1RunInfo& info, const LoopInfo& loopInfo,
    const StatisticInfo& statisticInfo, const Vec1SliceInfo& originSliceInfo, uint32_t dStartIdx, uint32_t dDealSize,
    uint32_t dBaseSize, uint32_t needDealTcSize)
{
    QuantCompressorVec1SliceIterator overLapSliceIterator(this->tools_);
    overLapSliceIterator.SetMaxBatchSize(this->constInfo_.batchSize);
    Vec1SliceInfo& overLapSliceInfo = overLapSliceIterator.GetSlice();

    // batch 驻留模式下原始数据已在 ComputeBatchTiles 里按 batch tile 搬入并 dequant
    uint32_t rawOffset = rawBatchLoaded_ ? (originSliceInfo.dealedSeqCnt - rawSeqStart_) * this->coff_ * dDealSize : 0U;
    GlobalTensor<T> scoreDBMm1ResGm = this->scoreMm1ResGm_[info.c1v1DbIdx * this->constInfo_.dbSize];
    LocalTensor<T> scoreUb;
    bool useVecSync = (this->constInfo_.kBaseNum == 1U);
    if (rawBatchLoaded_) {
        scoreUb = scoreResUb[rawOffset];
    } else {
        scoreUb = this->mm1ResUb;
        if (useVecSync) {
            WaitFlag<HardEvent::V_MTE2>(this->mm1VToMte2Id_);
        }
        this->FromWokrSpaceToUb(scoreUb, scoreDBMm1ResGm, originSliceInfo.dealedSeqCnt, statisticInfo.dealSeqCnt,
                                dStartIdx, dDealSize);
        if (useVecSync) {
            SetFlag<HardEvent::MTE2_V>(this->mm1Mte2ToVId_);
            WaitFlag<HardEvent::MTE2_V>(this->mm1Mte2ToVId_);
        }
        this->template Dequant<false>(scoreUb, scoreUb, this->xWGateDescaleUb[dStartIdx], statisticInfo.dealSeqCnt,
                                      dDealSize, dDealSize);
        PipeBarrier<PIPE_V>();
    }
    overLapSliceIterator.Reset(originSliceInfo.bIdx, originSliceInfo.sIdx, 0U, 0U);
    overLapSliceIterator.SetNeedDealTcSize(needDealTcSize);
    while (!overLapSliceIterator.IsEnd()) {
        overLapSliceIterator.GetSlice();
        OverLap<true>(scoreLocal, scoreUb, scoreDBMm1ResGm, this->stateCacheGm_, this->stateBlockTableGm_,
                      this->scoreCacheTcGm_, info, overLapSliceInfo, loopInfo, dStartIdx, originSliceInfo.dealedSeqCnt,
                      dDealSize);
        overLapSliceIterator.IteratorSlice();
    }
    if (!rawBatchLoaded_ && useVecSync) {
        SetFlag<HardEvent::V_MTE2>(this->mm1VToMte2Id_);
    }

    if constexpr (COMP::coff == COFF::OVERLAP) {
        if (originSliceInfo.sIdx != 0 && originSliceInfo.compressTcSize > 0 &&
            (!loopInfo.isCoreRowFirst || !loopInfo.isCoreLoopFirst)) {
            PipeBarrier<PIPE_V>();
            AddSingleApeToScore(scoreLocal, this->apeUb, originSliceInfo, dDealSize);
        }
    }

    GlobalTensor<T> kvDBMm1ResGm = this->kvMm1ResGm_[info.c1v1DbIdx * this->constInfo_.dbSize];
    LocalTensor<T> kvUb;
    if (rawBatchLoaded_) {
        kvUb = kvResUb[rawOffset];
    } else {
        kvUb = this->mm1ResUb;
        if (useVecSync) {
            WaitFlag<HardEvent::V_MTE2>(this->mm1VToMte2Id_);
        }
        this->FromWokrSpaceToUb(kvUb, kvDBMm1ResGm, originSliceInfo.dealedSeqCnt, statisticInfo.dealSeqCnt, dStartIdx,
                                dDealSize);
        if (useVecSync) {
            SetFlag<HardEvent::MTE2_V>(this->mm1Mte2ToVId_);
            WaitFlag<HardEvent::MTE2_V>(this->mm1Mte2ToVId_);
        }
        this->template Dequant<false>(kvUb, kvUb, this->xWKvDescaleUb[dStartIdx], statisticInfo.dealSeqCnt, dDealSize,
                                      dDealSize);
        PipeBarrier<PIPE_V>();
    }
    overLapSliceIterator.Reset(originSliceInfo.bIdx, originSliceInfo.sIdx, 0U, 0U);
    overLapSliceIterator.SetNeedDealTcSize(needDealTcSize);

    while (!overLapSliceIterator.IsEnd()) {
        overLapSliceIterator.GetSlice();
        OverLap<false>(kvLocal, kvUb, kvDBMm1ResGm, this->stateCacheGm_, this->stateBlockTableGm_, this->kvCacheTcGm_,
                       info, overLapSliceInfo, loopInfo, dStartIdx, originSliceInfo.dealedSeqCnt, dDealSize);
        overLapSliceIterator.IteratorSlice();
    }
    if (!rawBatchLoaded_ && useVecSync) {
        SetFlag<HardEvent::V_MTE2>(this->mm1VToMte2Id_);
    }

    PipeBarrier<PIPE_V>();
}

template <typename COMP>
__aicore__ inline void QuantCompressorBlockVectorNormal<COMP>::DealVec1BaseBlock(
    const Vec1RunInfo& info, QuantCompressorVec1SliceIterator<COMP>& sliceIterator, const LoopInfo& loopInfo,
    uint32_t dStartIdx, uint32_t dDealSize, uint32_t dBaseSize)
{
    Vec1SliceInfo originSliceInfo = sliceIterator.GetSlice();
    uint32_t needDealTcSize = sliceIterator.GetNeedDealTcSize();
    StatisticInfo& statisticInfo = sliceIterator.template FullIteratorSlice<true>();
    if (statisticInfo.actualTcCnt == 0) {
        return;
    }
    LocalTensor<T> scoreLocal = this->tmp1Ub;
    LocalTensor<T> kvLocal = this->tmp2Ub;

    OverLapScoreKv(scoreLocal, kvLocal, info, loopInfo, statisticInfo, originSliceInfo, dStartIdx, dDealSize, dBaseSize,
                   needDealTcSize);

    if (statisticInfo.compressorScCnt > 0) {
        this->SoftmaxDN(scoreLocal, statisticInfo.compressorScCnt, dDealSize);
        PipeBarrier<PIPE_V>();
        LocalTensor<T> compressedUb = scoreLocal;
        this->KvMulReduceScore(kvLocal, scoreLocal, compressedUb, statisticInfo.compressorScCnt, dDealSize);
        PipeBarrier<PIPE_V>();
        this->CopyOutVec1ResToOutput(compressedUb, originSliceInfo, statisticInfo.compressorScCnt, dStartIdx,
                                     dDealSize);
    }
    this->compressedCnt_ += statisticInfo.compressorScCnt;
}

template <typename COMP>
__aicore__ inline bool QuantCompressorBlockVectorNormal<COMP>::IsVecSplitByBatch() const
{
    return COMP::xLayout == X_LAYOUT::BSH && this->constInfo_.sSize > 0 &&
           this->constInfo_.sSize <= VEC_BATCH_SPLIT_MAX_SEQ_SIZE;
}

template <typename COMP>
__aicore__ inline void QuantCompressorBlockVectorNormal<COMP>::CalcGroupInfo(const Vec1RunInfo& info,
                                                                             Vec1SplitInfo& splitInfo)
{
    uint32_t aiCoreNum = this->constInfo_.usedCoreNum * this->cvRatio_;
    // 分核参照量：batch 分核时为轮次内 batch 总数，否则为轮次内 TC 块总数
    uint32_t splitRefNum = info.dealTcNum;
    if (IsVecSplitByBatch()) {
        totalBatchNum_ = info.windowSeqCnt / this->constInfo_.sSize;
        splitRefNum = totalBatchNum_;
    }
    splitRefNum = max(splitRefNum, 1U);
    splitInfo.dBaseSize =
        this->constInfo_.headDim / min(FloorPow2(aiCoreNum), CeilPow2(CeilDivT(aiCoreNum, splitRefNum)));
    // 32B(8个FP32)对齐的UB列窗口上限。dBaseSize 超过它时 CalcTilingStrategy 会走
    // dSplitSize = dBaseSize/dLoopCount 整数除法拆分，切出的列窗口非32B对齐
    // （DataCopy 的 blockLen/srcGap 整数除法错位 → 行间源偏移错误 → 数据错乱）。
    // clamp 到"不超过 maxDealColNum 的最大2的幂"后，dSplitSize 恒等于 dBaseSize
    // （2的幂，天然8元素对齐），不再进入拆分分支。
    uint32_t maxDealColNum = BUFFER_SIZE_BYTE_64K / (this->cmpRatio_ * this->coff_ * sizeof(T));
    splitInfo.dBaseSize = min(splitInfo.dBaseSize, FloorPow2(Trunc(maxDealColNum, BlockElementNum<T>())));
    if (this->constInfo_.kBaseNum > 1) {
        splitInfo.dBaseSize = max(splitInfo.dBaseSize, FP32_REPEAT_ELEMENT_NUM);
    }
    // 结果输出到GM前必须转换成O_T，dBaseSize * sizeof(O_T)需32B对齐
    splitInfo.dBaseSize = max(splitInfo.dBaseSize, BlockElementNum<O_T>());
    splitInfo.vec1GroupSize = this->constInfo_.headDim / splitInfo.dBaseSize;
    splitInfo.vec1GroupNum = min(static_cast<uint32_t>(aiCoreNum / splitInfo.vec1GroupSize), splitRefNum);
}

template <typename COMP>
__aicore__ inline void QuantCompressorBlockVectorNormal<COMP>::CalcTaskDistribution(const Vec1RunInfo& info,
                                                                                    Vec1SplitInfo& splitInfo)
{
    uint32_t blockIdx = GetBlockIdx();
    uint32_t groupSize = splitInfo.vec1GroupSize;
    uint32_t groupNum = splitInfo.vec1GroupNum;

    if (IsVecSplitByBatch()) {
        // 按 batch 均分（同 FULL_LOAD）：行组负责轮次内第 [preDealBatchNum, preDealBatchNum+dealBatchNum) 个 batch
        uint32_t totalDealBatchNum = totalBatchNum_;
        if (blockIdx < groupSize * (totalDealBatchNum % groupNum)) {
            splitInfo.dealBatchNum = totalDealBatchNum / groupNum + 1;
            splitInfo.preDealBatchNum = splitInfo.dealBatchNum * (blockIdx / groupSize);
        } else if (blockIdx < groupSize * groupNum) {
            splitInfo.dealBatchNum = totalDealBatchNum / groupNum;
            splitInfo.preDealBatchNum = splitInfo.dealBatchNum * (blockIdx / groupSize) + totalDealBatchNum % groupNum;
        } else {
            splitInfo.dealBatchNum = 0;
            splitInfo.preDealBatchNum = totalDealBatchNum;
        }
        return;
    }

    uint32_t dealTcNum = info.dealTcNum;

    if (blockIdx < groupSize * (dealTcNum % groupNum)) {
        splitInfo.dealTcSize = dealTcNum / groupNum + 1;
        splitInfo.preDealTcSize = splitInfo.dealTcSize * (blockIdx / groupSize);
    } else if (blockIdx < groupSize * groupNum) {
        splitInfo.dealTcSize = dealTcNum / groupNum;
        splitInfo.preDealTcSize = splitInfo.dealTcSize * (blockIdx / groupSize) + dealTcNum % groupNum;
    } else {
        splitInfo.dealTcSize = 0;
        splitInfo.preDealTcSize = dealTcNum;
    }
}

template <typename COMP>
__aicore__ inline void QuantCompressorBlockVectorNormal<COMP>::UpdateIteratorState(const Vec1RunInfo& info,
                                                                                   Vec1SplitInfo& splitInfo)
{
    if (IsVecSplitByBatch()) {
        // 轮次起止均为 batch 起点，workspace 行偏移按已跳过 batch 的行数推进
        splitInfo.curBStart = info.bStart + splitInfo.preDealBatchNum;
        splitInfo.curSStart = splitInfo.preDealBatchNum == 0U ? info.sStart : 0U;
        splitInfo.dealSeqStartIdx = splitInfo.preDealBatchNum * this->constInfo_.sSize;
        splitInfo.preDealTcSize = 0U;
        splitInfo.curCompressedCnt = 0U;
        uint32_t dealTcSize = 0U;
        uint32_t compressedCnt = 0U;
        uint32_t dealBEnd = splitInfo.curBStart + splitInfo.dealBatchNum;
        for (uint32_t bIdx = splitInfo.curBStart; bIdx < dealBEnd && bIdx < this->constInfo_.batchSize; ++bIdx) {
            uint32_t bStartPos = this->GetStartPos(bIdx);
            uint32_t seqLength = this->GetSeqLength(bIdx);
            uint32_t seqUsed = this->GetSeqUsed(bIdx);
            dealTcSize += this->template CeilDivCmpRatio<uint32_t>(bStartPos + seqLength) -
                          this->template DivCmpRatio<uint32_t>(bStartPos);
            compressedCnt += this->template DivCmpRatio<uint32_t>(bStartPos + seqUsed) -
                             this->template DivCmpRatio<uint32_t>(bStartPos);
        }
        splitInfo.dealTcSize = dealTcSize;
        splitInfo.totalCompressedCnt = compressedCnt;
        return;
    }

    QuantCompressorVec1SliceIterator sliceIterator(this->tools_);
    sliceIterator.SetMaxBatchSize(this->constInfo_.batchSize);
    sliceIterator.Reset(info.bStart, info.sStart, 0U, 0U);
    Vec1SliceInfo& sliceInfo = sliceIterator.GetSlice();

    // 处理前序任务量，更新起始索引
    if (splitInfo.preDealTcSize > 0) {
        sliceIterator.SetNeedDealTcSize(splitInfo.preDealTcSize);
        StatisticInfo& statisticInfo = sliceIterator.template FullIteratorSlice<true>();
        splitInfo.curCompressedCnt = statisticInfo.compressorScCnt;
        splitInfo.dealSeqStartIdx = sliceInfo.dealedSeqCnt;
        splitInfo.curBStart = sliceInfo.bIdx;
        splitInfo.curSStart = sliceInfo.sIdx;
    } else {
        splitInfo.curCompressedCnt = 0;
        splitInfo.dealSeqStartIdx = 0;
        splitInfo.curBStart = info.bStart;
        splitInfo.curSStart = info.sStart;
    }

    // 处理当前核实际要跑的任务量
    sliceIterator.SetNeedDealTcSize(info.dealTcNum - splitInfo.preDealTcSize);
    StatisticInfo& statisticInfo = sliceIterator.template FullIteratorSlice<true>();
    splitInfo.totalCompressedCnt = splitInfo.curCompressedCnt + statisticInfo.compressorScCnt;
}

template <typename COMP>
__aicore__ inline Vec1SplitInfo QuantCompressorBlockVectorNormal<COMP>::SplitCoreV1(const Vec1RunInfo& info)
{
    Vec1SplitInfo splitInfo;

    // 1. 计算基础分组和分片大小
    CalcGroupInfo(info, splitInfo);
    if (splitInfo.vec1GroupNum == 0U) {
        return splitInfo;
    }

    // 2. 根据当前的 BlockIdx 计算任务分配（负载均衡）
    CalcTaskDistribution(info, splitInfo);

    // 3. 刷新迭代器并获取当前核的起始位置状态
    UpdateIteratorState(info, splitInfo);

    if (splitInfo.dealTcSize == 0) {
        return splitInfo;
    }

    // 4. 计算具体在内存中的切块（Tiling）逻辑
    this->CalcTilingStrategy(splitInfo);

    return splitInfo;
}

template <typename COMP>
__aicore__ inline void QuantCompressorBlockVectorNormal<COMP>::ComputeBatchTiles(const Vec1RunInfo& info,
                                                                                 const Vec1SplitInfo& splitInfo,
                                                                                 LoopInfo& loopInfo, uint32_t dStartIdx,
                                                                                 uint32_t dDealSize)
{
    // 原始数据按 S 切 batch tile 驻留 UB（每块 32K），避免每个压缩窗都回读 workspace
    const uint32_t batchCapacity =
        BUFFER_SIZE_BYTE_32K / (this->constInfo_.sSize * this->coff_ * dDealSize * sizeof(T));
    GlobalTensor<T> scoreGm = this->scoreMm1ResGm_[info.c1v1DbIdx * this->constInfo_.dbSize];
    GlobalTensor<T> kvGm = this->kvMm1ResGm_[info.c1v1DbIdx * this->constInfo_.dbSize];
    QuantCompressorVec1SliceIterator<COMP> sliceIterator(this->tools_);
    for (uint32_t batchOffset = 0; batchOffset < splitInfo.dealBatchNum; batchOffset += batchCapacity) {
        const uint32_t batchCount = min(batchCapacity, splitInfo.dealBatchNum - batchOffset);
        const uint32_t bStart = splitInfo.curBStart + batchOffset;
        const uint32_t bEnd = bStart + batchCount;
        rawSeqStart_ = splitInfo.dealSeqStartIdx + batchOffset * this->constInfo_.sSize;
        scoreResUb = this->mm1ResUb;
        kvResUb = scoreResUb[BUFFER_SIZE_BYTE_32K / sizeof(T)];
        bool useVecSync = (this->constInfo_.kBaseNum == 1U);
        if (useVecSync) {
            WaitFlag<HardEvent::V_MTE2>(this->mm1VToMte2Id_);
        }
        this->FromWokrSpaceToUb(scoreResUb, scoreGm, rawSeqStart_, batchCount * this->constInfo_.sSize, dStartIdx,
                                dDealSize);
        this->FromWokrSpaceToUb(kvResUb, kvGm, rawSeqStart_, batchCount * this->constInfo_.sSize, dStartIdx, dDealSize);
        if (useVecSync) {
            SetFlag<HardEvent::MTE2_V>(this->mm1Mte2ToVId_);
            WaitFlag<HardEvent::MTE2_V>(this->mm1Mte2ToVId_);
        }
        this->template Dequant<false, false>(scoreResUb, scoreResUb, this->xWGateDescaleUb[dStartIdx],
                                             batchCount * this->constInfo_.sSize, dDealSize, dDealSize);
        this->template Dequant<false, false>(kvResUb, kvResUb, this->xWKvDescaleUb[dStartIdx],
                                             batchCount * this->constInfo_.sSize, dDealSize, dDealSize);
        PipeBarrier<PIPE_V>();
        rawBatchLoaded_ = true;

        uint32_t tcCount = 0;
        for (uint32_t bIdx = bStart; bIdx < bEnd; ++bIdx) {
            uint64_t startPos = this->GetStartPos(bIdx);
            tcCount += CeilDivT(startPos + this->constInfo_.sSize, static_cast<uint64_t>(this->cmpRatio_)) -
                       startPos / this->cmpRatio_;
        }
        sliceIterator.SetMaxBatchSize(this->constInfo_.batchSize);
        sliceIterator.Reset(bStart, 0U, rawSeqStart_, 0U);
        for (uint32_t tcIdx = 0; tcIdx < tcCount; tcIdx += splitInfo.tcSplitSize) {
            loopInfo.isCoreLoopFirst = batchOffset == 0 && tcIdx == 0;
            loopInfo.isCoreLoopLast =
                batchOffset + batchCount == splitInfo.dealBatchNum && tcIdx + splitInfo.tcSplitSize >= tcCount;
            sliceIterator.SetNeedDealTcSize(min(splitInfo.tcSplitSize, tcCount - tcIdx));
            sliceIterator.SetDealedTcCnt(0U);
            DealVec1BaseBlock(info, sliceIterator, loopInfo, dStartIdx, dDealSize, splitInfo.dBaseSize);
        }
        rawBatchLoaded_ = false;
        if (useVecSync) {
            SetFlag<HardEvent::V_MTE2>(this->mm1VToMte2Id_);
        }
    }
}

template <typename COMP>
__aicore__ inline void QuantCompressorBlockVectorNormal<COMP>::ComputeVec1(const Vec1RunInfo& info)
{
    if (IsVecSplitByBatch() ? (info.windowSeqCnt == 0U) : (info.dealTcNum == 0U)) {
        return;
    }
    uint32_t preCompressedCnt = this->compressedCnt_;
    Vec1SplitInfo splitInfo = SplitCoreV1(info);
    // 计算当前VecCore的任务量
    if (splitInfo.dealTcSize == 0) {
        this->compressedCnt_ += splitInfo.totalCompressedCnt;
        return;
    }

    LoopInfo loopInfo = this->GetLoopInfo(splitInfo);

    QuantCompressorVec1SliceIterator sliceIterator(this->tools_);
    sliceIterator.SetMaxBatchSize(this->constInfo_.batchSize);
    // 切块循环
    uint64_t baseOffset = loopInfo.coreColIdx * splitInfo.dBaseSize;
    for (uint32_t dLoopIdx = 0; dLoopIdx < splitInfo.dLoopCount; dLoopIdx++) {
        uint64_t dBaseOffset = baseOffset + dLoopIdx * splitInfo.dSplitSize;

        CopyInApe(this->apeUb, dBaseOffset, splitInfo.dSplitSize);

        if (IsVecSplitByBatch()) {
            ComputeBatchTiles(info, splitInfo, loopInfo, dBaseOffset, splitInfo.dSplitSize);
            continue;
        }
        sliceIterator.Reset(splitInfo.curBStart, splitInfo.curSStart, splitInfo.dealSeqStartIdx, 0U);
        this->compressedCnt_ = preCompressedCnt + splitInfo.curCompressedCnt;
        for (uint32_t tcIdx = 0; tcIdx < splitInfo.dealTcSize; tcIdx += splitInfo.tcSplitSize) {
            uint32_t actDealTcSize = min(splitInfo.tcSplitSize, splitInfo.dealTcSize - tcIdx);

            loopInfo.isCoreLoopFirst = tcIdx == 0;
            loopInfo.isCoreLoopLast = tcIdx + splitInfo.tcSplitSize >= splitInfo.dealTcSize;
            // 处理单个切块
            sliceIterator.SetNeedDealTcSize(actDealTcSize);
            sliceIterator.SetDealedTcCnt(0U);
            DealVec1BaseBlock(info, sliceIterator, loopInfo, dBaseOffset, splitInfo.dSplitSize, splitInfo.dBaseSize);
        }
    }
    this->compressedCnt_ = preCompressedCnt + splitInfo.totalCompressedCnt;
}
} // namespace QuantCompressor
#endif // QUANT_COMPRESSOR_BLOCK_VEC_NORMAL_H
