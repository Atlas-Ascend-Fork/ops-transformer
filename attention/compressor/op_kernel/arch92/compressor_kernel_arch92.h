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
 * \file compressor_kernel.h
 * \brief
 */

#ifndef COMPRESSOR_KERNEL_H
#define COMPRESSOR_KERNEL_H

#include "compressor_comm_arch92.h"
#include "compressor_template_tiling_key_arch92.h"
#include "compressor_tiling_data_arch92.h"
#include "compressor_tools_arch92.h"
#include "compressor_block_cube_arch92.h"
#include "compressor_block_vec_normal_arch92.h"
#include "compressor_block_vec_full_load_arch92.h"

using namespace AscendC;

namespace Compressor {

template <typename COMP, bool IS_FULL_LOAD = false>
class CompressorKernel {
public:
    __aicore__ inline CompressorKernel(TPipe* pipe,
                                       __tiling_data_ptr__ optiling::CompressorTilingData* __restrict tilingData)
        : pipe_(pipe),
          tilingData_(tilingData)
    {}

    __aicore__ inline void Init(__gm__ uint8_t* x, __gm__ uint8_t* wKv, __gm__ uint8_t* wGate,
                                __gm__ uint8_t* stateCache, __gm__ uint8_t* ape, __gm__ uint8_t* stateBlockTable,
                                __gm__ uint8_t* cuSeqlens, __gm__ uint8_t* seqUsed, __gm__ uint8_t* startPos,
                                __gm__ uint8_t* cmpKvOut, __gm__ uint8_t* softmaxScoreOut, __gm__ uint8_t* kvOut,
                                __gm__ uint8_t* workspace);
    __aicore__ inline void Process();

private:
    // ================================Init functions==================================
    __aicore__ inline void InitWorkspace(__gm__ uint8_t* workspace);
    // ================================Process functions================================
    __aicore__ inline void InitTilingData();
    // 运行时K轴切分（NORMAL独有）
    __aicore__ inline void SplitK();
    __aicore__ inline void SkipInvalidBatch(BatchInfo& batchInfo);
    // 更新当前组信息（NORMAL独有）
    __aicore__ inline void UpdateCurGroup(BasicBlockInfo& basicBlockInfo, BatchInfo batchInfo, uint32_t& curGroupQuota,
                                          uint32_t curDealSeq);
    // 单次循环的batch切分（NORMAL独有）
    __aicore__ inline BasicBlockInfo SkipOneLoop(BatchInfo& batchInfo);
    // 计算分核基本信息
    __aicore__ inline void CalcSplitCoreInfo();

    __aicore__ inline void AllocEventID();
    __aicore__ inline void FreeEventID();
    __aicore__ inline void ComputeMm1(const RunInfo& info, bool isNeedExcute = true);
    __aicore__ inline void ComputeVec1(const Vec1RunInfo& info);

    __aicore__ inline bool IsNeedExcuteC1(RunInfo info);
    __aicore__ inline void CalcNeedStateConflictScan();
    // 本轮是否同时包含"同槽 batch"的读片与写片（需要把本轮 state 写先暂存）
    __aicore__ inline bool NeedTempStateCache(const Vec1RunInfo& info);
    // 计算Cube/Vec1参数（NORMAL独有）
    __aicore__ inline void CalcC1V1Params(RunInfo& info, Vec1RunInfo& vec1Info, BatchInfo& batchInfo, uint32_t loopIdx);
    // 从constInfo直接读取mStart/mEnd（FULL_LOAD独有）
    __aicore__ inline void CalcCubeParams(RunInfo& info);
    // 计算vec1所需的压缩TC数量（FULL_LOAD独有）

    __aicore__ inline uint32_t GetBatchByTIdx(uint64_t tIdx, uint32_t& bIdxLow);
    __aicore__ inline uint32_t CalcTotalDataSize(uint64_t loopStartTIdx, uint32_t& bIdxLow);
    // NORMAL 模板 vec 按 batch 分核（s<=4）时，轮次需按 batch 收尾
    __aicore__ inline bool IsVecSplitByBatch() const;
    __aicore__ inline void CalcCubeParamsByTIdx(RunInfo& info, uint64_t& loopStartTIdx, uint32_t& bIdxLow);
    __aicore__ inline uint32_t GetLoopTimesByTIdx();

    // NORMAL/FULL_LOAD主循环体分离
    __aicore__ inline void ProcessNormalLoop();
    __aicore__ inline void ProcessFullLoadLoop();

    using X_T = typename AscendC::Conditional<COMP::xDtype == X_DTYPE::BF16, bfloat16_t, half>::type;
    using T = float;
    using MM1_OUT_T = T;
    using VEC1_OUT_T = T;

    // 常量
    static constexpr uint64_t SYNC_MODE0 = 0;
    static constexpr uint64_t SYNC_MODE2 = 4;
    static constexpr uint32_t SYNC_C1_FLAG = 3;
    static constexpr uint32_t SYNC_V1_FLAG = 4;
    static constexpr uint32_t SYNC_V1_FLAG2 = 5;
    static constexpr uint32_t SYNC_C1_V1_FLAG = 7;
    static constexpr uint32_t SYNC_V1_C1_FLAG = 9;
    // cache_mode=2：全 AIV 暂存写完成 / 落盘完成，不与 AIC 的流水同步混用。
    static constexpr uint32_t SYNC_V1_STATE_READY_FLAG = 11;
    static constexpr uint32_t SYNC_V1_STATE_DONE_FLAG = 12;

    // ==============================TilingData&TPipe==============================
    TPipe* pipe_;
    __tiling_data_ptr__ optiling::CompressorTilingData* __restrict tilingData_;
    // ===========================Workspace Global Tensor===========================
    GlobalTensor<MM1_OUT_T> mm1KvResGm;
    GlobalTensor<MM1_OUT_T> mm1ScoreResGm;
    GlobalTensor<MM1_OUT_T> vec1KvCacheGm;
    GlobalTensor<MM1_OUT_T> vec1ScoreCacheGm;
    GlobalTensor<MM1_OUT_T> vec1InputKvGm_;
    GlobalTensor<MM1_OUT_T> vec1InputScoreGm_;
    GlobalTensor<VEC1_OUT_T> tempStateCacheGm; // cache_mode=2 一轮 state 写暂存
    // ================================Task Info====================================
    CompressorTools<COMP> tools_;
    ConstInfo constInfo{};

    // ==============================Service Define==============================
    CompressorBlockCube<COMP, IS_FULL_LOAD> blockCube_;
    using VecType = typename AscendC::Conditional<IS_FULL_LOAD, CompressorBlockVectorFullLoad<COMP>,
                                                  CompressorBlockVectorNormal<COMP>>::type;
    VecType blockVec_;

    uint32_t loopTimes = 0;
    uint32_t cubeLoop = 0;
    uint32_t vec1Loop = 0;
    uint32_t kStartIdx_ = 0;
    uint32_t dealKSize_ = 0;
    uint32_t hStart_ = 0;
    bool isFirstUpdateCurGroup = true;
    uint32_t cvRatio_ = 2U;
    bool needStateConflictScan = false;
};

template <typename COMP, bool IS_FULL_LOAD>
__aicore__ inline void CompressorKernel<COMP, IS_FULL_LOAD>::Init(
    __gm__ uint8_t* x, __gm__ uint8_t* wKv, __gm__ uint8_t* wGate, __gm__ uint8_t* stateCache, __gm__ uint8_t* ape,
    __gm__ uint8_t* stateBlockTable, __gm__ uint8_t* cuSeqlens, __gm__ uint8_t* seqUsed, __gm__ uint8_t* startPos,
    __gm__ uint8_t* cmpKvOut, __gm__ uint8_t* softmaxScoreOut, __gm__ uint8_t* kvOut, __gm__ uint8_t* workspace)
{
    if ASCEND_IS_AIV {
        cvRatio_ = GetSubBlockNum();
        constInfo.aiCoreIdx = GetBlockIdx() / cvRatio_;
    } else {
        constInfo.aiCoreIdx = GetBlockIdx();
    }
    InitTilingData();
    // init tools
    tools_.toolParams_.seqSize = tilingData_->baseParams.seqSize;
    tools_.toolParams_.cmpRatio = tilingData_->baseParams.cmpRatio;
    tools_.Init(startPos, seqUsed, cuSeqlens);

    // 剔除尾部的无效batch
    for (; constInfo.batchSize > 0; --constInfo.batchSize) {
        uint32_t bSeqUsed = tools_.GetSeqLength(constInfo.batchSize - 1);
        if (bSeqUsed > 0) {
            break;
        }
    }

    // 所有batch的有效序列都为0时, 直接退出
    if (constInfo.batchSize == 0) {
        return;
    }

    // 0. 计算最后一个Tc块的起始位置
    constInfo.bIdxOfLastTc = constInfo.batchSize - 1;
    // 1. 计算head_dim的切分大小, 构建ConstInfo的其他信息
    CalcSplitCoreInfo();
    if constexpr (!IS_FULL_LOAD) {
        // 2. 运行时K轴切分
        SplitK();
        // 3. 计算循环次数
        loopTimes = GetLoopTimesByTIdx();
    } else {
        // 2. FULL_LOAD整块加载, 主循环只跑一次
        loopTimes = 1;
    }
    // 4. 初始化workspace
    InitWorkspace(workspace);
    // 5. 初始化block层
    if ASCEND_IS_AIC {
        blockCube_.InitParams(constInfo, tools_);
        blockCube_.Init(x, wKv, wGate, stateCache, ape, stateBlockTable, cuSeqlens, seqUsed, startPos, cmpKvOut);
        blockCube_.InitBuffers(pipe_);
        blockCube_.InitGlobalBuffers(mm1KvResGm, mm1ScoreResGm);
    } else {
        blockVec_.InitParams(constInfo, tools_, cvRatio_);
        blockVec_.Init(x, wKv, wGate, stateCache, ape, stateBlockTable, cuSeqlens, seqUsed, startPos, cmpKvOut,
                       softmaxScoreOut, kvOut);
        blockVec_.InitStaticTensors();
        blockVec_.InitVec1GlobalTensor(vec1InputKvGm_, vec1InputScoreGm_, vec1KvCacheGm, vec1ScoreCacheGm,
                                       tempStateCacheGm);
        CalcNeedStateConflictScan();
    }
}

template <typename COMP, bool IS_FULL_LOAD>
__aicore__ inline void CompressorKernel<COMP, IS_FULL_LOAD>::CalcNeedStateConflictScan()
{
    if constexpr (IS_FULL_LOAD || COMP::cacheMode != CACHE_MODE::RING_BUFFER) {
        // FULL_LOAD 不做暂存；非 ring 模式没有环槽复用，均不需要同槽保护
        needStateConflictScan = false;
        return;
    }
    if constexpr (COMP::hasApe) {
        // 传入 ape：走原刷新窗口与原读写顺序，不做同槽保护
        needStateConflictScan = false;
        return;
    }
    if constexpr (COMP::xLayout == X_LAYOUT::TH) {
        // 不传 ape（V2 接口）：arch92 的 GetLoopTimes 不经过 SkipInvalidBatch，这里遍历所有 batch。
        // 只有带历史状态（startPos > 0）的 batch 才会读回旧 state；物理 seqCnt >= seqUsed，
        // 写窗口跨度 <= seqUsed，历史读回 <= coff*cmpRatio-1，因此
        // seqCnt <= blockSize - coff*cmpRatio + 1 时该 batch 一定不会同槽。
        uint32_t minRingRows = static_cast<uint32_t>(COMP::coff) * constInfo.cmpRatio - 1U;
        uint32_t safeSeqSize = constInfo.blockSize > minRingRows ?
                                   constInfo.blockSize - static_cast<uint32_t>(COMP::coff) * constInfo.cmpRatio + 1U :
                                   0U;
        for (uint32_t bIdx = 0U; bIdx < constInfo.batchSize; ++bIdx) {
            if (tools_.GetStartPos(bIdx) == 0U) {
                // sp=0 的 batch 没有历史 state，本次不会读旧值，也就不存在"读旧写新"同槽
                continue;
            }
            if (tools_.GetSeqLength(bIdx) > safeSeqSize) {
                needStateConflictScan = true;
                return;
            }
        }
        needStateConflictScan = false;
        return;
    }
    // BSH：整段 batch 的写窗 + 读回都能装进环时直接排除
    uint64_t maxReadWriteSpan =
        static_cast<uint64_t>(constInfo.sSize) + static_cast<uint64_t>(COMP::coff) * constInfo.cmpRatio - 1U;
    if (constInfo.blockSize >= maxReadWriteSpan) {
        needStateConflictScan = false;
        return;
    }
    // 至此只剩 BSH 小环：单 batch 的 sp=0 prefill 没有历史状态，其余情况保守打开保护。
    needStateConflictScan = constInfo.batchSize != 1U || tools_.GetStartPos(0U) != 0U;
}

template <typename COMP, bool IS_FULL_LOAD>
__aicore__ inline bool CompressorKernel<COMP, IS_FULL_LOAD>::NeedTempStateCache(const Vec1RunInfo& info)
{
    if constexpr (COMP::cacheMode != CACHE_MODE::RING_BUFFER) {
        return false;
    } else {
        if (!needStateConflictScan || info.dealTcNum == 0U) {
            return false;
        }
        CompressorVec1SliceIterator<COMP> sliceIterator(tools_);
        sliceIterator.SetMaxBatchSize(constInfo.batchSize);
        sliceIterator.Reset(info.bStart, info.sStart, 0U, 0U);
        sliceIterator.SetNeedDealTcSize(info.dealTcNum);
        while (!sliceIterator.IsEnd()) {
            const Vec1SliceInfo& slice = sliceIterator.GetSlice();
            uint64_t sliceEnd = slice.bStartPos + slice.sIdx + slice.validSeqCnt;
            // 历史读只可能出现在前 r 行。按实际 V1 迭代器处理 seq_used 空洞和跨 batch，
            // 仅当本轮还会写入该 batch 的尾部状态时才暂存；长序列的分离读写轮不加同步。
            if (slice.compressTcSize > 0U && slice.sIdx < constInfo.cmpRatio &&
                GetRingWriteStart(slice.bStartPos, slice.bSeqUsed, constInfo.cmpRatio,
                                  static_cast<uint32_t>(COMP::coff), constInfo.blockSize, COMP::hasApe) < sliceEnd &&
                IsStateRWConflict(slice.bStartPos, slice.bSeqUsed, constInfo.cmpRatio,
                                  static_cast<uint32_t>(COMP::coff), constInfo.blockSize, COMP::hasApe)) {
                return true;
            }
            sliceIterator.IteratorSlice();
        }
        return false;
    }
}

template <typename COMP, bool IS_FULL_LOAD>
__aicore__ inline void CompressorKernel<COMP, IS_FULL_LOAD>::InitTilingData()
{
    constInfo.cmpRatio = tilingData_->baseParams.cmpRatio;
    constInfo.batchSize = tilingData_->baseParams.batchSize;
    constInfo.tokenSize = tilingData_->baseParams.tokenSize;
    constInfo.mBaseSize = tilingData_->innerSplitParams.mBaseSize;
    constInfo.dBaseSize = tilingData_->innerSplitParams.dBaseSize;
    constInfo.headDim = tilingData_->baseParams.headDim;
    constInfo.hSize = tilingData_->baseParams.hiddenSize;
    constInfo.sSize = tilingData_->baseParams.seqSize;
    constInfo.stateCacheStrideDim0 = tilingData_->baseParams.stateCacheStrideDim0;
    constInfo.usedCoreNum = tilingData_->baseParams.usedCoreNum;

    constInfo.blockNum = tilingData_->pageAttentionParams.blockNum;
    constInfo.blockSize = tilingData_->pageAttentionParams.blockSize;
    constInfo.maxBlockNumPerBatch = tilingData_->pageAttentionParams.maxBlockNumPerBatch;

    constInfo.nSize = tilingData_->baseParams.nSize;
    constInfo.vec1TailCacheSize = tilingData_->workspaceParams.vec1TailCacheSize;
    constInfo.dbWorkspaceRatio = tilingData_->workspaceParams.dbWorkspaceRatio;
    constInfo.batchConsistency = tilingData_->baseParams.batchConsistency;

    if constexpr (IS_FULL_LOAD) {
        constInfo.mStart = tilingData_->baseParams.splitCoreParam[constInfo.aiCoreIdx].mStart;
        constInfo.mEnd = tilingData_->baseParams.splitCoreParam[constInfo.aiCoreIdx].mEnd;
        constInfo.nStart = tilingData_->baseParams.splitCoreParam[constInfo.aiCoreIdx].nStart;
        constInfo.nEnd = tilingData_->baseParams.splitCoreParam[constInfo.aiCoreIdx].nEnd;
        constInfo.kStart = tilingData_->baseParams.splitCoreParam[constInfo.aiCoreIdx].kStart;
        constInfo.kEnd = tilingData_->baseParams.splitCoreParam[constInfo.aiCoreIdx].kEnd;
        constInfo.mLoopNum = tilingData_->baseParams.mLoopNum;
        constInfo.kBaseNum = tilingData_->baseParams.kBaseNum;
        constInfo.kBaseSize = tilingData_->baseParams.kBaseSize;
    } else {
        constInfo.kBaseSize = tilingData_->baseParams.kBaseSize;
        constInfo.kBaseNum = tilingData_->baseParams.kBaseNum;
    }
}

template <typename COMP, bool IS_FULL_LOAD>
__aicore__ inline void CompressorKernel<COMP, IS_FULL_LOAD>::SplitK()
{
    // 每轮固定不变，预计算后主循环直接复用
    if (constInfo.kBaseNum > 1) {
        kStartIdx_ = constInfo.curGroupIdx % constInfo.kBaseNum;
        const uint32_t largerSlices =
            (constInfo.hSize - constInfo.kBaseNum * constInfo.kBaseSize) / COMPRESSOR_K_SPLIT_ALIGNMENT;
        hStart_ = kStartIdx_ * constInfo.kBaseSize + min(kStartIdx_, largerSlices) * COMPRESSOR_K_SPLIT_ALIGNMENT;
        dealKSize_ = constInfo.kBaseSize + (kStartIdx_ < largerSlices ? COMPRESSOR_K_SPLIT_ALIGNMENT : 0U);
        if (constInfo.curGroupIdx >= constInfo.mGroupNum * constInfo.kBaseNum) {
            dealKSize_ = 0;
        }
    } else {
        kStartIdx_ = 0;
        dealKSize_ = constInfo.hSize;
        hStart_ = kStartIdx_ * dealKSize_;
    }
}

template <typename COMP, bool IS_FULL_LOAD>
__aicore__ inline void CompressorKernel<COMP, IS_FULL_LOAD>::SkipInvalidBatch(BatchInfo& batchInfo)
{
    for (; batchInfo.bIdx < constInfo.batchSize; ++batchInfo.bIdx) {
        batchInfo.seqCnt = tools_.GetSeqLength(batchInfo.bIdx);
        if (batchInfo.seqCnt > 0) {
            break;
        }
    }
    batchInfo.remSeqCnt = batchInfo.seqCnt;
    if (tools_.isExistSeqUsed_) {
        batchInfo.seqUsedCnt = tools_.GetSeqUsed(batchInfo.bIdx);
    } else {
        batchInfo.seqUsedCnt = batchInfo.seqCnt;
    }
    if (batchInfo.bIdx < constInfo.batchSize) {
        batchInfo.bStartPos = tools_.GetStartPos(batchInfo.bIdx);
        batchInfo.sIdx = 0;
        batchInfo.headHolderSeq = static_cast<uint32_t>(batchInfo.bStartPos % constInfo.cmpRatio);
        batchInfo.tcNum = CeilDivT(batchInfo.bStartPos + batchInfo.seqCnt, constInfo.cmpRatio) -
                          batchInfo.bStartPos / constInfo.cmpRatio;
        batchInfo.compressedTcNum =
            static_cast<uint32_t>((batchInfo.bStartPos + batchInfo.seqUsedCnt) / constInfo.cmpRatio -
                                  batchInfo.bStartPos / constInfo.cmpRatio);
    }
}

template <typename COMP, bool IS_FULL_LOAD>
__aicore__ inline void CompressorKernel<COMP, IS_FULL_LOAD>::UpdateCurGroup(BasicBlockInfo& basicBlockInfo,
                                                                            BatchInfo batchInfo,
                                                                            uint32_t& curGroupQuota,
                                                                            uint32_t curDealSeq)
{
    // 更新当前组的信息
    if (curGroupQuota == 0 && !isFirstUpdateCurGroup) {
        return;
    }
    isFirstUpdateCurGroup = false;
    basicBlockInfo.bIdx = batchInfo.bIdx;
    uint32_t curGroupDealSeq = curGroupQuota < curDealSeq ? curGroupQuota : curDealSeq;
    basicBlockInfo.sIdx = batchInfo.sIdx + curGroupDealSeq;
    basicBlockInfo.dealSeqCnt += curGroupDealSeq;
    curGroupQuota -= curGroupDealSeq;
    // 结尾需要跳batch，需要考虑在当前组起始为末尾，或者当前组起始大于整个M轴
    if ((curGroupQuota == 0 || basicBlockInfo.bIdx == constInfo.batchSize - 1) &&
        basicBlockInfo.sIdx == batchInfo.seqCnt) {
        basicBlockInfo.sIdx = 0;
        for (basicBlockInfo.bIdx++; basicBlockInfo.bIdx < constInfo.batchSize; ++basicBlockInfo.bIdx) {
            uint32_t seqCnt = tools_.GetSeqLength(basicBlockInfo.bIdx);
            if (seqCnt > 0) {
                break;
            }
        }
    }
}

template <typename COMP, bool IS_FULL_LOAD>
__aicore__ inline BasicBlockInfo CompressorKernel<COMP, IS_FULL_LOAD>::SkipOneLoop(BatchInfo& batchInfo)
{
    BasicBlockInfo basicBlockInfo{};
    isFirstUpdateCurGroup = true;
    uint32_t curGroupQuota = constInfo.mBaseSize * constInfo.mCurGroupIdx;
    uint32_t quota = constInfo.mGroupNum * constInfo.mBaseSize;
    for (; batchInfo.bIdx < constInfo.batchSize;) {
        uint32_t curDealSeq = 0;
        uint32_t curDealTcNum = 0;
        uint32_t curDealCompressedTcNum = 0;
        // 无法处理完当前整个batch
        if (quota < batchInfo.remSeqCnt) {
            // 向下对齐r，
            uint32_t alignSeq = constInfo.cmpRatio;
            if (batchInfo.bIdx == 0) {
                alignSeq = constInfo.cmpRatio - batchInfo.headHolderSeq;
            }
            if (quota > alignSeq) {
                uint64_t delta = (batchInfo.bStartPos + batchInfo.sIdx + quota) % constInfo.cmpRatio; // 超出对齐的部分
                curDealSeq = quota - delta;
                quota -= curDealSeq;
                curDealTcNum = CeilDivT(curDealSeq, constInfo.cmpRatio);
                curDealCompressedTcNum = min(curDealTcNum, batchInfo.compressedTcNum);
                // 更新当前组所需信息
                UpdateCurGroup(basicBlockInfo, batchInfo, curGroupQuota, curDealSeq);
                // 更新batch信息
                batchInfo.remSeqCnt = batchInfo.remSeqCnt - curDealSeq;
                batchInfo.sIdx = batchInfo.sIdx + curDealSeq;
                batchInfo.compressedTcNum -= curDealCompressedTcNum;
                batchInfo.tcNum -= curDealTcNum;
                // 更新loop信息
                basicBlockInfo.dealTcNum += curDealTcNum;
                basicBlockInfo.compressedTcNum += curDealCompressedTcNum;
            }
            break;
        } else {
            // 处理整个batch
            quota -= batchInfo.remSeqCnt;
            curDealSeq = batchInfo.remSeqCnt;
            curDealTcNum = batchInfo.tcNum;
            // 更新当前组所需信息
            UpdateCurGroup(basicBlockInfo, batchInfo, curGroupQuota, curDealSeq);
            // 更新batch和loop信息
            batchInfo.remSeqCnt = 0;
            basicBlockInfo.dealTcNum += batchInfo.tcNum;
            basicBlockInfo.compressedTcNum += batchInfo.compressedTcNum;
            batchInfo.bIdx++;
            SkipInvalidBatch(batchInfo);
        }
    }
    uint32_t totalDataSize = constInfo.mGroupNum * constInfo.mBaseSize - quota;
    basicBlockInfo.windowSeqCnt = totalDataSize;
    // 2. 当前组的起始偏移
    uint32_t currentGroupStart = constInfo.mCurGroupIdx * constInfo.mBaseSize;

    // 3. 安全判断
    if (currentGroupStart >= totalDataSize) {
        // 超出尾块
        basicBlockInfo.dealSeqCnt = 0;
    } else {
        // 还在有效范围内，计算剩余量
        uint32_t remaining = totalDataSize - currentGroupStart;
        basicBlockInfo.dealSeqCnt = (remaining < constInfo.mBaseSize) ? remaining : constInfo.mBaseSize;
    }
    return basicBlockInfo;
}

// 二分定位 T 轴行 tIdx 所在 batch；bIdxLow 为下界并写回（T 轴行单调递增，轮间可复用）
template <typename COMP, bool IS_FULL_LOAD>
__aicore__ inline uint32_t CompressorKernel<COMP, IS_FULL_LOAD>::GetBatchByTIdx(uint64_t tIdx, uint32_t& bIdxLow)
{
    if constexpr (COMP::xLayout == X_LAYOUT::BSH) {
        bIdxLow = static_cast<uint32_t>(tIdx / constInfo.sSize);
        return bIdxLow;
    }
    uint32_t bIdxHigh = constInfo.batchSize;
    while (bIdxLow < bIdxHigh) {
        uint32_t bIdxMiddle = bIdxLow + ((bIdxHigh - bIdxLow) >> 1);
        if (static_cast<uint64_t>(tools_.GetTIdxByBatch(bIdxMiddle)) <= tIdx) {
            bIdxLow = bIdxMiddle + 1;
        } else {
            bIdxHigh = bIdxMiddle;
        }
    }
    bIdxLow = bIdxLow - 1;
    return bIdxLow;
}

// 本轮实际消费行数：末尾对齐到所在 batch 的压缩窗口分界。
// NORMAL 模板 vec 按 batch 分核（BSH 且 s<=4）时改为对齐到 batch 起点：一个 batch 不能被切到两轮
// （会影响 vec 的 batch 份额与 workspace 行偏移），但核组之间可以切 batch（vec 等所有 cube 做完才
// 启动，对核组划分透明），所以只有每轮最后一组的尾部（= 轮次末尾）受此影响。
// 小 S 的 AIV 也按相同 shape 公式计算；其他场景与 SkipOneLoop 保持一致。
template <typename COMP, bool IS_FULL_LOAD>
__aicore__ inline bool CompressorKernel<COMP, IS_FULL_LOAD>::IsVecSplitByBatch() const
{
    if constexpr (IS_FULL_LOAD) {
        return false;
    }
    return COMP::xLayout == X_LAYOUT::BSH && constInfo.sSize > 0 && constInfo.sSize <= VEC_BATCH_SPLIT_MAX_SEQ_SIZE;
}

template <typename COMP, bool IS_FULL_LOAD>
__aicore__ inline uint32_t CompressorKernel<COMP, IS_FULL_LOAD>::CalcTotalDataSize(uint64_t loopStartTIdx,
                                                                                   uint32_t& bIdxLow)
{
    const uint32_t quota = constInfo.mGroupNum * constInfo.mBaseSize;
    if (IsVecSplitByBatch()) {
        // BSH 小 S：轮次只由 shape 决定，AIC/AIV 独立计算，不读取 startPos。
        const uint32_t batchCapacity = quota / constInfo.sSize;
        const uint32_t startBatch = static_cast<uint32_t>(loopStartTIdx / constInfo.sSize);
        // startBatch < batchSize 由 GetLoopTimesByTIdx() 与本函数步长同源保证（轮次 =
        // ceil(batchSize/batchCapacity)，每轮最多推进 batchCapacity 个 batch）；这里仍显式钳位，
        // 避免任一处步长/轮次公式变动后 32 位无符号回绕成超大值。
        const uint32_t remainBatch = startBatch < constInfo.batchSize ? constInfo.batchSize - startBatch : 0U;
        return min(batchCapacity, remainBatch) * constInfo.sSize;
    }
    uint64_t tIdxEnd = loopStartTIdx + quota;
    uint64_t totalTIdx = static_cast<uint64_t>(constInfo.tokenSize);
    if (tIdxEnd >= totalTIdx) {
        return static_cast<uint32_t>(totalTIdx - loopStartTIdx);
    }
    uint32_t bIdx = GetBatchByTIdx(tIdxEnd, bIdxLow);
    uint64_t batchStartTIdx = static_cast<uint64_t>(tools_.GetTIdxByBatch(bIdx));
    uint32_t remQuota =
        quota - static_cast<uint32_t>(batchStartTIdx > loopStartTIdx ? (batchStartTIdx - loopStartTIdx) : 0U);
    if (remQuota <= constInfo.cmpRatio) {
        // 不足以跨过一个压缩窗口，本轮止于该 batch 起点
        return quota - remQuota;
    }
    uint32_t delta = static_cast<uint32_t>(
        (static_cast<uint64_t>(tools_.GetStartPos(bIdx)) + (tIdxEnd - batchStartTIdx)) % constInfo.cmpRatio);
    return quota - delta;
}

template <typename COMP, bool IS_FULL_LOAD>
__aicore__ inline void CompressorKernel<COMP, IS_FULL_LOAD>::CalcCubeParamsByTIdx(RunInfo& info,
                                                                                  uint64_t& loopStartTIdx,
                                                                                  uint32_t& bIdxLow)
{
    uint32_t bIdxLowOfLoopStart = bIdxLow;
    uint32_t totalDataSize = CalcTotalDataSize(loopStartTIdx, bIdxLow);
    info.cubeDbIdx = (cubeLoop++ & (constInfo.dbWorkspaceRatio - 1));
    info.kStartIdx = kStartIdx_;
    info.dealKSize = dealKSize_;
    info.hStart = hStart_;
    uint32_t groupStart = constInfo.mBaseSize * constInfo.mCurGroupIdx;
    if (groupStart >= totalDataSize) {
        info.bStart = constInfo.batchSize; // 本核组本轮无数据，置到 batchSize 让 IsNeedExcuteC1 判 false
        info.sStart = 0;
        info.dealSeqCnt = 0;
    } else {
        info.dealSeqCnt = min(totalDataSize - groupStart, constInfo.mBaseSize);
        uint64_t groupStartTIdx = loopStartTIdx + groupStart;
        uint32_t bIdx = GetBatchByTIdx(groupStartTIdx, bIdxLowOfLoopStart);
        uint64_t batchStartTIdx = static_cast<uint64_t>(tools_.GetTIdxByBatch(bIdx));
        uint32_t sIdx = static_cast<uint32_t>(groupStartTIdx - batchStartTIdx);
        uint32_t seqCnt =
            static_cast<uint32_t>(static_cast<uint64_t>(tools_.GetTIdxByBatch(bIdx + 1)) - batchStartTIdx);
        if (sIdx >= seqCnt) { // 组起点落在 batch 末尾，跳过空 batch
            do {
                ++bIdx;
            } while (bIdx < constInfo.batchSize && tools_.GetTIdxByBatch(bIdx + 1) == tools_.GetTIdxByBatch(bIdx));
            sIdx = 0;
        }
        info.bStart = bIdx;
        info.sStart = sIdx;
    }
    loopStartTIdx += totalDataSize;
}

template <typename COMP, bool IS_FULL_LOAD>
__aicore__ inline uint32_t CompressorKernel<COMP, IS_FULL_LOAD>::GetLoopTimesByTIdx()
{
    if (IsVecSplitByBatch()) {
        return CeilDivT(constInfo.batchSize, constInfo.mGroupNum * constInfo.mBaseSize / constInfo.sSize);
    }
    uint32_t times = 0;
    uint64_t loopStartTIdx = 0;
    uint32_t bIdxLow = 0;
    uint64_t totalTIdx = static_cast<uint64_t>(constInfo.tokenSize);
    while (loopStartTIdx < totalTIdx) {
        loopStartTIdx += CalcTotalDataSize(loopStartTIdx, bIdxLow);
        ++times;
    }
    return times;
}

template <typename COMP, bool IS_FULL_LOAD>
__aicore__ inline void CompressorKernel<COMP, IS_FULL_LOAD>::CalcSplitCoreInfo()
{
    // D方向的基本块数量
    constInfo.dBasicBlockNum = constInfo.headDim / constInfo.dBaseSize;
    // 核的组数
    constInfo.coreGroupNum = max(1U, constInfo.usedCoreNum / constInfo.dBasicBlockNum);
    // 每个核处理的d方向的索引
    constInfo.dIdx = constInfo.aiCoreIdx % constInfo.dBasicBlockNum;
    // 当前组id
    constInfo.curGroupIdx = constInfo.aiCoreIdx / constInfo.dBasicBlockNum;
    if constexpr (IS_FULL_LOAD) {
        constInfo.mGroupNum = tilingData_->baseParams.mGroupNum;
        constInfo.mCurGroupIdx = constInfo.curGroupIdx / constInfo.kBaseNum;
    } else {
        constInfo.mGroupNum = tilingData_->baseParams.mGroupNum;
        constInfo.mCurGroupIdx =
            constInfo.mGroupNum == 1 ?
                0U :
                (constInfo.kBaseNum > 1 ? constInfo.curGroupIdx / constInfo.kBaseNum : constInfo.curGroupIdx);
    }

    constInfo.mm1ResSize = static_cast<uint64_t>(constInfo.mBaseSize) * constInfo.headDim * constInfo.coreGroupNum;
    constInfo.tempStateCacheSize = static_cast<uint64_t>(constInfo.mBaseSize) * constInfo.headDim * constInfo.nSize;
}

template <typename COMP, bool IS_FULL_LOAD>
__aicore__ inline void CompressorKernel<COMP, IS_FULL_LOAD>::InitWorkspace(__gm__ uint8_t* workspace)
{
    uint32_t coff = static_cast<uint32_t>(COMP::coff);
    constInfo.mm1KvResSize =
        static_cast<uint64_t>(constInfo.mGroupNum) * constInfo.mBaseSize * constInfo.headDim * coff;
    constInfo.mm1ScoreResSize =
        static_cast<uint64_t>(constInfo.mGroupNum) * constInfo.mBaseSize * constInfo.headDim * coff;
    constInfo.dbSize = static_cast<uint64_t>(constInfo.coreGroupNum) * constInfo.mBaseSize * constInfo.headDim * coff;
    if constexpr (IS_FULL_LOAD) {
        constInfo.mRowBase = constInfo.mStart;
    } else {
        constInfo.mRowBase = constInfo.mCurGroupIdx * constInfo.mBaseSize;
    }

    uint64_t offset = 0;
    uint64_t mm1KvResStartOffset = offset;
    uint32_t kIdx = constInfo.curGroupIdx % constInfo.kBaseNum;
    // mm1KvResGm
    mm1KvResGm.SetGlobalBuffer(
        (__gm__ MM1_OUT_T*)(workspace + offset +
                            static_cast<uint64_t>(kIdx) * constInfo.mm1KvResSize * sizeof(MM1_OUT_T)));
    offset += static_cast<uint64_t>(constInfo.dbWorkspaceRatio) * constInfo.dbSize * sizeof(MM1_OUT_T);

    uint64_t mm1ScoreResStartOffset = offset;
    // mm1ScoreResGm
    mm1ScoreResGm.SetGlobalBuffer(
        (__gm__ MM1_OUT_T*)(workspace + offset +
                            static_cast<uint64_t>(kIdx) * constInfo.mm1ScoreResSize * sizeof(MM1_OUT_T)));
    offset += static_cast<uint64_t>(constInfo.dbWorkspaceRatio) * constInfo.dbSize * sizeof(MM1_OUT_T);

    vec1InputKvGm_.SetGlobalBuffer((__gm__ MM1_OUT_T*)(workspace + mm1KvResStartOffset));

    vec1InputScoreGm_.SetGlobalBuffer((__gm__ MM1_OUT_T*)(workspace + mm1ScoreResStartOffset));

    vec1KvCacheGm.SetGlobalBuffer((__gm__ MM1_OUT_T*)(workspace + offset));
    offset += static_cast<uint64_t>(constInfo.dbWorkspaceRatio) * constInfo.vec1TailCacheSize * sizeof(MM1_OUT_T);

    vec1ScoreCacheGm.SetGlobalBuffer((__gm__ MM1_OUT_T*)(workspace + offset));
    offset += static_cast<uint64_t>(constInfo.dbWorkspaceRatio) * constInfo.vec1TailCacheSize * sizeof(MM1_OUT_T);

    // ring 模式 state 写暂存区：映射到 host 预留的 tempStateCacheSize 区（原 vec1 输出/vec2 输入预留区），
    // 所有 AIV 共享；nSize=2、dbWorkspaceRatio=2，预留行宽 4*D，足够容纳 2*coff*D（coff<=2）。
    tempStateCacheGm.SetGlobalBuffer((__gm__ MM1_OUT_T*)(workspace + offset));
}

template <typename COMP, bool IS_FULL_LOAD>
__aicore__ inline void CompressorKernel<COMP, IS_FULL_LOAD>::ComputeMm1(const RunInfo& info, bool isNeedExcute)
{
    CrossCoreWaitFlag<SYNC_MODE2, PIPE_FIX>(SYNC_V1_C1_FLAG + info.cubeDbIdx);
    if (isNeedExcute) {
        if (constInfo.usedCoreNum < constInfo.dBasicBlockNum) {
            for (uint32_t dIdx = constInfo.aiCoreIdx; dIdx < constInfo.dBasicBlockNum; dIdx += constInfo.usedCoreNum) {
                blockCube_.SetDIdx(dIdx);
                blockCube_.ComputeMm1(info);
            }
        } else {
            blockCube_.ComputeMm1(info);
        }
    }
    CrossCoreSetFlag<SYNC_MODE0, PIPE_FIX>(SYNC_C1_FLAG);
    CrossCoreWaitFlag<SYNC_MODE0, PIPE_FIX>(SYNC_C1_FLAG);
    CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(SYNC_C1_V1_FLAG + info.cubeDbIdx);
}

template <typename COMP, bool IS_FULL_LOAD>
__aicore__ inline void CompressorKernel<COMP, IS_FULL_LOAD>::ComputeVec1(const Vec1RunInfo& info)
{
    CrossCoreWaitFlag<SYNC_MODE2, PIPE_MTE2>(SYNC_C1_V1_FLAG + info.c1v1DbIdx);
    CrossCoreWaitFlag<SYNC_MODE0, PIPE_MTE2>(SYNC_V1_FLAG2 + info.c1v1DbIdx);
    if constexpr (IS_FULL_LOAD) {
        blockVec_.ComputeVec1(info.c1v1DbIdx);
    } else {
        blockVec_.ComputeVec1(info);
    }
    CrossCoreSetFlag<SYNC_MODE0, PIPE_MTE2>(SYNC_V1_FLAG);
    CrossCoreWaitFlag<SYNC_MODE0, PIPE_MTE2>(SYNC_V1_FLAG);
    CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE2>(SYNC_V1_C1_FLAG + info.c1v1DbIdx);
    CrossCoreSetFlag<SYNC_MODE0, PIPE_MTE3>(SYNC_V1_FLAG2 + (info.c1v1DbIdx + 1) % constInfo.dbWorkspaceRatio);
}

template <typename COMP, bool IS_FULL_LOAD>
__aicore__ inline void CompressorKernel<COMP, IS_FULL_LOAD>::AllocEventID()
{
    if ASCEND_IS_AIC {
        blockCube_.AllocEventID(pipe_);
    } else {
        blockVec_.AllocEventID();
        for (int i = 0; i < constInfo.dbWorkspaceRatio; ++i) {
            CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE2>(SYNC_V1_C1_FLAG + i);
        }
        CrossCoreSetFlag<SYNC_MODE0, PIPE_MTE3>(SYNC_V1_FLAG2);
    }
}

template <typename COMP, bool IS_FULL_LOAD>
__aicore__ inline void CompressorKernel<COMP, IS_FULL_LOAD>::FreeEventID()
{
    if ASCEND_IS_AIC {
        for (int i = 0; i < constInfo.dbWorkspaceRatio; ++i) {
            CrossCoreWaitFlag<SYNC_MODE2, PIPE_FIX>(SYNC_V1_C1_FLAG + i);
        }
        blockCube_.FreeEventID(pipe_);
    } else {
        CrossCoreWaitFlag<SYNC_MODE0, PIPE_MTE2>(SYNC_V1_FLAG2 + loopTimes % constInfo.dbWorkspaceRatio);
        blockVec_.FreeEventID();
    }
}

template <typename COMP, bool IS_FULL_LOAD>
__aicore__ inline bool CompressorKernel<COMP, IS_FULL_LOAD>::IsNeedExcuteC1(RunInfo info)
{
    // B超出范围则cube不执行
    return info.bStart < constInfo.batchSize && constInfo.curGroupIdx < constInfo.mGroupNum * constInfo.kBaseNum;
}

template <typename COMP, bool IS_FULL_LOAD>
__aicore__ inline void CompressorKernel<COMP, IS_FULL_LOAD>::CalcC1V1Params(RunInfo& info, Vec1RunInfo& vec1Info,
                                                                            BatchInfo& batchInfo, uint32_t loopIdx)
{
    vec1Info.bStart = batchInfo.bIdx;
    vec1Info.sStart = batchInfo.sIdx;
    vec1Info.c1v1DbIdx = (vec1Loop++ & (constInfo.dbWorkspaceRatio - 1));
    BasicBlockInfo basicBlockInfo = SkipOneLoop(batchInfo);
    info.cubeDbIdx = (cubeLoop++ & (constInfo.dbWorkspaceRatio - 1));
    info.dealSeqCnt = basicBlockInfo.dealSeqCnt;
    info.dealTcNum = basicBlockInfo.dealTcNum;
    info.bStart = basicBlockInfo.bIdx;
    info.sStart = basicBlockInfo.sIdx;
    info.kStartIdx = kStartIdx_;
    info.dealKSize = dealKSize_;
    info.hStart = hStart_;
    vec1Info.dealTcNum = basicBlockInfo.dealTcNum;
    vec1Info.dealScSize = basicBlockInfo.compressedTcNum;
    vec1Info.windowSeqCnt = basicBlockInfo.windowSeqCnt;
}

template <typename COMP, bool IS_FULL_LOAD>
__aicore__ inline void CompressorKernel<COMP, IS_FULL_LOAD>::CalcCubeParams(RunInfo& info)
{
    info.cubeDbIdx = (cubeLoop++ & (constInfo.dbWorkspaceRatio - 1));
    info.dealSeqCnt = constInfo.mEnd - constInfo.mStart;
}

template <typename COMP, bool IS_FULL_LOAD>
__aicore__ inline void CompressorKernel<COMP, IS_FULL_LOAD>::ProcessNormalLoop()
{
    if ASCEND_IS_AIC {
        RunInfo info{};
        uint64_t loopStartTIdx = 0;
        uint32_t bIdxLow = 0;
        for (uint32_t i = 0; i < loopTimes; ++i) {
            CalcCubeParamsByTIdx(info, loopStartTIdx, bIdxLow);
            ComputeMm1(info, IsNeedExcuteC1(info));
        }
    } else {
        BatchInfo batchInfo{};
        RunInfo info{};
        Vec1RunInfo vec1Info{};
        if (!IsVecSplitByBatch()) {
            SkipInvalidBatch(batchInfo);
        }
        for (uint32_t i = 0; i < loopTimes; ++i) {
            if (IsVecSplitByBatch()) {
                // 与 AIC 使用同一 shape 公式；各 AIV 仅在分到的 batch 内读取 sp/seqUsed。
                const uint32_t batchCapacity = constInfo.mGroupNum * constInfo.mBaseSize / constInfo.sSize;
                vec1Info.bStart = i * batchCapacity;
                vec1Info.sStart = 0;
                vec1Info.c1v1DbIdx = (vec1Loop++ & (constInfo.dbWorkspaceRatio - 1));
                vec1Info.windowSeqCnt = min(batchCapacity, constInfo.batchSize - vec1Info.bStart) * constInfo.sSize;
                // 同槽判定/暂存落盘需要按 V1 迭代器遍历本轮，补上本轮 TC 预算。
                uint32_t dealBEnd = min(vec1Info.bStart + batchCapacity, constInfo.batchSize);
                uint32_t dealTcNum = 0;
                for (uint32_t bIdx = vec1Info.bStart; bIdx < dealBEnd; ++bIdx) {
                    uint64_t sp = tools_.GetStartPos(bIdx);
                    dealTcNum += static_cast<uint32_t>(
                        CeilDivT(sp + tools_.GetSeqLength(bIdx), static_cast<uint64_t>(constInfo.cmpRatio)) -
                        sp / constInfo.cmpRatio);
                }
                vec1Info.dealTcNum = dealTcNum;
            } else {
                CalcC1V1Params(info, vec1Info, batchInfo, i);
            }
            // 本轮若同时存在同槽 batch 的读片与写片，则本轮 state 写先落 workspace，
            // 等本轮 vec 全流程走完、全 vec 同步后再搬回 state_cache
            bool needTempStateCache = NeedTempStateCache(vec1Info);
            if (needTempStateCache) {
                blockVec_.SetTempStateCacheRound(true, vec1Info);
            }
            ComputeVec1(vec1Info);
            if (needTempStateCache) {
                // ComputeVec1 已全 AIV 同步历史读。MODE0 同步暂存写，并阻塞其消费者 MTE2，
                // MODE2 仅用于 AIC/AIV 通信，不能在 AIV 侧自发自等。
                CrossCoreSetFlag<SYNC_MODE0, PIPE_MTE3>(SYNC_V1_STATE_READY_FLAG);
                CrossCoreWaitFlag<SYNC_MODE0, PIPE_MTE2>(SYNC_V1_STATE_READY_FLAG);
                blockVec_.FlushTempStateCache();
                // 所有核完成落盘后才允许下一轮读缓存及复用同一暂存区。
                CrossCoreSetFlag<SYNC_MODE0, PIPE_MTE3>(SYNC_V1_STATE_DONE_FLAG);
                CrossCoreWaitFlag<SYNC_MODE0, PIPE_MTE2>(SYNC_V1_STATE_DONE_FLAG);
            }
        }
    }
}

template <typename COMP, bool IS_FULL_LOAD>
__aicore__ inline void CompressorKernel<COMP, IS_FULL_LOAD>::ProcessFullLoadLoop()
{
    RunInfo extraInfo[1];
    RunInfo& extraInfo0 = extraInfo[0];
    if ASCEND_IS_AIC {
        CalcCubeParams(extraInfo0);
        ComputeMm1(extraInfo0);
    } else {
        ComputeVec1(Vec1RunInfo{});
    }
}

template <typename COMP, bool IS_FULL_LOAD>
__aicore__ inline void CompressorKernel<COMP, IS_FULL_LOAD>::Process()
{
    // 所有batch的有效序列都为0时, 直接退出
    if (constInfo.batchSize == 0) {
        return;
    }
    AllocEventID();
    if constexpr (IS_FULL_LOAD) {
        ProcessFullLoadLoop();
    } else {
        ProcessNormalLoop();
    }
    FreeEventID();
}

} // namespace Compressor

#endif // COMPRESSOR_KERNEL_H
