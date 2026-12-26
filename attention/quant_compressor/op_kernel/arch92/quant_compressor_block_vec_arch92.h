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
 * \file quant_compressor_block_vec.h
 * \brief 量化 Compressor Vec 基类 —— 参照非量化版本 compressor_block_vec.h 抽取。
 *        包含 NORMAL / FULL_LOAD 两变体共享的公共方法与成员。
 *        派生类：QuantCompressorBlockVectorNormal, QuantCompressorBlockVectorFullLoad
 */

#ifndef QUANT_COMPRESSOR_BLOCK_VEC_H
#define QUANT_COMPRESSOR_BLOCK_VEC_H

#include "quant_compressor_comm_arch92.h"
#include "quant_compressor_tools_arch92.h"
#include "vf/vf_softmax_quant_compressor_arch92.h"
#include "vf/vf_add_quant_compressor_arch92.h"
#include "vf/vf_mul_quant_compressor_arch92.h"
#include "vf/vf_dequant_quant_compressor_arch92.h"
#include <limits>
#include <cstddef>

using namespace AscendC;

namespace QuantCompressor {
using AscendC::CrossCoreSetFlag;
using AscendC::CrossCoreWaitFlag;

// ===================== 静态 tensor（UB）视图 + 持久化异步事件 =====================
// vec 侧 368K 固定布局：mm1Res64 / stage0+1 32x2 / outStage32 / descale16 / tmp1+2 64x2 / ape64
inline constexpr uint32_t QC_UB_MM1_RES_BYTES = BUFFER_SIZE_BYTE_64K;
inline constexpr uint32_t QC_UB_STAGE_BYTES = BUFFER_SIZE_BYTE_32K;
inline constexpr uint32_t QC_UB_OUT_STAGE_BYTES = BUFFER_SIZE_BYTE_32K;
inline constexpr uint32_t QC_UB_DESCALE_BYTES = BUFFER_SIZE_BYTE_8K;
inline constexpr uint32_t QC_UB_TMP_BYTES = BUFFER_SIZE_BYTE_64K;
inline constexpr uint32_t QC_UB_APE_BYTES = BUFFER_SIZE_BYTE_64K;

struct QuantCompressorVecUbView {
    uint8_t mm1Res[QC_UB_MM1_RES_BYTES];
    uint8_t stage0[QC_UB_STAGE_BYTES];
    uint8_t stage1[QC_UB_STAGE_BYTES];
    uint8_t outStage[QC_UB_OUT_STAGE_BYTES];
    uint8_t descale[2U * QC_UB_DESCALE_BYTES];
    uint8_t tmp1[QC_UB_TMP_BYTES];
    uint8_t tmp2[QC_UB_TMP_BYTES];
    uint8_t ape[QC_UB_APE_BYTES];
};

template <typename COMP>
class QuantCompressorBlockVector {
public:
    static constexpr bool X_DTYPE = COMP::xDtype == X_DTYPE::HIFP8;
    static constexpr uint64_t BLOCK_VEC_BASE_BUFFER_SIZE = 32 * 1024; // 32k
    static constexpr uint32_t DATABLOCK_BYTES = 32;
    static constexpr float FLOAT_ZERO = 0;
    static constexpr float SOFTMAX_MIN_NUM = -std::numeric_limits<float>::infinity();
    // =================================类型定义区=================================
    // 中间计算数据类型为float，高精度模式
    using T = float;
    using O_T = bfloat16_t;

    __aicore__ inline QuantCompressorBlockVector(){};
    // =================================设置参数=================================
    __aicore__ inline void InitParams(const ConstInfo& constInfo, const QuantCompressorTools<COMP>& tools,
                                      const uint32_t& cvRatio);
    __aicore__ inline void Init(__gm__ uint8_t* x, __gm__ uint8_t* wKv, __gm__ uint8_t* wGate,
                                __gm__ uint8_t* stateCache, __gm__ uint8_t* ape, __gm__ uint8_t* xDescale,
                                __gm__ uint8_t* wKvDescale, __gm__ uint8_t* wGateDescale,
                                __gm__ uint8_t* stateBlockTable, __gm__ uint8_t* cuSeqlens, __gm__ uint8_t* seqUsed,
                                __gm__ uint8_t* startPos, __gm__ uint8_t* cmpKvOut);
    // =================================资源管理=================================
    __aicore__ inline void InitStaticTensors();
    __aicore__ inline void AllocEventID();
    __aicore__ inline void FreeEventID();
    __aicore__ inline void InitVecSync();
    __aicore__ inline void ReleaseVecSync();
    // =================================执行计算=================================
    __aicore__ inline void InitVec1GlobalTensor(GlobalTensor<T> kvMm1ResGm, GlobalTensor<T> scoreMm1ResGm,
                                                GlobalTensor<T> kvCacheTcGm, GlobalTensor<T> scoreCacheTcGm);

protected:
    GlobalTensor<T> scoreMm1ResGm_;
    GlobalTensor<T> kvMm1ResGm_;
    GlobalTensor<T> kvCacheTcGm_;
    GlobalTensor<T> scoreCacheTcGm_;

protected:
    // ================================公共工具方法====================================
    __aicore__ inline uint32_t GetSeqUsed(uint32_t bIdx);
    __aicore__ inline uint32_t GetStartPos(uint32_t bIdx);
    __aicore__ inline uint32_t GetSeqLength(uint32_t bIdx);
    template <typename U>
    __aicore__ inline U DivCmpRatio(U x) const;
    template <typename U>
    __aicore__ inline U CeilDivCmpRatio(U x) const;
    __aicore__ inline LoopInfo GetLoopInfo(const Vec1SplitInfo& splitInfo);
    template <typename DST_T, typename SRC_T, typename O_T>
    __aicore__ inline void DataCopyAlign(const DST_T& dst, const SRC_T& src, uint32_t copyRowCount,
                                         uint32_t copyColCount, uint32_t srcSingleRowCount, uint32_t dstSingleRowCount);
    template <typename O_T>
    __aicore__ inline void DataCopyAlignUbToUb(const LocalTensor<O_T>& dstLocal, const LocalTensor<O_T>& srcLocal,
                                               uint32_t copyRowCount, uint32_t copyColCount, uint32_t srcSingleRowCount,
                                               uint32_t dstSingleRowCount);
    template <typename O_T>
    __aicore__ inline void DataCopyAlignGmToUb(const LocalTensor<O_T>& dstLocal, const GlobalTensor<O_T>& srcGm,
                                               uint32_t copyRowCount, uint32_t copyColCount, uint32_t srcSingleRowCount,
                                               uint32_t dstSingleRowCount);
    template <typename O_T>
    __aicore__ inline void DataCopyAlignUbToGm(const GlobalTensor<O_T>& dstGm, const LocalTensor<O_T>& srcLocal,
                                               uint32_t copyRowCount, uint32_t copyColCount, uint32_t srcSingleRowCount,
                                               uint32_t dstSingleRowCount);
    template <typename O_T>
    __aicore__ inline void DataCopyWithOutputQue(const GlobalTensor<O_T>& dstGm, const LocalTensor<O_T>& srcLocal,
                                                 uint32_t copyRowCount, uint32_t copyColCount,
                                                 uint32_t srcSingleRowCount, uint32_t dstSingleRowCount);
    template <typename O_T>
    __aicore__ inline void DataCopyWithInputQue(const LocalTensor<O_T>& dstLocal, const GlobalTensor<O_T>& srcGm,
                                                uint32_t copyRowCount, uint32_t copyColCount,
                                                uint32_t srcSingleRowCount, uint32_t dstSingleRowCount);
    template <typename O_T>
    __aicore__ inline void AddMultiDataToUb(const LocalTensor<O_T>& dstLocal, const GlobalTensor<O_T>& srcGm,
                                            uint32_t dealRowCount, uint32_t dealColCount, uint32_t srcSingleRowCount,
                                            uint32_t dstSingleRowCount, uint32_t repeatTimes, uint64_t offset);
    template <bool IS_SINGLE, bool NEED_BARRIER = true>
    __aicore__ inline void Dequant(const LocalTensor<T>& dstLocal, const LocalTensor<T>& srcLocal,
                                   const LocalTensor<float>& descale, uint32_t row, uint32_t col, uint32_t actualCol);
    __aicore__ inline void LoadDescale();
    // ================================状态管理====================================
    template <bool IS_SCORE>
    __aicore__ inline void DuplicateFirstBlock(const LocalTensor<T>& dstLocal, uint32_t duplicateRowCount,
                                               uint32_t duplicateColCount, uint32_t singleRowCount);
    template <bool IS_SCORE, bool NEED_BARRIER = true>
    __aicore__ inline void LoadFromWorkSpace(const LocalTensor<T>& dstLocal, const GlobalTensor<T>& cacheTcGm,
                                             const GlobalTensor<T>& srcGm, const LocalTensor<T>& srcLocal,
                                             const Vec1SliceInfo& sliceInfo, const LoopInfo& loopInfo,
                                             uint32_t dStartIdx, uint32_t globalSeqIdx, uint32_t dDealSize);
    __aicore__ inline void SaveToWorkSpace(const LocalTensor<T>& srcLocal, const GlobalTensor<T>& cacheTcGm,
                                           const Vec1SliceInfo& sliceInfo, const LoopInfo& loopInfo, uint32_t dStartIdx,
                                           uint32_t dDealSize);
    __aicore__ inline void FromWokrSpaceToUb(const LocalTensor<T>& dstLocal, const GlobalTensor<T>& srcGm,
                                             uint32_t preDealSeqCnt, uint32_t dealSeqCnt, uint32_t dStartIdx,
                                             uint32_t dDealSize);
    template <bool IS_READ>
    __aicore__ inline void AccessCacheState(const LocalTensor<T>& local, const GlobalTensor<T>& state,
                                            const GlobalTensor<int32_t>& blockTableGm, uint32_t batchIdx,
                                            uint32_t startSeqIdx, uint32_t endSeqIdx, uint32_t dStartIdx,
                                            uint32_t dDealSize, uint32_t stateIdx);
    template <bool IS_READ>
    __aicore__ inline void AccessCacheStateLinear(const LocalTensor<T>& local, const GlobalTensor<T>& state,
                                                  const GlobalTensor<int32_t>& blockTableGm, uint32_t batchIdx,
                                                  uint32_t startSeqIdx, uint32_t endSeqIdx, uint32_t dStartIdx,
                                                  uint32_t dDealSize, uint32_t stateIdx);
    template <bool IS_READ>
    __aicore__ inline void AccessCacheStateRing(const LocalTensor<T>& local, const GlobalTensor<T>& state,
                                                const GlobalTensor<int32_t>& blockTableGm, uint32_t batchIdx,
                                                uint32_t startSeqIdx, uint32_t endSeqIdx, uint32_t dStartIdx,
                                                uint32_t dDealSize, uint32_t stateIdx);
    __aicore__ inline void SaveState(const LocalTensor<T>& srcLocal, const GlobalTensor<T>& stateGm,
                                     const GlobalTensor<int32_t>& blockTableGm, const Vec1SliceInfo& sliceInfo,
                                     uint32_t dStartIdx, uint32_t dDealSize, uint32_t dBaseSize, uint32_t stateIdx);
    template <bool IS_SCORE>
    __aicore__ inline void ReadState(const LocalTensor<T>& srcLocal, const GlobalTensor<T>& stateGm,
                                     const GlobalTensor<int32_t>& blockTableGm, const Vec1SliceInfo& sliceInfo,
                                     uint32_t dStartIdx, uint32_t dDealSize, uint32_t stateIdx);
    // ================================计算操作====================================
    __aicore__ inline void PadAlign(const LocalTensor<T>& dstLocal, const LocalTensor<T>& srcLocal,
                                    const Vec1SliceInfo& sliceInfo, uint32_t dBaseOffset, uint32_t dDealSize,
                                    uint32_t dBaseSize);
    __aicore__ inline void SoftmaxDN(const LocalTensor<T>& scoreLocal, uint32_t tcDealSize, uint32_t dDealSize);
    __aicore__ inline void KvMulReduceScore(const LocalTensor<T>& kvLocal, const LocalTensor<T>& scoreLocal,
                                            const LocalTensor<T>& dstLocal, uint32_t tcDealSize, uint32_t dDealSize);
    __aicore__ inline void CopyOutVec1ResToOutput(const LocalTensor<T>& compressedUb, const Vec1SliceInfo& sliceInfo,
                                                  uint32_t compressTcSize, uint32_t dStartIdx, uint32_t dDealSize);
    __aicore__ inline void CalcTilingStrategy(Vec1SplitInfo& splitInfo);

    // ================================成员变量====================================
    uint32_t cmpRatio_ = 0U;
    uint32_t coff_ = 0U;
    uint32_t compressedCnt_ = 0;
    float xDescale_ = 0;
    bool isExistSeqUsed_ = false;
    bool isExistStartPos_ = false;
    uint32_t cvRatio_ = 2U;
    QuantCompressorTools<COMP> tools_;
    ConstInfo constInfo_ = {};
    GlobalTensor<int32_t> startPosGm_;
    GlobalTensor<int32_t> cuSeqlensGm_;
    GlobalTensor<int32_t> sequsedGm_;
    GlobalTensor<int32_t> stateBlockTableGm_;
    GlobalTensor<T> stateCacheGm_;
    GlobalTensor<T> apeGm_;
    GlobalTensor<T> xDescaleGm_;
    GlobalTensor<T> wKvDescaleGm_;
    GlobalTensor<T> wGateDescaleGm_;
    GlobalTensor<O_T> cmpKvOutGm_;

    // ================================Local Buffer区====================================
    LocalTensor<T> apeUb;
    LocalTensor<T> apeInUb;
    LocalTensor<T> xWKvDescaleUb;
    LocalTensor<T> xWGateDescaleUb;
    LocalTensor<T> mm1ResUb;
    LocalTensor<T> stageUb[2];
    LocalTensor<T> outStageUb;
    LocalTensor<T> tmp1Ub;
    LocalTensor<T> tmp2Ub;
    TEventID mm1VToMte2Id_ = 0U;
    TEventID mm1Mte2ToVId_ = 0U;
    TEventID descReadyId_ = 0U;
    TEventID outReadyId_ = 0U;
    TEventID outFreeId_ = 0U;
    TEventID stageVToMte2Id_[2] = {0U, 0U};
    TEventID stageMte2ToVId_[2] = {0U, 0U};
    TEventID apeVToMte2Id_ = 0U;
    TEventID apeMte2ToVId_ = 0U;
    bool vecSyncInited_ = false;
};

template <typename COMP>
__aicore__ inline void QuantCompressorBlockVector<COMP>::InitStaticTensors()
{
    mm1ResUb = LocalTensor<uint8_t>(TPosition::VECIN, offsetof(QuantCompressorVecUbView, mm1Res), QC_UB_MM1_RES_BYTES)
                   .template ReinterpretCast<T>();
    stageUb[0] = LocalTensor<uint8_t>(TPosition::VECIN, offsetof(QuantCompressorVecUbView, stage0), QC_UB_STAGE_BYTES)
                     .template ReinterpretCast<T>();
    stageUb[1] = LocalTensor<uint8_t>(TPosition::VECIN, offsetof(QuantCompressorVecUbView, stage1), QC_UB_STAGE_BYTES)
                     .template ReinterpretCast<T>();
    outStageUb =
        LocalTensor<uint8_t>(TPosition::VECOUT, offsetof(QuantCompressorVecUbView, outStage), QC_UB_OUT_STAGE_BYTES)
            .template ReinterpretCast<T>();
    LocalTensor<uint8_t> descaleUb =
        LocalTensor<uint8_t>(TPosition::VECCALC, offsetof(QuantCompressorVecUbView, descale), 2U * QC_UB_DESCALE_BYTES);
    xWKvDescaleUb = descaleUb.template ReinterpretCast<T>();
    xWGateDescaleUb = descaleUb[QC_UB_DESCALE_BYTES].template ReinterpretCast<T>();
    tmp1Ub = LocalTensor<uint8_t>(TPosition::VECCALC, offsetof(QuantCompressorVecUbView, tmp1), QC_UB_TMP_BYTES)
                 .template ReinterpretCast<T>();
    tmp2Ub = LocalTensor<uint8_t>(TPosition::VECCALC, offsetof(QuantCompressorVecUbView, tmp2), QC_UB_TMP_BYTES)
                 .template ReinterpretCast<T>();
    apeUb = LocalTensor<uint8_t>(TPosition::VECCALC, offsetof(QuantCompressorVecUbView, ape), QC_UB_APE_BYTES)
                .template ReinterpretCast<T>();
    apeInUb = apeUb[BUFFER_SIZE_BYTE_32K / sizeof(T)];
}

// =================================Init=================================
template <typename COMP>
__aicore__ inline void QuantCompressorBlockVector<COMP>::InitParams(const ConstInfo& constInfo,
                                                                    const QuantCompressorTools<COMP>& tools,
                                                                    const uint32_t& cvRatio)
{
    constInfo_ = constInfo;
    tools_ = tools;
    coff_ = static_cast<uint32_t>(COMP::coff);
    cmpRatio_ = constInfo.cmpRatio;
    cvRatio_ = cvRatio;
}

template <typename COMP>
__aicore__ inline void QuantCompressorBlockVector<COMP>::Init(
    __gm__ uint8_t* x, __gm__ uint8_t* wKv, __gm__ uint8_t* wGate, __gm__ uint8_t* stateCache, __gm__ uint8_t* ape,
    __gm__ uint8_t* xDescale, __gm__ uint8_t* wKvDescale, __gm__ uint8_t* wGateDescale, __gm__ uint8_t* stateBlockTable,
    __gm__ uint8_t* cuSeqlens, __gm__ uint8_t* seqUsed, __gm__ uint8_t* startPos, __gm__ uint8_t* cmpKvOut)
{
    stateBlockTableGm_.SetGlobalBuffer((__gm__ int32_t*)stateBlockTable);
    stateCacheGm_.SetGlobalBuffer((__gm__ T*)stateCache);
    apeGm_.SetGlobalBuffer((__gm__ T*)ape);
    cmpKvOutGm_.SetGlobalBuffer((__gm__ O_T*)cmpKvOut);
    isExistSeqUsed_ = (seqUsed != nullptr);
    isExistStartPos_ = (startPos != nullptr);
    if constexpr (COMP::xLayout == X_LAYOUT::TH) {
        cuSeqlensGm_.SetGlobalBuffer((__gm__ int32_t*)cuSeqlens);
    }
    if (isExistSeqUsed_) {
        sequsedGm_.SetGlobalBuffer((__gm__ int32_t*)seqUsed);
    }
    if (isExistStartPos_) {
        startPosGm_.SetGlobalBuffer((__gm__ int32_t*)startPos);
    }
    if constexpr (COMP::quantMode == QUANT_MODE::A8W8_A_HIFP8_PER_TENSOR_W_HIFP8_PER_CHANNEL) {
        xDescaleGm_.SetGlobalBuffer((__gm__ T*)xDescale);
        xDescale_ = xDescaleGm_(0);
        wKvDescaleGm_.SetGlobalBuffer((__gm__ T*)wKvDescale);
        wGateDescaleGm_.SetGlobalBuffer((__gm__ T*)wGateDescale);
    }
}

template <typename COMP>
__aicore__ inline void QuantCompressorBlockVector<COMP>::AllocEventID()
{}

template <typename COMP>
__aicore__ inline void QuantCompressorBlockVector<COMP>::FreeEventID()
{
    ReleaseVecSync();
}

template <typename COMP>
__aicore__ inline void QuantCompressorBlockVector<COMP>::InitVecSync()
{
    if (vecSyncInited_) {
        return;
    }
    TPipe* pipe = GetTPipePtr();
    mm1VToMte2Id_ = pipe->AllocEventID<HardEvent::V_MTE2>();
    mm1Mte2ToVId_ = pipe->AllocEventID<HardEvent::MTE2_V>();
    descReadyId_ = pipe->AllocEventID<HardEvent::MTE2_V>();
    outReadyId_ = pipe->AllocEventID<HardEvent::V_MTE3>();
    outFreeId_ = pipe->AllocEventID<HardEvent::MTE3_V>();
    stageVToMte2Id_[0] = pipe->AllocEventID<HardEvent::V_MTE2>();
    stageVToMte2Id_[1] = pipe->AllocEventID<HardEvent::V_MTE2>();
    stageMte2ToVId_[0] = pipe->AllocEventID<HardEvent::MTE2_V>();
    stageMte2ToVId_[1] = pipe->AllocEventID<HardEvent::MTE2_V>();
    apeVToMte2Id_ = pipe->AllocEventID<HardEvent::V_MTE2>();
    apeMte2ToVId_ = pipe->AllocEventID<HardEvent::MTE2_V>();
    // 所有可复用 buffer 初始 free（消费完成后再置 free，不在拷贝前/后立即阻塞）
    SetFlag<HardEvent::V_MTE2>(mm1VToMte2Id_);
    SetFlag<HardEvent::V_MTE2>(stageVToMte2Id_[0]);
    SetFlag<HardEvent::V_MTE2>(stageVToMte2Id_[1]);
    SetFlag<HardEvent::V_MTE2>(apeVToMte2Id_);
    SetFlag<HardEvent::MTE3_V>(outFreeId_);
    vecSyncInited_ = true;
}

template <typename COMP>
__aicore__ inline void QuantCompressorBlockVector<COMP>::ReleaseVecSync()
{
    if (!vecSyncInited_) {
        return;
    }
    TPipe* pipe = GetTPipePtr();
    WaitFlag<HardEvent::V_MTE2>(mm1VToMte2Id_);
    WaitFlag<HardEvent::V_MTE2>(stageVToMte2Id_[0]);
    WaitFlag<HardEvent::V_MTE2>(stageVToMte2Id_[1]);
    WaitFlag<HardEvent::V_MTE2>(apeVToMte2Id_);
    WaitFlag<HardEvent::MTE3_V>(outFreeId_);
    pipe->ReleaseEventID<HardEvent::V_MTE2>(mm1VToMte2Id_);
    pipe->ReleaseEventID<HardEvent::MTE2_V>(mm1Mte2ToVId_);
    pipe->ReleaseEventID<HardEvent::MTE2_V>(descReadyId_);
    pipe->ReleaseEventID<HardEvent::V_MTE3>(outReadyId_);
    pipe->ReleaseEventID<HardEvent::MTE3_V>(outFreeId_);
    pipe->ReleaseEventID<HardEvent::V_MTE2>(stageVToMte2Id_[0]);
    pipe->ReleaseEventID<HardEvent::V_MTE2>(stageVToMte2Id_[1]);
    pipe->ReleaseEventID<HardEvent::MTE2_V>(stageMte2ToVId_[0]);
    pipe->ReleaseEventID<HardEvent::MTE2_V>(stageMte2ToVId_[1]);
    pipe->ReleaseEventID<HardEvent::V_MTE2>(apeVToMte2Id_);
    pipe->ReleaseEventID<HardEvent::MTE2_V>(apeMte2ToVId_);
    vecSyncInited_ = false;
}

template <typename COMP>
__aicore__ inline void QuantCompressorBlockVector<COMP>::InitVec1GlobalTensor(GlobalTensor<T> kvMm1ResGm,
                                                                              GlobalTensor<T> scoreMm1ResGm,
                                                                              GlobalTensor<T> kvCacheTcGm,
                                                                              GlobalTensor<T> scoreCacheTcGm)
{
    this->kvMm1ResGm_ = kvMm1ResGm;
    this->scoreMm1ResGm_ = scoreMm1ResGm;
    this->kvCacheTcGm_ = kvCacheTcGm;
    this->scoreCacheTcGm_ = scoreCacheTcGm;
}

// =================================GetSeq=================================
template <typename COMP>
__aicore__ inline uint32_t QuantCompressorBlockVector<COMP>::GetSeqUsed(uint32_t bIdx)
{
    if (isExistSeqUsed_) {
        return static_cast<uint32_t>(sequsedGm_.GetValue(bIdx));
    } else {
        if constexpr (COMP::xLayout == X_LAYOUT::TH) {
            return static_cast<uint32_t>(cuSeqlensGm_.GetValue(bIdx + 1) - cuSeqlensGm_.GetValue(bIdx));
        } else {
            return constInfo_.sSize;
        }
    }
}

template <typename COMP>
__aicore__ inline uint32_t QuantCompressorBlockVector<COMP>::GetStartPos(uint32_t bIdx)
{
    if (isExistStartPos_) {
        return startPosGm_.GetValue(bIdx);
    }
    return 0;
}

template <typename COMP>
__aicore__ inline uint32_t QuantCompressorBlockVector<COMP>::GetSeqLength(uint32_t bIdx)
{
    if (COMP::xLayout == X_LAYOUT::TH) {
        return cuSeqlensGm_.GetValue(bIdx + 1) - cuSeqlensGm_.GetValue(bIdx);
    } else {
        return constInfo_.sSize;
    }
}

// =================================DataCopy=================================
template <typename COMP>
template <typename U>
__aicore__ inline U QuantCompressorBlockVector<COMP>::DivCmpRatio(U x) const
{
    if (this->constInfo_.cmpRatioShift != 0U) {
        return static_cast<U>(x >> this->constInfo_.cmpRatioShift);
    }
    return static_cast<U>(x / this->cmpRatio_);
}

template <typename COMP>
template <typename U>
__aicore__ inline U QuantCompressorBlockVector<COMP>::CeilDivCmpRatio(U x) const
{
    const U mask = static_cast<U>(this->cmpRatio_ - 1U);
    if (this->constInfo_.cmpRatioShift != 0U) {
        return static_cast<U>((x + mask) >> this->constInfo_.cmpRatioShift);
    }
    return static_cast<U>((x + mask) / this->cmpRatio_);
}

template <typename COMP>
__aicore__ inline LoopInfo QuantCompressorBlockVector<COMP>::GetLoopInfo(const Vec1SplitInfo& splitInfo)
{
    LoopInfo loopInfo;
    loopInfo.groupSize = splitInfo.vec1GroupSize;
    loopInfo.groupNum = splitInfo.vec1GroupNum;
    loopInfo.coreRowIdx = GetBlockIdx() / splitInfo.vec1GroupSize;
    loopInfo.coreColIdx = GetBlockIdx() % splitInfo.vec1GroupSize;
    loopInfo.isCoreRowLast = loopInfo.coreRowIdx == splitInfo.vec1GroupNum - 1;
    loopInfo.isCoreRowFirst = loopInfo.coreRowIdx == 0;
    return loopInfo;
}

template <typename COMP>
__aicore__ inline void QuantCompressorBlockVector<COMP>::LoadDescale()
{
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(coff_ * constInfo_.headDim * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(xWKvDescaleUb, wKvDescaleGm_, copyParams, padParams);
    DataCopyPad(xWGateDescaleUb, wGateDescaleGm_, copyParams, padParams);
    SetFlag<HardEvent::MTE2_V>(descReadyId_);
    WaitFlag<HardEvent::MTE2_V>(descReadyId_);
    MulsVF(xWKvDescaleUb, xWKvDescaleUb, xDescale_, coff_, constInfo_.headDim);
    MulsVF(xWGateDescaleUb, xWGateDescaleUb, xDescale_, coff_, constInfo_.headDim);
}

template <typename COMP>
template <typename DST_T, typename SRC_T, typename O_T>
__aicore__ inline void QuantCompressorBlockVector<COMP>::DataCopyAlign(const DST_T& dst, const SRC_T& src,
                                                                       uint32_t copyRowCount, uint32_t copyColCount,
                                                                       uint32_t srcSingleRowCount,
                                                                       uint32_t dstSingleRowCount)
{
    if (copyRowCount == 0) {
        return;
    }
    DataCopyParams intriParams;
    intriParams.blockCount = copyRowCount;
    intriParams.blockLen = copyColCount / BlockElementNum<O_T>();
    intriParams.dstGap = (dstSingleRowCount - copyColCount) / BlockElementNum<O_T>();
    intriParams.srcGap = (srcSingleRowCount - copyColCount) / BlockElementNum<O_T>();
    DataCopy(dst, src, intriParams);
}

template <typename COMP>
template <typename O_T>
__aicore__ inline void QuantCompressorBlockVector<COMP>::DataCopyAlignUbToUb(
    const LocalTensor<O_T>& dstLocal, const LocalTensor<O_T>& srcLocal, uint32_t copyRowCount, uint32_t copyColCount,
    uint32_t srcSingleRowCount, uint32_t dstSingleRowCount)
{
    DataCopyAlign<LocalTensor<O_T>, LocalTensor<O_T>, O_T>(dstLocal, srcLocal, copyRowCount, copyColCount,
                                                           srcSingleRowCount, dstSingleRowCount);
}

template <typename COMP>
template <typename O_T>
__aicore__ inline void QuantCompressorBlockVector<COMP>::DataCopyAlignGmToUb(
    const LocalTensor<O_T>& dstLocal, const GlobalTensor<O_T>& srcGm, uint32_t copyRowCount, uint32_t copyColCount,
    uint32_t srcSingleRowCount, uint32_t dstSingleRowCount)
{
    DataCopyAlign<LocalTensor<O_T>, GlobalTensor<O_T>, O_T>(dstLocal, srcGm, copyRowCount, copyColCount,
                                                            srcSingleRowCount, dstSingleRowCount);
}

template <typename COMP>
template <typename O_T>
__aicore__ inline void QuantCompressorBlockVector<COMP>::DataCopyAlignUbToGm(
    const GlobalTensor<O_T>& dstGm, const LocalTensor<O_T>& srcLocal, uint32_t copyRowCount, uint32_t copyColCount,
    uint32_t srcSingleRowCount, uint32_t dstSingleRowCount)
{
    DataCopyAlign<GlobalTensor<O_T>, LocalTensor<O_T>, O_T>(dstGm, srcLocal, copyRowCount, copyColCount,
                                                            srcSingleRowCount, dstSingleRowCount);
}

template <typename COMP>
template <typename O_T>
__aicore__ inline void QuantCompressorBlockVector<COMP>::DataCopyWithOutputQue(
    const GlobalTensor<O_T>& dstGm, const LocalTensor<O_T>& srcLocal, uint32_t copyRowCount, uint32_t copyColCount,
    uint32_t srcSingleRowCount, uint32_t dstSingleRowCount)
{
    if (copyRowCount == 0) {
        return;
    }
    uint32_t singleCopyRowCount = BUFFER_SIZE_BYTE_32K / (copyColCount * sizeof(O_T));
    for (uint32_t rowCount = 0; rowCount < copyRowCount; rowCount += singleCopyRowCount) {
        LocalTensor<O_T> outputUb = this->outStageUb.template ReinterpretCast<O_T>();

        uint64_t srcOffset = static_cast<uint64_t>(rowCount) * srcSingleRowCount;
        uint64_t dstOffset = rowCount * dstSingleRowCount;
        uint32_t curCopyRowCount = min(singleCopyRowCount, copyRowCount - rowCount);

        WaitFlag<HardEvent::MTE3_V>(outFreeId_);
        DataCopyAlignUbToUb(outputUb, srcLocal[srcOffset], curCopyRowCount, copyColCount, srcSingleRowCount,
                            copyColCount);
        SetFlag<HardEvent::V_MTE3>(outReadyId_);
        WaitFlag<HardEvent::V_MTE3>(outReadyId_);

        DataCopyAlignUbToGm(dstGm[dstOffset], outputUb, curCopyRowCount, copyColCount, copyColCount, dstSingleRowCount);
        SetFlag<HardEvent::MTE3_V>(outFreeId_);
    }
}

template <typename COMP>
template <typename O_T>
__aicore__ inline void QuantCompressorBlockVector<COMP>::DataCopyWithInputQue(
    const LocalTensor<O_T>& dstLocal, const GlobalTensor<O_T>& srcGm, uint32_t copyRowCount, uint32_t copyColCount,
    uint32_t srcSingleRowCount, uint32_t dstSingleRowCount)
{
    if (copyRowCount == 0) {
        return;
    }
    uint32_t singleCopyRowCount = BUFFER_SIZE_BYTE_32K / (copyColCount * sizeof(O_T));
    for (uint32_t rowCount = 0; rowCount < copyRowCount; rowCount += singleCopyRowCount) {
        LocalTensor<O_T> inputUb = this->stageUb[0].template ReinterpretCast<O_T>();

        uint64_t srcOffset = static_cast<uint64_t>(rowCount) * srcSingleRowCount;
        uint64_t dstOffset = rowCount * dstSingleRowCount;
        uint32_t curCopyRowCount = min(singleCopyRowCount, copyRowCount - rowCount);

        WaitFlag<HardEvent::V_MTE2>(this->stageVToMte2Id_[0]);
        DataCopyAlignGmToUb(inputUb, srcGm[srcOffset], curCopyRowCount, copyColCount, srcSingleRowCount, copyColCount);
        SetFlag<HardEvent::MTE2_V>(this->stageMte2ToVId_[0]);
        WaitFlag<HardEvent::MTE2_V>(this->stageMte2ToVId_[0]);

        DataCopyAlignUbToUb(dstLocal[dstOffset], inputUb, curCopyRowCount, copyColCount, copyColCount,
                            dstSingleRowCount);
        SetFlag<HardEvent::V_MTE2>(this->stageVToMte2Id_[0]);
    }
}

template <typename COMP>
template <typename O_T>
__aicore__ inline void QuantCompressorBlockVector<COMP>::AddMultiDataToUb(
    const LocalTensor<O_T>& dstLocal, const GlobalTensor<O_T>& srcGm, uint32_t dealRowCount, uint32_t dealColCount,
    uint32_t srcSingleRowCount, uint32_t dstSingleRowCount, uint32_t repeatTimes, uint64_t offset)
{
    uint32_t cnt = dealRowCount * dstSingleRowCount;
    if (cnt == 0) {
        return;
    }
    constexpr uint32_t bufElem = BUFFER_SIZE_BYTE_32K / sizeof(O_T);
    uint32_t rowsPerSplit = bufElem / dstSingleRowCount;
    uint32_t splitNum = CeilDivT(dealRowCount, rowsPerSplit);
    for (uint32_t splitIdx = 0; splitIdx < splitNum; splitIdx++) {
        uint32_t rowStart = splitIdx * rowsPerSplit;
        uint32_t rowCnt = min(rowsPerSplit, dealRowCount - rowStart);
        uint32_t splitCnt = rowCnt * dstSingleRowCount;
        uint32_t groupSize = bufElem / splitCnt;
        uint32_t loopTimes = CeilDivT(repeatTimes, groupSize);
        uint64_t srcGmOffset = static_cast<uint64_t>(rowStart) * srcSingleRowCount;
        for (uint32_t idx = 0; idx < loopTimes; idx++) {
            uint32_t stageId = (splitIdx * loopTimes + idx) & 1U;
            uint32_t curGroupSize = min(groupSize, (repeatTimes - groupSize * idx));
            LocalTensor<O_T> splitLocal = this->stageUb[stageId].template ReinterpretCast<O_T>();
            WaitFlag<HardEvent::V_MTE2>(this->stageVToMte2Id_[stageId]);
            if (srcSingleRowCount == dstSingleRowCount && dstSingleRowCount == dealRowCount) {
                for (uint32_t groupIdx = 0; groupIdx < curGroupSize; groupIdx++) {
                    DataCopy(splitLocal[groupIdx * splitCnt], srcGm[srcGmOffset], splitCnt);
                    srcGmOffset += offset;
                }
            } else {
                for (uint32_t groupIdx = 0; groupIdx < curGroupSize; groupIdx++) {
                    DataCopyAlignGmToUb(splitLocal[groupIdx * splitCnt], srcGm[srcGmOffset], rowCnt, dealColCount,
                                        srcSingleRowCount, dstSingleRowCount);
                    srcGmOffset += offset;
                }
            }

            SetFlag<HardEvent::MTE2_V>(this->stageMte2ToVId_[stageId]);
            WaitFlag<HardEvent::MTE2_V>(this->stageMte2ToVId_[stageId]);

            PipeBarrier<PIPE_V>();
            if (idx == 0) {
                MultiAddVF<true>(dstLocal[rowStart * dstSingleRowCount], splitLocal, rowCnt, dealColCount,
                                 dstSingleRowCount, curGroupSize, splitCnt);
            } else {
                MultiAddVF<false>(dstLocal[rowStart * dstSingleRowCount], splitLocal, rowCnt, dealColCount,
                                  dstSingleRowCount, curGroupSize, splitCnt);
            }
            SetFlag<HardEvent::V_MTE2>(this->stageVToMte2Id_[stageId]);
        }
        PipeBarrier<PIPE_V>();
    }
}

// =================================Dequant=================================
template <typename COMP>
template <bool IS_SINGLE, bool NEED_BARRIER>
__aicore__ inline void QuantCompressorBlockVector<COMP>::Dequant(const LocalTensor<T>& dstLocal,
                                                                 const LocalTensor<T>& srcLocal,
                                                                 const LocalTensor<float>& descale, uint32_t row,
                                                                 uint32_t col, uint32_t actualCol)
{
    if constexpr (COMP::quantMode == QUANT_MODE::A8W8_A_HIFP8_PER_TENSOR_W_HIFP8_PER_CHANNEL) {
        if constexpr (IS_SINGLE) {
            DequantVf<COFF::DISABLE>(dstLocal, dstLocal, descale, row, col, constInfo_.headDim, actualCol);
        } else {
            DequantVf<COMP::coff>(dstLocal, dstLocal, descale, row, col, constInfo_.headDim, actualCol);
        }
        if constexpr (NEED_BARRIER) {
            PipeBarrier<PIPE_V>();
        }
    }
}

// =================================状态管理=================================
template <typename COMP>
template <bool IS_SCORE>
__aicore__ inline void QuantCompressorBlockVector<COMP>::DuplicateFirstBlock(const LocalTensor<T>& dstLocal,
                                                                             uint32_t duplicateRowCount,
                                                                             uint32_t duplicateColCount,
                                                                             uint32_t singleRowCount)
{
    for (uint32_t offset = 0; offset < duplicateColCount; offset += FP32_REPEAT_ELEMENT_NUM) {
        uint32_t curDuplicateColCount = min(duplicateColCount - offset, FP32_REPEAT_ELEMENT_NUM);
        if constexpr (IS_SCORE) {
            Duplicate(dstLocal[offset], SOFTMAX_MIN_NUM, curDuplicateColCount, duplicateRowCount, 1,
                      singleRowCount / REPEAT_STRIDE_NUM);
        } else {
            Duplicate(dstLocal[offset], FLOAT_ZERO, curDuplicateColCount, duplicateRowCount, 1,
                      singleRowCount / REPEAT_STRIDE_NUM);
        }
    }
}

template <typename COMP>
template <bool IS_SCORE, bool NEED_BARRIER>
__aicore__ inline void QuantCompressorBlockVector<COMP>::LoadFromWorkSpace(
    const LocalTensor<T>& dstLocal, const GlobalTensor<T>& cacheTcGm, const GlobalTensor<T>& srcGm,
    const LocalTensor<T>& srcLocal, const Vec1SliceInfo& sliceInfo, const LoopInfo& loopInfo, uint32_t dStartIdx,
    uint32_t globalSeqIdx, uint32_t dDealSize)
{
    if (sliceInfo.sIdx == 0) {
        return;
    }
    uint32_t dstSingleRowElemNum = dDealSize * coff_;
    uint32_t copyRowCount = min(sliceInfo.sIdx, cmpRatio_);
    uint64_t dstLocalOffset =
        (sliceInfo.compressoredScCnt * cmpRatio_ + cmpRatio_ - copyRowCount) * dstSingleRowElemNum;
    if (loopInfo.isCoreRowFirst && loopInfo.isCoreLoopFirst && sliceInfo.isFirst) { // 从cacheGm获取
        uint32_t srcSingleRowElemNum = constInfo_.headDim;
        uint64_t srcLocalOffset = dStartIdx;

        DataCopyWithInputQue(dstLocal[dstLocalOffset], cacheTcGm[srcLocalOffset], copyRowCount, dDealSize,
                             srcSingleRowElemNum, coff_ * dDealSize);
    } else if (sliceInfo.isFirst) { // 从存放MatMul结果的WorkSpace中获取
        uint32_t srcSingleRowElemNum = constInfo_.headDim * coff_;
        uint64_t srcRowBase = static_cast<uint64_t>(globalSeqIdx) + sliceInfo.dealedSeqCnt;
        srcRowBase = srcRowBase >= copyRowCount ? srcRowBase - copyRowCount : 0U;
        uint64_t srcLocalOffset = srcRowBase * srcSingleRowElemNum + dStartIdx;

        if (constInfo_.kBaseNum == 1) {
            DataCopyWithInputQue(dstLocal[dstLocalOffset], srcGm[srcLocalOffset], copyRowCount, dDealSize,
                                 srcSingleRowElemNum, coff_ * dDealSize);
        } else {
            AddMultiDataToUb(dstLocal[dstLocalOffset], srcGm[srcLocalOffset], copyRowCount, dDealSize,
                             srcSingleRowElemNum, coff_ * dDealSize, constInfo_.kBaseNum, constInfo_.mm1KvResSize);
        }
        if constexpr (IS_SCORE) {
            Dequant<true, NEED_BARRIER>(dstLocal[dstLocalOffset], dstLocal[dstLocalOffset], xWGateDescaleUb[dStartIdx],
                                        copyRowCount, dDealSize, coff_ * dDealSize);
        } else {
            Dequant<true, NEED_BARRIER>(dstLocal[dstLocalOffset], dstLocal[dstLocalOffset], xWKvDescaleUb[dStartIdx],
                                        copyRowCount, dDealSize, coff_ * dDealSize);
        }
    } else { // 从UB中获取
        uint32_t srcSingleRowElemNum = dDealSize * coff_;
        uint32_t srcRowBase = sliceInfo.dealedSeqCnt >= copyRowCount ? (sliceInfo.dealedSeqCnt - copyRowCount) : 0U;
        uint64_t srcLocalOffset = srcRowBase * srcSingleRowElemNum;
        DataCopyAlignUbToUb(dstLocal[dstLocalOffset], srcLocal[srcLocalOffset], copyRowCount, dDealSize,
                            srcSingleRowElemNum, coff_ * dDealSize);
    }
}

template <typename COMP>
__aicore__ inline void QuantCompressorBlockVector<COMP>::SaveToWorkSpace(const LocalTensor<T>& srcLocal,
                                                                         const GlobalTensor<T>& cacheTcGm,
                                                                         const Vec1SliceInfo& sliceInfo,
                                                                         const LoopInfo& loopInfo, uint32_t dStartIdx,
                                                                         uint32_t dDealSize)
{
    uint32_t curSeqLen = sliceInfo.bStartPos + sliceInfo.sIdx + sliceInfo.validSeqCnt;
    uint32_t totalSeqLen = sliceInfo.bStartPos + sliceInfo.sIdx + sliceInfo.bSeqUsed;
    if (!loopInfo.isCoreRowLast || !loopInfo.isCoreLoopLast || !sliceInfo.isLast || totalSeqLen < cmpRatio_ ||
        curSeqLen > Trunc(totalSeqLen, cmpRatio_) - cmpRatio_) {
        return;
    }
    uint32_t srcSingleRowElemNum = dDealSize * coff_;
    uint64_t srcLocalOffset =
        (sliceInfo.dealedSeqCnt + sliceInfo.validSeqCnt - min(sliceInfo.validSeqCnt, cmpRatio_)) * srcSingleRowElemNum;
    DataCopyWithOutputQue(cacheTcGm[dStartIdx], srcLocal[srcLocalOffset],
                          curSeqLen - max(curSeqLen - cmpRatio_, sliceInfo.bStartPos), dDealSize, coff_ * dDealSize,
                          constInfo_.headDim);
}

template <typename COMP>
__aicore__ inline void QuantCompressorBlockVector<COMP>::FromWokrSpaceToUb(const LocalTensor<T>& dstLocal,
                                                                           const GlobalTensor<T>& srcGm,
                                                                           uint32_t preDealSeqCnt, uint32_t dealSeqCnt,
                                                                           uint32_t dStartIdx, uint32_t dDealSize)
{
    uint32_t srcSingleRowElemNum = constInfo_.headDim;
    uint32_t copyRowCount = dealSeqCnt * coff_;
    uint32_t copyColCount = dDealSize;
    uint32_t srcSingleRowCount = srcSingleRowElemNum;
    uint32_t dstSingleRowCount = dDealSize;
    uint64_t srcGmOffset = static_cast<uint64_t>(preDealSeqCnt) * srcSingleRowElemNum * coff_ + dStartIdx;
    if (constInfo_.kBaseNum == 1) {
        DataCopyAlignGmToUb(dstLocal, srcGm[srcGmOffset], copyRowCount, copyColCount, srcSingleRowCount,
                            dstSingleRowCount);
    } else {
        AddMultiDataToUb(dstLocal, srcGm[srcGmOffset], copyRowCount, copyColCount, srcSingleRowCount, dstSingleRowCount,
                         constInfo_.kBaseNum, constInfo_.mm1KvResSize);
    }
}

template <typename COMP>
template <bool IS_READ>
__aicore__ inline void QuantCompressorBlockVector<COMP>::AccessCacheStateLinear(
    const LocalTensor<T>& local, const GlobalTensor<T>& state, const GlobalTensor<int32_t>& blockTableGm,
    uint32_t batchIdx, uint32_t startSeqIdx, uint32_t endSeqIdx, uint32_t dStartIdx, uint32_t dDealSize,
    uint32_t stateIdx)
{
    uint64_t blockTablebaseOffset = static_cast<uint64_t>(batchIdx) * constInfo_.maxBlockNumPerBatch;
    uint32_t curSeqIdx = startSeqIdx;
    uint32_t copyFinishRowCnt = 0;
    uint32_t seqCnt = endSeqIdx - startSeqIdx;
    while (copyFinishRowCnt < seqCnt) {
        uint64_t blockIdOffset = curSeqIdx / constInfo_.blockSize;
        uint64_t remainRowCnt = curSeqIdx % constInfo_.blockSize;
        uint64_t idInBlockTable = blockTableGm.GetValue(blockTablebaseOffset + blockIdOffset);
        uint32_t copyRowCount = constInfo_.blockSize - remainRowCnt;
        if (copyFinishRowCnt + copyRowCount > seqCnt) {
            copyRowCount = seqCnt - copyFinishRowCnt;
        }
        if constexpr (IS_READ) {
            uint64_t stateOffset = idInBlockTable * constInfo_.stateCacheStrideDim0 +
                                   remainRowCnt * STATE_INTERLEAVE_FACTOR * coff_ * constInfo_.headDim +
                                   stateIdx * coff_ * constInfo_.headDim + dStartIdx;
            DataCopyWithInputQue(local[copyFinishRowCnt * coff_ * dDealSize], state[stateOffset], copyRowCount,
                                 dDealSize, coff_ * constInfo_.headDim * STATE_INTERLEAVE_FACTOR, coff_ * dDealSize);
        } else if (idInBlockTable != 0) { // 32
            uint64_t stateOffset = idInBlockTable * constInfo_.stateCacheStrideDim0 +
                                   remainRowCnt * STATE_INTERLEAVE_FACTOR * coff_ * constInfo_.headDim +
                                   stateIdx * coff_ * constInfo_.headDim + dStartIdx;
            DataCopyWithOutputQue(state[stateOffset], local[copyFinishRowCnt * coff_ * dDealSize], copyRowCount,
                                  dDealSize, coff_ * dDealSize, coff_ * constInfo_.headDim * STATE_INTERLEAVE_FACTOR);
        }
        copyFinishRowCnt += copyRowCount;
        curSeqIdx += copyRowCount;
    }
}

template <typename COMP>
template <bool IS_READ>
__aicore__ inline void QuantCompressorBlockVector<COMP>::AccessCacheStateRing(const LocalTensor<T>& local,
                                                                              const GlobalTensor<T>& state,
                                                                              const GlobalTensor<int32_t>& blockTableGm,
                                                                              uint32_t batchIdx, uint32_t startSeqIdx,
                                                                              uint32_t endSeqIdx, uint32_t dStartIdx,
                                                                              uint32_t dDealSize, uint32_t stateIdx)
{
    uint32_t curSeqIdx = startSeqIdx;
    uint32_t copyFinishRowCnt = 0;
    uint32_t seqCnt = endSeqIdx - startSeqIdx;
    uint64_t idInBlockTable = blockTableGm.GetValue(batchIdx);
    while (copyFinishRowCnt < seqCnt) {
        uint64_t remainRowCnt = curSeqIdx % constInfo_.blockSize;
        uint32_t copyRowCount = constInfo_.blockSize - remainRowCnt;
        if (copyFinishRowCnt + copyRowCount > seqCnt) {
            copyRowCount = seqCnt - copyFinishRowCnt;
        }
        uint64_t stateOffset = idInBlockTable * constInfo_.stateCacheStrideDim0 +
                               remainRowCnt * STATE_INTERLEAVE_FACTOR * coff_ * constInfo_.headDim +
                               stateIdx * coff_ * constInfo_.headDim + dStartIdx;
        if constexpr (IS_READ) {
            DataCopyWithInputQue(local[copyFinishRowCnt * coff_ * dDealSize], state[stateOffset], copyRowCount,
                                 dDealSize, coff_ * constInfo_.headDim * STATE_INTERLEAVE_FACTOR, coff_ * dDealSize);
        } else {
            DataCopyWithOutputQue(state[stateOffset], local[copyFinishRowCnt * coff_ * dDealSize], copyRowCount,
                                  dDealSize, coff_ * dDealSize, coff_ * constInfo_.headDim * STATE_INTERLEAVE_FACTOR);
        }
        copyFinishRowCnt += copyRowCount;
        curSeqIdx += copyRowCount;
    }
}

template <typename COMP>
template <bool IS_READ>
__aicore__ inline void QuantCompressorBlockVector<COMP>::AccessCacheState(const LocalTensor<T>& local,
                                                                          const GlobalTensor<T>& state,
                                                                          const GlobalTensor<int32_t>& blockTableGm,
                                                                          uint32_t batchIdx, uint32_t startSeqIdx,
                                                                          uint32_t endSeqIdx, uint32_t dStartIdx,
                                                                          uint32_t dDealSize, uint32_t stateIdx)
{
    if constexpr (COMP::cacheMode == CACHE_MODE::LINEAR_BUFFER) {
        AccessCacheStateLinear<IS_READ>(local, state, blockTableGm, batchIdx, startSeqIdx, endSeqIdx, dStartIdx,
                                        dDealSize, stateIdx);
    } else {
        AccessCacheStateRing<IS_READ>(local, state, blockTableGm, batchIdx, startSeqIdx, endSeqIdx, dStartIdx,
                                      dDealSize, stateIdx);
    }
}

template <typename COMP>
__aicore__ inline void QuantCompressorBlockVector<COMP>::SaveState(
    const LocalTensor<T>& srcLocal, const GlobalTensor<T>& stateGm, const GlobalTensor<int32_t>& blockTableGm,
    const Vec1SliceInfo& sliceInfo, uint32_t dStartIdx, uint32_t dDealSize, uint32_t dBaseSize, uint32_t stateIdx)
{
    uint32_t startSeqIdx = sliceInfo.bStartPos + sliceInfo.sIdx;
    uint32_t endSeqIdx = startSeqIdx + sliceInfo.validSeqCnt;
    uint64_t srcBaseOffset = sliceInfo.dealedSeqCnt * coff_ * dBaseSize;

    if constexpr (COMP::cacheMode == CACHE_MODE::RING_BUFFER) {
        uint32_t compressSeqIdx = Trunc(sliceInfo.bStartPos + sliceInfo.bSeqUsed, cmpRatio_);
        uint32_t writeSeqStartIdx =
            compressSeqIdx > (coff_ - 1) * cmpRatio_ ? compressSeqIdx - (coff_ - 1) * cmpRatio_ : 0;
        if (endSeqIdx <= writeSeqStartIdx) {
            return;
        }
        srcBaseOffset += (max(startSeqIdx, writeSeqStartIdx) - startSeqIdx) * coff_ * dBaseSize;
        startSeqIdx = max(startSeqIdx, writeSeqStartIdx);
    }

    if constexpr (COMP::coff == COFF::OVERLAP) {
        AccessCacheState<false>(srcLocal[srcBaseOffset], stateGm, blockTableGm, sliceInfo.bIdx, startSeqIdx, endSeqIdx,
                                dStartIdx, dDealSize, stateIdx);
        srcBaseOffset += dBaseSize;
        dStartIdx += constInfo_.headDim;
    }

    AccessCacheState<false>(srcLocal[srcBaseOffset], stateGm, blockTableGm, sliceInfo.bIdx, startSeqIdx, endSeqIdx,
                            dStartIdx, dDealSize, stateIdx);
}

template <typename COMP>
template <bool IS_SCORE>
__aicore__ inline void QuantCompressorBlockVector<COMP>::ReadState(const LocalTensor<T>& dstLocal,
                                                                   const GlobalTensor<T>& stateGm,
                                                                   const GlobalTensor<int32_t>& blockTableGm,
                                                                   const Vec1SliceInfo& sliceInfo, uint32_t dStartIdx,
                                                                   uint32_t dDealSize, uint32_t stateIdx)
{
    // 没有需要压缩的块时, 不需要读state的信息
    if (sliceInfo.compressTcSize == 0) {
        return;
    }
    // 填充右边
    if (sliceInfo.headHolderSeqCnt > 0) {
        // 整个batch的第一块
        uint32_t startSeqIdx = Trunc(sliceInfo.bStartPos + sliceInfo.sIdx, cmpRatio_);
        uint32_t endSeqIdx = sliceInfo.bStartPos;
        uint64_t dstBaseOffset = sliceInfo.compressoredScCnt * cmpRatio_ * coff_ * dDealSize;
        if constexpr (COMP::coff == QuantCompressor::COFF::OVERLAP) {
            dstBaseOffset += (coff_ - 1) * dDealSize;
        }
        AccessCacheState<true>(dstLocal[dstBaseOffset], stateGm, blockTableGm, sliceInfo.bIdx, startSeqIdx, endSeqIdx,
                               dStartIdx + (coff_ - 1) * constInfo_.headDim, dDealSize, stateIdx);
    }

    // 填充左边
    if constexpr (COMP::coff == QuantCompressor::COFF::OVERLAP) {
        bool isFirst = sliceInfo.bStartPos + sliceInfo.sIdx < cmpRatio_;
        if (isFirst) {
            // 无历史数据
            // dDealSize必须为64
            uint64_t dstBaseOffset = sliceInfo.compressoredScCnt * cmpRatio_ * coff_ * dDealSize;
            DuplicateFirstBlock<IS_SCORE>(dstLocal[dstBaseOffset], cmpRatio_, dDealSize, coff_ * dDealSize);
        }
        if (sliceInfo.sIdx < cmpRatio_ && (!isFirst || sliceInfo.compressTcSize > 1)) {
            uint32_t startSeqIdx = sliceInfo.bStartPos < cmpRatio_ ?
                                       0 :
                                       Trunc(sliceInfo.bStartPos + sliceInfo.sIdx, cmpRatio_) - cmpRatio_;
            uint32_t endSeqIdx =
                min(Trunc(sliceInfo.bStartPos + sliceInfo.sIdx + sliceInfo.validSeqCnt, cmpRatio_) - cmpRatio_,
                    sliceInfo.bStartPos);
            uint64_t dstBaseOffset = sliceInfo.compressoredScCnt * cmpRatio_ * coff_ * dDealSize;
            if (isFirst) {
                dstBaseOffset += cmpRatio_ * coff_ * dDealSize;
            }
            AccessCacheState<true>(dstLocal[dstBaseOffset], stateGm, blockTableGm, sliceInfo.bIdx, startSeqIdx,
                                   endSeqIdx, dStartIdx, dDealSize, stateIdx);
        }
    }
}

// =================================计算操作=================================
template <typename COMP>
__aicore__ inline void QuantCompressorBlockVector<COMP>::PadAlign(const LocalTensor<T>& dstLocal,
                                                                  const LocalTensor<T>& srcLocal,
                                                                  const Vec1SliceInfo& sliceInfo, uint32_t dBaseOffset,
                                                                  uint32_t dDealSize, uint32_t dBaseSize)
{
    // Ub data layout after overlap when r = 4 and coff = 2:
    //  Tc0_seq01: |--- --D_L--- -|------D_R-----|
    //  Tc0_seq02: |--- --D_L--- -|------D_R-----|
    //  Tc0_seq03: |--- --D_L--- -|------D_R-----|
    //  Tc0_seq04: |--- --D_L--- -|------D_R-----|
    //  Tc1_seq01: |--- --D_L--- -|------D_R-----|
    //  Tc1_seq02: |--- --D_L--- -|------D_R-----|
    //  Tc1_seq03: |--- --D_L--- -|------D_R-----|
    //  Tc1_seq04: |--- --D_L--- -|------D_R-----|
    uint32_t srcSingleRowElemNum = dBaseSize * coff_;
    uint32_t copyRowCount = sliceInfo.compressTcSize * cmpRatio_ - sliceInfo.headHolderSeqCnt;
    uint32_t copyColCount = dDealSize;
    uint32_t srcSingleRowCount = srcSingleRowElemNum;
    uint32_t dstSingleRowCount = dDealSize * coff_; // left和right在seq方向是交错存储的
    uint64_t srcLocalOffset = sliceInfo.dealedSeqCnt * srcSingleRowElemNum + dBaseOffset;

    uint64_t dstUbOffset = sliceInfo.compressoredScCnt * cmpRatio_ * dstSingleRowCount;
    if constexpr (COMP::coff == COFF::OVERLAP) {
        // 左侧
        uint64_t preSrcLocalOffset = srcLocalOffset;
        uint64_t preDstUbOffset = dstUbOffset + (sliceInfo.headHolderSeqCnt + cmpRatio_) * dstSingleRowCount;
        DataCopyAlignUbToUb(dstLocal[preDstUbOffset], srcLocal[preSrcLocalOffset],
                            copyRowCount - min(copyRowCount, cmpRatio_), copyColCount, srcSingleRowCount,
                            dstSingleRowCount);
        dstUbOffset += dDealSize;
        srcLocalOffset += dBaseSize;
    }
    // 右侧
    dstUbOffset += sliceInfo.headHolderSeqCnt * dstSingleRowCount;
    DataCopyAlignUbToUb(dstLocal[dstUbOffset], srcLocal[srcLocalOffset], copyRowCount, copyColCount, srcSingleRowCount,
                        dstSingleRowCount);
}

template <typename COMP>
__aicore__ inline void QuantCompressorBlockVector<COMP>::SoftmaxDN(const LocalTensor<T>& scoreLocal,
                                                                   uint32_t tcDealSize, uint32_t dDealSize)
{
    float minValue = SOFTMAX_MIN_NUM;
    uint32_t reduceSize = coff_ * cmpRatio_;
    FaVectorApi::SoftmaxDnVF<T>(scoreLocal, scoreLocal, dDealSize, reduceSize, tcDealSize, minValue, dDealSize);
}

template <typename COMP>
__aicore__ inline void QuantCompressorBlockVector<COMP>::KvMulReduceScore(const LocalTensor<T>& kvLocal,
                                                                          const LocalTensor<T>& scoreLocal,
                                                                          const LocalTensor<T>& dstLocal,
                                                                          uint32_t tcDealSize, uint32_t dDealSize)
{
    MulReduceSumbaseVF(kvLocal, scoreLocal, dstLocal, coff_, cmpRatio_, dDealSize, tcDealSize);
}

template <typename COMP>
__aicore__ inline void QuantCompressorBlockVector<COMP>::CopyOutVec1ResToOutput(const LocalTensor<T>& compressedUb,
                                                                                const Vec1SliceInfo& sliceInfo,
                                                                                uint32_t compressTcSize,
                                                                                uint32_t dStartIdx, uint32_t dDealSize)
{
    LocalTensor<O_T> outputUb = this->outStageUb.template ReinterpretCast<O_T>();
    WaitFlag<HardEvent::MTE3_V>(outFreeId_);
    Cast(outputUb, compressedUb, RoundMode::CAST_ROUND, compressTcSize * dDealSize);
    SetFlag<HardEvent::V_MTE3>(outReadyId_);
    WaitFlag<HardEvent::V_MTE3>(outReadyId_);
    if constexpr (COMP::xLayout == X_LAYOUT::BSH) {
        uint32_t bOutputScLen = this->template CeilDivCmpRatio<uint32_t>(GetSeqLength(sliceInfo.bIdx));
        uint32_t bIdx = sliceInfo.bIdx;
        uint32_t sIdx = sliceInfo.sIdx;
        uint64_t ubOffset = 0;
        while (compressTcSize > 0 && bIdx < constInfo_.batchSize) {
            uint32_t bStartPos = GetStartPos(bIdx);
            uint32_t preScSize = this->template DivCmpRatio<uint32_t>(sIdx + bStartPos);
            uint32_t totalScSize = this->template DivCmpRatio<uint32_t>(GetSeqUsed(bIdx) + bStartPos);
            if (preScSize < totalScSize) {
                uint32_t curScSize = min(compressTcSize, (totalScSize - preScSize));
                uint64_t padScIdx = static_cast<uint64_t>(bIdx) * bOutputScLen + preScSize -
                                    this->template DivCmpRatio<uint32_t>(bStartPos);
                uint64_t outGmOffset = padScIdx * constInfo_.headDim + dStartIdx;
                DataCopyAlignUbToGm(cmpKvOutGm_[outGmOffset], outputUb[ubOffset], curScSize, dDealSize, dDealSize,
                                    constInfo_.headDim);
                compressTcSize -= curScSize;
                ubOffset += curScSize * dDealSize;
            }
            bIdx++;
            sIdx = 0;
        }
    } else {
        uint64_t outGmOffset = static_cast<uint64_t>(compressedCnt_) * constInfo_.headDim + dStartIdx;
        DataCopyAlignUbToGm(cmpKvOutGm_[outGmOffset], outputUb, compressTcSize, dDealSize, dDealSize,
                            constInfo_.headDim);
    }
    SetFlag<HardEvent::MTE3_V>(outFreeId_);
}

template <typename COMP>
__aicore__ inline void QuantCompressorBlockVector<COMP>::CalcTilingStrategy(Vec1SplitInfo& splitInfo)
{
    // 计算headDim和Tc方向切分大小
    uint32_t maxDealColNum = BUFFER_SIZE_BYTE_64K / (cmpRatio_ * coff_ * sizeof(T));

    // 切块逻辑
    if (maxDealColNum < splitInfo.dBaseSize) {
        splitInfo.tcSplitSize = 1;
        splitInfo.dLoopCount = CeilDivT(splitInfo.dBaseSize, maxDealColNum);
        splitInfo.dSplitSize = splitInfo.dBaseSize / splitInfo.dLoopCount;
    } else {
        splitInfo.dSplitSize = splitInfo.dBaseSize;
        splitInfo.dLoopCount = splitInfo.dBaseSize / splitInfo.dSplitSize; // 此处常等于1，保留原逻辑
        splitInfo.tcSplitSize = maxDealColNum / splitInfo.dBaseSize;
    }
}

} // namespace QuantCompressor
#endif // QUANT_COMPRESSOR_BLOCK_VEC_H
