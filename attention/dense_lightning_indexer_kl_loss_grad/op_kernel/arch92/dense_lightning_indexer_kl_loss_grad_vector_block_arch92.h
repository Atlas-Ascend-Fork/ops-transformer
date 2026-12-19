/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file dense_lightning_indexer_kl_loss_grad_vector_block_arch92.h
 * \brief
 */

#ifndef DENSE_LIGHTNING_INDEXER_KL_LOSS_GRAD_VECTOR_BLOCK_ARCH92_H
#define DENSE_LIGHTNING_INDEXER_KL_LOSS_GRAD_VECTOR_BLOCK_ARCH92_H
#include "dense_lightning_indexer_kl_loss_grad_regbase_common_arch92.h"
#include "vf/vf_process_vec1_dense_kl_loss_grad_arch92.h"
#include "vf/vf_process_vec2_dense_kl_loss_grad_arch92.h"
#include "vf/vf_cast_dup_dense_kl_loss_grad_arch92.h"
#include "vf/vf_reduce_sum_dense_kl_loss_grad_arch92.h"

namespace Dlikg {
TEMPLATES_DEF
class DlikgBlockVec {
public:
    __aicore__ inline DlikgBlockVec(){};
    __aicore__ inline void InitParams(const DLIKGradConstInfo& vecConstInfo,
                                      const optiling::DenseLightningIndexerGradRegBaseTilingData* tiling);
    __aicore__ inline void InitGlobalBuffer(GM_ADDR key, GM_ADDR weight, GM_ADDR softmaxLse, GM_ADDR attnSoftmaxL1,
                                            GM_ADDR dKey, GM_ADDR dWeight, GM_ADDR softmaxOut, GM_ADDR cuSeqlensQ,
                                            GM_ADDR cuSeqlensK, GM_ADDR sequsedQ, GM_ADDR sequsedK,
                                            GM_ADDR cmpResidualK, GlobalTensor<T>& deterRes, GlobalTensor<T>& bmm3Res);
    __aicore__ inline void InitBuffers(TPipe* pipe);
    __aicore__ inline void CopyInWeight(DLIKGradRunInfo& runInfo);
    __aicore__ inline void ProcessSoftmaxReduceSum(DLIKGradRunInfo& runInfo);
    __aicore__ inline void ProcessVector2(Buffer<BufferType::UB, SyncType::NO_SYNC>& bmm1ResBuf,
                                          Buffer<BufferType::L1, SyncType::NO_SYNC>& outputBuf,
                                          DLIKGradRunInfo& runInfo);
    __aicore__ inline void ProcessVector3Deter(DLIKGradRunInfo& runInfo);
    // gm addr
    GlobalTensor<INPUT_T> keyIndexGm;
    GlobalTensor<T> weightGm;
    GlobalTensor<T> softmaxLseGm;
    GlobalTensor<int32_t> topKGm;
    GlobalTensor<T> attnSoftmaxL1Gm;

    // workspace
    GlobalTensor<INPUT_T> gatherSYResGm;
    GlobalTensor<T> reluGm;
    GlobalTensor<T> scatterAddResGm;
    GlobalTensor<T> scatterAddResGmPong;
    GlobalTensor<T> deterRes;
    GlobalTensor<T> bmm3Res;

    GlobalTensor<T> softmaxOutGm;
    GlobalTensor<T> dWeightGm;
    GlobalTensor<OUT_T> dKeyIndexGm;

    GM_ADDR actualSeqQlenAddr;
    GM_ADDR actualSeqKvlenAddr;
    GM_ADDR usedSeqQlenAddr;
    GM_ADDR usedSeqKvlenAddr;
    GM_ADDR cmpResidualKAddr;

    const optiling::DenseLightningIndexerGradRegBaseTilingData* tilingData;
    TPipe* pipe;
    MutexID mteBufMutexId;

private:
    static constexpr int64_t UB_ROW_SIZE = 8;

    __aicore__ inline bool GetBS1Index(int64_t usedT1Index, int64_t& bIdx, int64_t& s1Idx, int64_t& bS1Index,
                                       int64_t& accumS1Len, int64_t& accumS2Len, int32_t& actualSeqLensQ,
                                       int32_t& actualSeqLensK, int64_t taskId, int64_t& currentS2Size);

    DLIKGradConstInfo constInfo;
    TBuf<> gatherTbuf;
    TQue<QuePosition::VECIN, 1> attnSoftmaxL1Que;
    TQue<QuePosition::VECIN, 1> dkQue;
    TQue<QuePosition::VECOUT, 1> reduceSumOutQue[3];
    TQue<QuePosition::VECOUT, 1> softmaxReduceSumOutQue[3];
    TQue<QuePosition::VECIN, 1> softmaxLseQue[3];
    TQue<QuePosition::VECIN, 1> weightInQue[3];
    TQue<QuePosition::VECOUT, 1> gatherKeyQue[2];
    TQue<QuePosition::VECOUT, 1> gatherKeyIndexQue[2];
    TQue<QuePosition::VECIN, 1> maxInQue;
    TQue<QuePosition::VECIN, 1> sumInQue;
    TQue<QuePosition::VECIN, 1> lseInQue;
    TQue<QuePosition::VECOUT, 1> mulsResQue;
    TQue<QuePosition::VECIN, 1> mulsInQue;
    TQue<QuePosition::VECOUT, 1> lossSumQue;
    TQue<QuePosition::VECIN, 1> reluQue;
    TQue<QuePosition::VECOUT, 1> reluGradQue[3];
    TQue<QuePosition::VECOUT, 1> dwQue[3];
    TQue<QuePosition::VECOUT, 1> dwOutQue;
    TQue<QuePosition::VECOUT, 1> gatherOutQue;
    TQue<QuePosition::VECIN, 1> scatterAddInQue[2];
    TQue<QuePosition::VECIN, 1> scatterAddInQue2[2];
    TQue<QuePosition::VECOUT, 1> dKeyOutQue[2];
    event_t softmaxMte2VEventId;
    event_t deterMte2VEventId[2];
    event_t deterMte3VEventId[2];
};

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void DlikgBlockVec<TEMPLATE_ARGS>::InitParams(
    const DLIKGradConstInfo& vecConstInfo, const optiling::DenseLightningIndexerGradRegBaseTilingData* tiling)
{
    this->constInfo = vecConstInfo;
    tilingData = tiling;
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void DlikgBlockVec<TEMPLATE_ARGS>::InitGlobalBuffer(
    GM_ADDR key, GM_ADDR weight, GM_ADDR softmaxLse, GM_ADDR attnSoftmaxL1, GM_ADDR dKey, GM_ADDR dWeight,
    GM_ADDR softmaxOut, GM_ADDR cuSeqlensQ, GM_ADDR cuSeqlensK, GM_ADDR sequsedQ, GM_ADDR sequsedK,
    GM_ADDR cmpResidualK, GlobalTensor<T>& deterRes, GlobalTensor<T>& bmm3Res)
{
    keyIndexGm.SetGlobalBuffer((__gm__ INPUT_T*)key);
    weightGm.SetGlobalBuffer((__gm__ T*)weight);
    softmaxLseGm.SetGlobalBuffer((__gm__ T*)softmaxLse);
    attnSoftmaxL1Gm.SetGlobalBuffer((__gm__ T*)attnSoftmaxL1);

    dKeyIndexGm.SetGlobalBuffer((__gm__ OUT_T*)dKey);
    dWeightGm.SetGlobalBuffer((__gm__ T*)dWeight);
    softmaxOutGm.SetGlobalBuffer((__gm__ T*)softmaxOut);
    this->deterRes = deterRes;
    this->bmm3Res = bmm3Res;

    actualSeqQlenAddr = cuSeqlensQ;
    actualSeqKvlenAddr = cuSeqlensK;
    usedSeqQlenAddr = sequsedQ;
    usedSeqKvlenAddr = sequsedK;
    cmpResidualKAddr = cmpResidualK;
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void DlikgBlockVec<TEMPLATE_ARGS>::InitBuffers(TPipe* pipe)
{
    softmaxMte2VEventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    pipe->InitBuffer(this->attnSoftmaxL1Que, 1, DLIKGradConstInfo::BUFFER_SIZE_BYTE_32K);
    pipe->InitBuffer(this->dkQue, 1, DLIKGradConstInfo::BUFFER_SIZE_BYTE_32K);
    pipe->InitBuffer(this->reduceSumOutQue[0], 1, DLIKGradConstInfo::BUFFER_SIZE_BYTE_512);
    pipe->InitBuffer(this->reduceSumOutQue[1], 1, DLIKGradConstInfo::BUFFER_SIZE_BYTE_512);
    pipe->InitBuffer(this->reduceSumOutQue[2], 1, DLIKGradConstInfo::BUFFER_SIZE_BYTE_512);
    pipe->InitBuffer(this->weightInQue[0], 1, DLIKGradConstInfo::BUFFER_SIZE_BYTE_512);
    pipe->InitBuffer(this->weightInQue[1], 1, DLIKGradConstInfo::BUFFER_SIZE_BYTE_512);
    pipe->InitBuffer(this->weightInQue[2], 1, DLIKGradConstInfo::BUFFER_SIZE_BYTE_512);
    pipe->InitBuffer(this->reluGradQue[0], 1, DLIKGradConstInfo::BUFFER_SIZE_BYTE_32K);
    pipe->InitBuffer(this->reluGradQue[1], 1, DLIKGradConstInfo::BUFFER_SIZE_BYTE_32K);
    pipe->InitBuffer(this->reluGradQue[2], 1, DLIKGradConstInfo::BUFFER_SIZE_BYTE_32K);
    pipe->InitBuffer(this->dwQue[0], 1, DLIKGradConstInfo::BUFFER_SIZE_BYTE_512);
    pipe->InitBuffer(this->dwQue[1], 1, DLIKGradConstInfo::BUFFER_SIZE_BYTE_512);
    pipe->InitBuffer(this->dwQue[2], 1, DLIKGradConstInfo::BUFFER_SIZE_BYTE_512);
    pipe->InitBuffer(this->dwOutQue, 1, DLIKGradConstInfo::BUFFER_SIZE_BYTE_512);
    pipe->InitBuffer(this->softmaxReduceSumOutQue[0], 1, DLIKGradConstInfo::BUFFER_SIZE_BYTE_32);
    pipe->InitBuffer(this->softmaxReduceSumOutQue[1], 1, DLIKGradConstInfo::BUFFER_SIZE_BYTE_32);
    pipe->InitBuffer(this->softmaxReduceSumOutQue[2], 1, DLIKGradConstInfo::BUFFER_SIZE_BYTE_32);
    pipe->InitBuffer(this->softmaxLseQue[0], 1, DLIKGradConstInfo::BUFFER_SIZE_BYTE_32);
    pipe->InitBuffer(this->softmaxLseQue[1], 1, DLIKGradConstInfo::BUFFER_SIZE_BYTE_32);
    pipe->InitBuffer(this->softmaxLseQue[2], 1, DLIKGradConstInfo::BUFFER_SIZE_BYTE_32);
    auto dwUb0 = this->dwQue[0].template AllocTensor<T>();
    auto dwUb1 = this->dwQue[1].template AllocTensor<T>();
    auto dwUb2 = this->dwQue[2].template AllocTensor<T>();
    auto softmaxReduceSumUb0 = this->softmaxReduceSumOutQue[0].template AllocTensor<T>();
    auto softmaxReduceSumUb1 = this->softmaxReduceSumOutQue[1].template AllocTensor<T>();
    auto softmaxReduceSumUb2 = this->softmaxReduceSumOutQue[2].template AllocTensor<T>();

    Duplicate(dwUb0, 0.0f, 128);
    Duplicate(dwUb1, 0.0f, 128);
    Duplicate(dwUb2, 0.0f, 128);
    Duplicate(softmaxReduceSumUb0, 0.0f, 8);
    Duplicate(softmaxReduceSumUb1, 0.0f, 8);
    Duplicate(softmaxReduceSumUb2, 0.0f, 8);

    this->dwQue[0].template FreeTensor(dwUb0);
    this->dwQue[1].template FreeTensor(dwUb1);
    this->dwQue[2].template FreeTensor(dwUb2);
    this->softmaxReduceSumOutQue[0].template FreeTensor(softmaxReduceSumUb0);
    this->softmaxReduceSumOutQue[1].template FreeTensor(softmaxReduceSumUb1);
    this->softmaxReduceSumOutQue[2].template FreeTensor(softmaxReduceSumUb2);
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline bool DlikgBlockVec<TEMPLATE_ARGS>::GetBS1Index(int64_t usedT1Index, int64_t& bIdx, int64_t& s1Idx,
                                                                 int64_t& bS1Index, int64_t& accumS1Len,
                                                                 int64_t& accumS2Len, int32_t& actualSeqLensQ,
                                                                 int32_t& actualSeqLensK, int64_t taskId,
                                                                 int64_t& currentS2Size)
{
    int64_t t1Offset = 0;
    int64_t t2Offset = 0;
    int64_t bIndex = HasSequsedQ ? -1 : 0;
    int64_t s1Index = 0;
    int64_t nextUsedT1Offset = 0;
    int64_t usedT1Offset = 0;
    int64_t curT1 = 0;
    int64_t curT2 = 0;
    int64_t curS1 = constInfo.s1Size;
    int64_t curS2 = constInfo.s2Size;
    int64_t usedS1 = 0;
    int64_t usedS2 = 0;
    int64_t currentCmpResidualK = 0;
    if (usedT1Index >= constInfo.totalNum) {
        return false;
    }
    if constexpr (!HasSequsedQ) {
        if constexpr (Layout_Q == DLILayout::TND) {
            curT1 = ((__gm__ int32_t*)actualSeqQlenAddr)[bIndex];
            while (usedT1Index >= curT1) {
                curT1 = ((__gm__ int32_t*)actualSeqQlenAddr)[++bIndex];
            }
            bIndex = bIndex - 1;
            t1Offset = ((__gm__ int32_t*)actualSeqQlenAddr)[bIndex];
            s1Index = usedT1Index - t1Offset;
        } else {
            bIndex = usedT1Index / constInfo.s1Size;
            s1Index = usedT1Index % constInfo.s1Size;
            t1Offset = usedT1Index - s1Index;
        }
        bS1Index = usedT1Index;
    } else {
        while (usedT1Index >= nextUsedT1Offset) {
            usedT1Offset = nextUsedT1Offset;
            nextUsedT1Offset = ((__gm__ int32_t*)usedSeqQlenAddr)[++bIndex] + usedT1Offset;
        }
        s1Index = usedT1Index - usedT1Offset;
        if constexpr (Layout_Q == DLILayout::TND) {
            t1Offset = ((__gm__ int32_t*)actualSeqQlenAddr)[bIndex];
        } else {
            t1Offset = bIndex * constInfo.s1Size;
        }
        bS1Index = t1Offset + s1Index;
    }
    if constexpr (Layout_Q == DLILayout::TND) {
        if (unlikely(bIndex == 0)) {
            t2Offset = 0;
            curS1 = ((__gm__ int32_t*)actualSeqQlenAddr)[bIndex + 1];
            curS2 = ((__gm__ int32_t*)actualSeqKvlenAddr)[bIndex + 1];
        } else {
            curS1 = ((__gm__ int32_t*)actualSeqQlenAddr)[bIndex + 1] - ((__gm__ int32_t*)actualSeqQlenAddr)[bIndex];
            curS2 = ((__gm__ int32_t*)actualSeqKvlenAddr)[bIndex + 1] - ((__gm__ int32_t*)actualSeqKvlenAddr)[bIndex];
            t2Offset = ((__gm__ int32_t*)actualSeqKvlenAddr)[bIndex];
        }
    } else {
        t2Offset = bIndex * constInfo.s2Size;
    }

    if constexpr (HasSequsedQ) {
        usedS1 = ((__gm__ int32_t*)usedSeqQlenAddr)[bIndex];
    } else {
        usedS1 = curS1;
    }
    if constexpr (HasSequsedK) {
        usedS2 = ((__gm__ int32_t*)usedSeqKvlenAddr)[bIndex];
    } else {
        usedS2 = curS2;
    }

    if constexpr (HasCmpResidualK) {
        currentCmpResidualK = ((__gm__ uint32_t*)cmpResidualKAddr)[bIndex];
    } else {
        currentCmpResidualK = 0;
    }
    if constexpr (SparseMode == DLISparseMode::RightDown) {
        currentS2Size =
            Max(((usedS2 * constInfo.cmpRatio + currentCmpResidualK) - usedS1 + s1Index + 1) / constInfo.cmpRatio, 0);
    } else {
        currentS2Size = usedS2;
    }
    bIdx = bIndex;
    s1Idx = s1Index;
    actualSeqLensQ = usedS1;
    actualSeqLensK = usedS2;
    accumS1Len = t1Offset;
    accumS2Len = t2Offset;
    return true;
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void DlikgBlockVec<TEMPLATE_ARGS>::CopyInWeight(DLIKGradRunInfo& runInfo)
{
    LocalTensor<float> weightInUb = weightInQue[runInfo.sTaskIdMod3].template AllocTensor<float>();
    LocalTensor<float> lseInUb = softmaxLseQue[runInfo.sTaskIdMod3].template AllocTensor<float>();
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = 1;
    dataCopyParams.blockLen = runInfo.nIndexSize * sizeof(float);
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = 0;
    DataCopyPadExtParams<float> padParams;
    DataCopyPad(weightInUb, weightGm[runInfo.weightOffset], dataCopyParams, padParams);
    dataCopyParams.blockLen = sizeof(float);
    DataCopyPad(lseInUb, softmaxLseGm[runInfo.t1Index], dataCopyParams, padParams);

    this->weightInQue[runInfo.sTaskIdMod3].template FreeTensor(weightInUb);
    this->softmaxLseQue[runInfo.sTaskIdMod3].template FreeTensor(lseInUb);
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void DlikgBlockVec<TEMPLATE_ARGS>::ProcessSoftmaxReduceSum(DLIKGradRunInfo& runInfo)
{
    auto softmaxTensor = this->attnSoftmaxL1Que.template AllocTensor<T>();
    auto softmaxReduceSumTensor = softmaxReduceSumOutQue[runInfo.sTaskIdMod3].template AllocTensor<T>();
    Duplicate(softmaxReduceSumTensor, 0.0f, 8);
    event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    event_t eventIdVToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
    SetFlag<HardEvent::V_MTE2>(eventIdVToMte2);
    for (int64_t s2Offset = 0; s2Offset < runInfo.s2RealSize; s2Offset += ATTN_SOFTMAX_REDUCE_BASESIZE) {
        int64_t tmpProcessSize = (runInfo.s2RealSize - s2Offset > ATTN_SOFTMAX_REDUCE_BASESIZE) ?
                                     ATTN_SOFTMAX_REDUCE_BASESIZE :
                                     (runInfo.s2RealSize - s2Offset);
        DataCopyExtParams dataCopyParams;
        DataCopyPadExtParams<T> padParams;
        dataCopyParams.blockCount = 1;
        dataCopyParams.blockLen = tmpProcessSize * sizeof(T);
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;
        WaitFlag<HardEvent::V_MTE2>(eventIdVToMte2);
        DataCopyPad(softmaxTensor, attnSoftmaxL1Gm[runInfo.t1Index * constInfo.maxSeqlenK + s2Offset], dataCopyParams,
                    padParams);
        SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
        WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
        ReduceSumVf(softmaxReduceSumTensor, softmaxTensor, tmpProcessSize);
        SetFlag<HardEvent::V_MTE2>(eventIdVToMte2);
    }
    WaitFlag<HardEvent::V_MTE2>(eventIdVToMte2);
    this->attnSoftmaxL1Que.template FreeTensor(softmaxTensor);
    this->softmaxReduceSumOutQue[runInfo.sTaskIdMod3].template FreeTensor(softmaxReduceSumTensor);
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void DlikgBlockVec<TEMPLATE_ARGS>::ProcessVector2(
    Buffer<BufferType::UB, SyncType::NO_SYNC>& bmm1ResBuf, Buffer<BufferType::L1, SyncType::NO_SYNC>& outputBuf,
    DLIKGradRunInfo& runInfo)
{
    CrossCoreWaitFlag<2, PIPE_MTE3>(SYNC_V2_TO_C3_FLAG[runInfo.taskIdMod3]);
    auto reduceSumTensor = this->reduceSumOutQue[runInfo.taskIdMod3].template AllocTensor<T>();
    LocalTensor<T> reluUb = bmm1ResBuf.template GetTensor<T>();
    auto reluGradUb = reluGradQue[runInfo.taskIdMod3].template AllocTensor<INPUT_T>();
    LocalTensor<T> weightInUb = weightInQue[runInfo.sTaskIdMod3].template AllocTensor<T>();
    LocalTensor<T> lseInUb = softmaxLseQue[runInfo.sTaskIdMod3].template AllocTensor<T>();
    auto dwTensor = this->dwQue[runInfo.sTaskIdMod3].template AllocTensor<T>();
    auto softmaxReduceSumTensor = softmaxReduceSumOutQue[runInfo.sTaskIdMod3].template AllocTensor<T>();
    LocalTensor<T> attnSoftmaxL1Tensor = this->attnSoftmaxL1Que.template AllocTensor<T>();
    LocalTensor<T> softmaxTensor = attnSoftmaxL1Tensor[runInfo.taskIdMod3 * VEC_SY_BASESIZE];

    // Start the softmax tile transfer before the cross-core wait and V1
    // reduction. MTE2 runs independently while V1 computes; the wait is
    // deliberately delayed until V2 consumes softmaxTensor.
    DataCopyExtParams dataCopyParams;
    DataCopyPadExtParams<T> padParams;
    dataCopyParams.blockCount = 1;
    dataCopyParams.blockLen = runInfo.kProcessSize * sizeof(T);
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = 0;
    DataCopyPad(softmaxTensor, attnSoftmaxL1Gm[runInfo.t1Index * constInfo.maxSeqlenK + runInfo.s2Offset],
                dataCopyParams, padParams);
    SetFlag<HardEvent::MTE2_V>(softmaxMte2VEventId);

    CrossCoreWaitFlag<2, PIPE_V>(SYNC_MM2_TO_V1_FLAG[runInfo.taskIdMod3]);
    LocalTensor<T> mmRes = bmm1ResBuf.template GetTensor<T>();
    ProcessVec1Vf<T, float>(reduceSumTensor, mmRes, weightInUb, runInfo.nIndexSize, constInfo.syKBaseSize,
                            runInfo.kProcessSize);

    WaitFlag<HardEvent::MTE2_V>(softmaxMte2VEventId);
    if (runInfo.isAlign64) {
        ProcessVec2Vf<T, INPUT_T, true>(reluGradUb, dwTensor, softmaxTensor, softmaxReduceSumTensor, weightInUb,
                                        reduceSumTensor, reluUb, lseInUb, runInfo.kProcessSize, runInfo.nIndexSize,
                                        VEC_P_BASESIZE);
    } else {
        ProcessVec2Vf<T, INPUT_T, false>(reluGradUb, dwTensor, softmaxTensor, softmaxReduceSumTensor, weightInUb,
                                         reduceSumTensor, reluUb, lseInUb, runInfo.kProcessSize, runInfo.nIndexSize,
                                         VEC_P_BASESIZE);
    }

    this->reduceSumOutQue[runInfo.taskIdMod3].template EnQue(reduceSumTensor);
    this->reduceSumOutQue[runInfo.taskIdMod3].template DeQue<T>();

    uint64_t softmaxOutOffset = runInfo.t1Index * constInfo.maxSeqlenK + runInfo.s2Offset;
    dataCopyParams.blockCount = 1;
    dataCopyParams.blockLen = runInfo.kProcessSize * sizeof(T);
    dataCopyParams.srcStride = 1;
    dataCopyParams.dstStride = 1;
    DataCopyPad(softmaxOutGm[softmaxOutOffset], reduceSumTensor, dataCopyParams);

    CrossCoreSetFlag<2, PIPE_V>(SYNC_MM2_TO_V1_FLAG[runInfo.taskIdMod3]);
    this->reluGradQue[runInfo.taskIdMod3].template EnQue(reluGradUb);
    this->reluGradQue[runInfo.taskIdMod3].template DeQue<INPUT_T>();
    LocalTensor<INPUT_T> mm3AL1Tensor = outputBuf.GetTensor<INPUT_T>();
    uint32_t gRealSizeAlignTo16 = (constInfo.gSizeQueryIndex + 15) / 16 * 16;
    DataCopy(mm3AL1Tensor[constInfo.subBlockIdx * runInfo.firstNIndexSize * BLOCK_SINGLE_LEN], reluGradUb,
             {static_cast<uint16_t>(constInfo.pKBaseSize / BLOCK_SINGLE_LEN), static_cast<uint16_t>(runInfo.nIndexSize),
              0, static_cast<uint16_t>(gRealSizeAlignTo16 - runInfo.nIndexSize)});
    CrossCoreSetFlag<2, PIPE_MTE3>(SYNC_V2_TO_C3_FLAG[runInfo.taskIdMod3]);
    this->dwQue[runInfo.sTaskIdMod3].template EnQue(dwTensor);
    this->dwQue[runInfo.sTaskIdMod3].template DeQue<T>();
    if (runInfo.isLastBlock) {
        LocalTensor<T> dwOutTensor = dwOutQue.template AllocTensor<T>();
        CastDupVf<T, T>(dwOutTensor, dwTensor, runInfo.nIndexSize);
        this->dwOutQue.template EnQue(dwOutTensor);
        this->dwOutQue.template DeQue<T>();
        DataCopyExtParams dataCopyParams1;
        dataCopyParams1.blockCount = 1;
        dataCopyParams1.blockLen = runInfo.nIndexSize * sizeof(T);
        dataCopyParams1.srcStride = 0;
        dataCopyParams1.dstStride = 0;
        DataCopyPad(dWeightGm[runInfo.weightOffset], dwOutTensor, dataCopyParams1);
        this->dwOutQue.template FreeTensor(dwOutTensor);
    }

    this->reduceSumOutQue[runInfo.taskIdMod3].template FreeTensor(reduceSumTensor);
    this->reluGradQue[runInfo.taskIdMod3].template FreeTensor(reluGradUb);
    this->weightInQue[runInfo.sTaskIdMod3].template FreeTensor(weightInUb);
    this->softmaxLseQue[runInfo.sTaskIdMod3].template FreeTensor(lseInUb);
    this->dwQue[runInfo.sTaskIdMod3].template FreeTensor(dwTensor);
    this->softmaxReduceSumOutQue[runInfo.sTaskIdMod3].template FreeTensor(softmaxReduceSumTensor);
    this->attnSoftmaxL1Que.template FreeTensor(attnSoftmaxL1Tensor);
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void DlikgBlockVec<TEMPLATE_ARGS>::ProcessVector3Deter(DLIKGradRunInfo& runInfo)
{
    // 单轮时，所有C核完成FIX同步后才通知各自的V核，且没有上一轮V3任务
    const bool singleRound = constInfo.formerCoreProcessNNum == 1 && constInfo.maxSeqKV <= PROCESS_KV_SIZE;
    if (!singleRound) {
        CrossCoreSetFlag<0, PIPE_MTE2>(SYNC_C3_TO_V3_DETER_MTE2_FLAG);
        CrossCoreWaitFlag<0, PIPE_MTE2>(SYNC_C3_TO_V3_DETER_MTE2_FLAG);
    }
    // 同一 K 行的所有来源由同一 V 核按序累加，只需在轮次边界同步。
    const int32_t coreNum = GetBlockNum();
    const int64_t blockKSize =
        Min(static_cast<int64_t>(PROCESS_KV_SIZE),
            Max(static_cast<int64_t>(constInfo.maxSeqKV) - runInfo.s2BlockOffset, static_cast<int64_t>(0)));
    const int64_t perCoreKSize = CeilDiv(blockKSize, static_cast<int64_t>(coreNum));
    const int64_t vCoreKOffset = static_cast<int64_t>(constInfo.aicIdx) * perCoreKSize;
    // Clip the source loop only. Workspace strides still use the full core count.
    const int64_t firstBS1Index = static_cast<int64_t>(runInfo.sTaskId) * coreNum;
    const int64_t remaining = static_cast<int64_t>(constInfo.totalNum) - firstBS1Index;
    if (vCoreKOffset < blockKSize && remaining > 0) {
        const int32_t validCoreNum = static_cast<int32_t>(Min(remaining, static_cast<int64_t>(coreNum)));
        LocalTensor<T> dkTensor = this->dkQue.template AllocTensor<T>();
        const int64_t roundOffset = runInfo.deterTaskIdMod3 * constInfo.deterCoreStride * coreNum;
        GlobalTensor<T> mm3DeterResGm = deterRes[roundOffset];

        constexpr uint32_t dkCopyElems = DLIKGradConstInfo::BUFFER_SIZE_BYTE_32K / (ALIGN_NUM_2 * sizeof(T));
        // 每个槽独立同步读写，跨来源交替使用，避免覆盖尚未写回的数据。
        const int32_t dkCopyRows = static_cast<int32_t>(dkCopyElems / constInfo.dSizeQueryIndex);
        for (uint32_t i = 0; i < ALIGN_NUM_2; ++i) {
            deterMte2VEventId[i] = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE3>());
            deterMte3VEventId[i] = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE3_MTE2>());
            SetFlag<HardEvent::MTE3_MTE2>(deterMte3VEventId[i]);
        }

        int64_t bIdx;
        int64_t s1Idx;
        int64_t accumS1Len = 0;
        int64_t accumS2Len = 0;
        int32_t actualSeqLensQ = 0;
        int32_t actualSeqLensK = 0;
        int64_t bS1Index = -1;
        int64_t currentS2Size = 0;
        constexpr bool reuseBatch =
            Layout_Q == DLILayout::TND && !HasSequsedQ && SparseMode == DLISparseMode::DefaultMask;
        uint32_t slot = 0;
        SetAtomicAdd<T>();
        for (int32_t idx = 0; idx < validCoreNum; idx++) {
            const int64_t usedBS1Index = firstBS1Index + idx;
            if ((!reuseBatch || usedBS1Index >= accumS1Len + actualSeqLensQ) &&
                !GetBS1Index(usedBS1Index, bIdx, s1Idx, bS1Index, accumS1Len, accumS2Len, actualSeqLensQ,
                             actualSeqLensK, runInfo.taskId, currentS2Size)) {
                continue;
            }
            const int64_t processSize =
                Min(Max(currentS2Size - runInfo.s2BlockOffset, static_cast<int64_t>(0)), blockKSize);
            const int32_t vRealKSize =
                static_cast<int32_t>(Min(Max(processSize - vCoreKOffset, static_cast<int64_t>(0)), perCoreKSize));
            if (vRealKSize <= 0) {
                continue;
            }
            for (int32_t rowOffset = 0; rowOffset < vRealKSize; rowOffset += dkCopyRows) {
                const int32_t copyRows = Min(vRealKSize - rowOffset, dkCopyRows);
                const uint32_t copyElems = copyRows * constInfo.dSizeQueryIndex;
                const int64_t blockRow = vCoreKOffset + rowOffset;
                const int64_t srcOffset = idx * constInfo.deterCoreStride + blockRow * constInfo.dSizeQueryIndex;
                const int64_t dstOffset = (accumS2Len + runInfo.s2BlockOffset + blockRow) * constInfo.dSizeQueryIndex;
                GlobalTensor<T> srcGm = mm3DeterResGm[srcOffset];
                LocalTensor<T> dkTile = dkTensor[slot * dkCopyElems];
                WaitFlag<HardEvent::MTE3_MTE2>(deterMte3VEventId[slot]);
                DataCopy(dkTile, srcGm, copyElems);
                SetFlag<HardEvent::MTE2_MTE3>(deterMte2VEventId[slot]);
                WaitFlag<HardEvent::MTE2_MTE3>(deterMte2VEventId[slot]);
                DataCopy(bmm3Res[dstOffset], dkTile, copyElems);
                SetFlag<HardEvent::MTE3_MTE2>(deterMte3VEventId[slot]);
                slot ^= 1U;
            }
        }
        SetAtomicNone();

        for (uint32_t i = 0; i < ALIGN_NUM_2; ++i) {
            WaitFlag<HardEvent::MTE3_MTE2>(deterMte3VEventId[i]);
            GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_MTE3>(deterMte2VEventId[i]);
            GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_MTE2>(deterMte3VEventId[i]);
        }
        this->dkQue.template FreeTensor(dkTensor);
    }
    // 单轮无后续工作区复用，由 ProcessDeter 末尾的 SyncAll 收尾。所有核使用相同的全局条件。
    if (!singleRound) {
        CrossCoreSetFlag<0, PIPE_MTE3>(SYNC_C3_TO_V3_DETER_SA_FLAG);
        CrossCoreWaitFlag<0, PIPE_MTE3>(SYNC_C3_TO_V3_DETER_SA_FLAG);
    }
}

TEMPLATES_DEF
class DlikgBlockVecDummy {
public:
    __aicore__ inline void InitGlobalBuffer(GM_ADDR key, GM_ADDR weight, GM_ADDR softmaxLse, GM_ADDR attnSoftmaxL1,
                                            GM_ADDR dKey, GM_ADDR dWeight, GM_ADDR softmaxOut, GM_ADDR cuSeqlensQ,
                                            GM_ADDR cuSeqlensK, GM_ADDR sequsedQ, GM_ADDR sequsedK,
                                            GM_ADDR cmpResidualK, GlobalTensor<T>& deterRes,
                                            GlobalTensor<T>& bmm3Res) {};
    __aicore__ inline void InitBuffers(TPipe* pipe) {};
    __aicore__ inline void CopyInWeight(DLIKGradRunInfo& runInfo) {};
    __aicore__ inline void ProcessSoftmaxReduceSum(DLIKGradRunInfo& runInfo) {};
    __aicore__ inline void ProcessVector2(Buffer<BufferType::UB, SyncType::NO_SYNC>& bmm1ResBuf,
                                          Buffer<BufferType::L1, SyncType::NO_SYNC>& outputBuf,
                                          DLIKGradRunInfo& runInfo) {};
    __aicore__ inline void ProcessVector3Deter(DLIKGradRunInfo& runInfo) {};
};
} // namespace Dlikg
#endif
