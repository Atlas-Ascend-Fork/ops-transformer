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
 * \file grouped_matmul_antiquant_a8w4_msd_pre.h
 * \brief
 */

#ifndef ASCENDC_GROUPED_MATMUL_ANTIQUANT_A8W4_MSD_PRE_H
#define ASCENDC_GROUPED_MATMUL_ANTIQUANT_A8W4_MSD_PRE_H

#include "kernel_operator.h"
#ifdef GMM_ANTI_QUANT_A8W4_MSD
namespace GROUPED_MATMUL {
using namespace AscendC;
#define BUFFER_NUM_A8W4_PRE 1
constexpr int TWO = 2;
constexpr int EIGHT = 8;
constexpr size_t LEN_128 = 128; // 16bit operator
constexpr int DATA_BLOCK_SIZE_32 = 32;
constexpr uint32_t WITH_OFFSET = 1;

class GMMA8W4PreProcess {
public:
    __aicore__ inline GMMA8W4PreProcess(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR groupList, GM_ADDR workspace,
                                const GMMBaseParams& tilingData, TPipe* pipe);
    __aicore__ inline void Process();

private:
    TQue<QuePosition::VECIN, BUFFER_NUM_A8W4_PRE> vecInQueueX, vecInQueueXBak;
    TQue<QuePosition::VECOUT, BUFFER_NUM_A8W4_PRE> vecOutQueueA1;
    TQue<QuePosition::VECOUT, BUFFER_NUM_A8W4_PRE> vecOutQueueA2;
    TQue<QuePosition::VECOUT, BUFFER_NUM_A8W4_PRE> vecOutQueueA3;
    TQue<QuePosition::VECOUT, BUFFER_NUM_A8W4_PRE> vecOutQueue0F;
    TQue<QuePosition::VECIN, BUFFER_NUM_A8W4_PRE> vecInQueueG;
    TQue<QuePosition::VECIN, BUFFER_NUM_A8W4_PRE> vecInQueueGF;
    TQue<QuePosition::VECIN, BUFFER_NUM_A8W4_PRE> vecInWork;
    TQue<QuePosition::VECOUT, BUFFER_NUM_A8W4_PRE> vecOutQueueRowSum;
    TBuf<TPosition::VECCALC> tempBuff;

    LocalTensor<int8_t> xTensor;
    LocalTensor<half> xHighHalfTensor;
    LocalTensor<float> xHighFloatTensor;
    LocalTensor<half> xLowHalfTensor;
    LocalTensor<half> xLowHalfTensor2;
    LocalTensor<int4b_t> xHighI4Tensor;
    LocalTensor<int4b_t> xLowI4Tensor;
    LocalTensor<int16_t> xLowI16Tensor;
    LocalTensor<int64_t> groupListTensor;
    LocalTensor<float> groupListFTensor;
    LocalTensor<float> workTensor;
    LocalTensor<float> xRowSumTensor;

    GlobalTensor<int8_t> xGm;
    GlobalTensor<int8_t> yGm;
    GlobalTensor<int64_t> groupListGm;
    GlobalTensor<float> xRowSumGm;

    uint32_t m;
    uint32_t vK;
    uint32_t vKAlign;
    uint32_t totalGroup{0};
    uint32_t blockDim;
    uint32_t coreId;
    uint32_t currentNum;
    uint32_t startNum;
    uint32_t groupNum;
    uint32_t xRowSumRepeatNum;
    uint32_t withOffset;
    uint32_t quantGroupNum;
    uint32_t quantGroupSize;
};

__aicore__ inline void GMMA8W4PreProcess::Init(GM_ADDR x, GM_ADDR y, GM_ADDR groupList, GM_ADDR workspace,
                                               const GMMBaseParams& tilingData, TPipe* pipe)
{
    xGm.SetGlobalBuffer(GetTensorAddr<int8_t>(0, x));
    yGm.SetGlobalBuffer(GetTensorAddr<int8_t>(0, y));
    groupListGm.SetGlobalBuffer((__gm__ int64_t*)groupList);

    m = tilingData.m;
    vK = tilingData.k;
    withOffset = tilingData.withOffset;
    quantGroupNum = tilingData.quantGroupNum;
    quantGroupSize = vK / quantGroupNum;
    pipe->InitBuffer(vecInQueueX, BUFFER_NUM_A8W4_PRE, vK * sizeof(int8_t));    // 2KB
    pipe->InitBuffer(vecOutQueueA1, BUFFER_NUM_A8W4_PRE, vK * sizeof(int4b_t)); // 1KB
    pipe->InitBuffer(vecOutQueueA2, BUFFER_NUM_A8W4_PRE, vK * sizeof(int4b_t)); // 1KB
    pipe->InitBuffer(vecOutQueueA3, BUFFER_NUM_A8W4_PRE, vK * sizeof(half));    // 4 KB
    // xLowHalfTensor,xLowHalfTensor2 and xHighFloatTensor share the same buffer
    pipe->InitBuffer(tempBuff, vK * sizeof(float));

    constexpr int BUFFER_SIZE_256B = 128 * sizeof(int16_t);
    pipe->InitBuffer(vecOutQueue0F, BUFFER_NUM_A8W4_PRE, BUFFER_SIZE_256B); // 256 B
    groupNum = static_cast<uint32_t>(tilingData.groupNum);
    pipe->InitBuffer(vecInQueueG, BUFFER_NUM_A8W4_PRE,
                     Ceil(groupNum * sizeof(int64_t), DATA_BLOCK_SIZE_32) * DATA_BLOCK_SIZE_32);
    pipe->InitBuffer(vecInQueueGF, BUFFER_NUM_A8W4_PRE,
                     Ceil(groupNum * sizeof(float), DATA_BLOCK_SIZE_32) * DATA_BLOCK_SIZE_32);
    pipe->InitBuffer(vecInWork, BUFFER_NUM_A8W4_PRE, BUFFER_SIZE_256B * sizeof(float));

    if (withOffset == WITH_OFFSET) {
        xRowSumGm.SetGlobalBuffer((__gm__ float*)workspace);
        // Each group result occupies a 32-byte UB slot for the strided DataCopyPad.
        pipe->InitBuffer(vecOutQueueRowSum, BUFFER_NUM_A8W4_PRE, quantGroupNum * DATA_BLOCK_SIZE_32);
    }

    startNum = GetBlockIdx();
    blockDim = GetBlockNum() * GetTaskRation();
}

__aicore__ inline void GMMA8W4PreProcess::Process()
{
    constexpr int32_t MASK = 128;
    xTensor = vecInQueueX.AllocTensor<int8_t>();
    xHighI4Tensor = vecOutQueueA1.AllocTensor<int4b_t>();
    xLowI4Tensor = vecOutQueueA2.AllocTensor<int4b_t>();
    xHighHalfTensor = vecOutQueueA3.AllocTensor<half>();
    const uint32_t xLowHalfOffset = vK * sizeof(half);
    xLowHalfTensor = tempBuff.GetWithOffset<half>(xLowHalfOffset, 0);
    xLowHalfTensor2 = tempBuff.GetWithOffset<half>(xLowHalfOffset, xLowHalfOffset);
    xLowI16Tensor = vecOutQueue0F.AllocTensor<int16_t>();

    if (withOffset == WITH_OFFSET) {
        xHighFloatTensor = tempBuff.GetWithOffset<float>(vK * sizeof(float), 0);
        xRowSumTensor = vecOutQueueRowSum.AllocTensor<float>();
    }

    Duplicate(xLowI16Tensor, static_cast<int16_t>(0x0F0F), MASK); // get rid of high 4 bits in every int8

    const size_t LEN_VK = (vK / 2) / 128; // align to 128
    const size_t LAST_LEN_VK = (vK % 256) / 2;
    const half one_eight = static_cast<half>(0.0625);
    // 先计算要处理的group数
    groupListTensor = vecInQueueG.AllocTensor<int64_t>();
    groupListFTensor = vecInQueueGF.AllocTensor<float>();
    workTensor = vecInWork.AllocTensor<float>();
    DataCopyParams dataCopyParams{1, static_cast<uint16_t>(groupNum * sizeof(int64_t)), 0, 0};
    DataCopyPadParams padParams{false, 0, 0, 0};
    DataCopyPad(groupListTensor, groupListGm, dataCopyParams, padParams);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(groupListFTensor, groupListTensor, AscendC::RoundMode::CAST_ROUND, groupNum);
    PipeBarrier<PIPE_V>();
    ReduceSum(groupListFTensor, groupListFTensor, workTensor, groupNum);
    PipeBarrier<PIPE_V>();
    Cast(groupListTensor, groupListFTensor, AscendC::RoundMode::CAST_ROUND, 1);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    totalGroup = groupListTensor.GetValue(0);

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    if (withOffset == WITH_OFFSET) {
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    }
    for (uint32_t xloop = startNum; xloop < totalGroup; xloop += blockDim) {
        uint64_t startAddr = xloop * vK;
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        DataCopy(xTensor, xGm[startAddr], vK);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(xHighHalfTensor, xTensor, AscendC::RoundMode::CAST_NONE, vK);
        PipeBarrier<PIPE_V>();

        if (withOffset == WITH_OFFSET) {
            Cast(xHighFloatTensor, xHighHalfTensor, AscendC::RoundMode::CAST_NONE, vK);
            PipeBarrier<PIPE_V>();

            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
            constexpr uint32_t FLOATS_PER_BLOCK = DATA_BLOCK_SIZE_32 / sizeof(float);
            constexpr uint32_t FP32_ELEMENTS_PER_REPEAT = 64;
            constexpr uint32_t MAX_REDUCE_REPEATS = 255;
            if (quantGroupSize == FP32_ELEMENTS_PER_REPEAT && quantGroupNum <= MAX_REDUCE_REPEATS) {
                // Each repeat reduces one K group and preserves the 32-byte result slot.
                WholeReduceSum<float>(xRowSumTensor, xHighFloatTensor, FP32_ELEMENTS_PER_REPEAT, quantGroupNum,
                                      FLOATS_PER_BLOCK, 1, FP32_ELEMENTS_PER_REPEAT / FLOATS_PER_BLOCK);
                PipeBarrier<PIPE_V>();
            } else if ((quantGroupSize == FP32_ELEMENTS_PER_REPEAT * TWO ||
                        quantGroupSize == FP32_ELEMENTS_PER_REPEAT * TWO * TWO) &&
                       quantGroupNum <= MAX_REDUCE_REPEATS) {
                const uint8_t groupStride = static_cast<uint8_t>(quantGroupSize / FLOATS_PER_BLOCK);
                BinaryRepeatParams addParams{1, 1, 1, groupStride, groupStride, groupStride};
                // Fold chunks in the temporary FP32 buffer; INT4 splitting uses the original input tensors.
                for (uint32_t offset = FP32_ELEMENTS_PER_REPEAT; offset < quantGroupSize;
                     offset += FP32_ELEMENTS_PER_REPEAT) {
                    Add(xHighFloatTensor, xHighFloatTensor, xHighFloatTensor[offset], FP32_ELEMENTS_PER_REPEAT,
                        quantGroupNum, addParams);
                    PipeBarrier<PIPE_V>();
                }
                WholeReduceSum<float>(xRowSumTensor, xHighFloatTensor, FP32_ELEMENTS_PER_REPEAT, quantGroupNum,
                                      FLOATS_PER_BLOCK, 1, groupStride);
                PipeBarrier<PIPE_V>();
            } else {
                for (uint32_t quantGroupIdx = 0; quantGroupIdx < quantGroupNum; ++quantGroupIdx) {
                    ReduceSum(xRowSumTensor[quantGroupIdx * FLOATS_PER_BLOCK],
                              xHighFloatTensor[quantGroupIdx * quantGroupSize], workTensor, quantGroupSize);
                    PipeBarrier<PIPE_V>();
                }
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            // GM layout is [quantGroupNum, m], so adjacent group results are m floats apart.
            DataCopyExtParams xRowSumParams{static_cast<uint16_t>(quantGroupNum), static_cast<uint32_t>(sizeof(float)),
                                            0, static_cast<uint32_t>((m - 1) * sizeof(float)), 0};
            DataCopyPad(xRowSumGm[xloop], xRowSumTensor, xRowSumParams);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        }

        Muls(xHighHalfTensor, xHighHalfTensor, one_eight, vK);
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        Cast(xHighI4Tensor, xHighHalfTensor, AscendC::RoundMode::CAST_FLOOR, vK);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(yGm[startAddr], xHighI4Tensor.ReinterpretCast<int8_t>(), vK / 2); // 2: size int8 -> int4
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        And(xLowHalfTensor.ReinterpretCast<int16_t>(), xTensor.ReinterpretCast<int16_t>(), xLowI16Tensor, LEN_128,
            LEN_VK, {1, 1, 1, 8, 8, 0});
        if (LAST_LEN_VK > 0) {
            And(xLowHalfTensor[LEN_VK * LEN_128].ReinterpretCast<int16_t>(),
                xTensor[LEN_VK * LEN_128 * TWO].ReinterpretCast<int16_t>(), xLowI16Tensor, LAST_LEN_VK, 1,
                {1, 1, 1, 8, 8, 0});
        }
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        Cast(xLowHalfTensor2.ReinterpretCast<half>(), xLowHalfTensor.ReinterpretCast<int8_t>(),
             AscendC::RoundMode::CAST_NONE, vK);
        PipeBarrier<PIPE_V>();
        const half MINUS_EIGHT = static_cast<half>(-8); // shrink 0~15 to -8~7
        Adds(xHighHalfTensor, xLowHalfTensor2, MINUS_EIGHT, vK);
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        Cast(xLowI4Tensor, xHighHalfTensor.ReinterpretCast<half>(), AscendC::RoundMode::CAST_NONE, vK);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        DataCopy(yGm[startAddr + vK / TWO], xLowI4Tensor.ReinterpretCast<int8_t>(), vK / TWO);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    if (withOffset == WITH_OFFSET) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    }
    SyncAll<false>();
    vecInQueueX.FreeTensor(xTensor);
    vecOutQueueA1.FreeTensor(xHighI4Tensor);
    vecOutQueueA2.FreeTensor(xLowI4Tensor);
    vecOutQueueA3.FreeTensor(xHighHalfTensor);
    vecOutQueue0F.FreeTensor(xLowI16Tensor);
    vecInQueueG.FreeTensor(groupListTensor);
    vecInQueueGF.FreeTensor(groupListFTensor);
    vecInWork.FreeTensor(workTensor);
    if (withOffset == WITH_OFFSET) {
        vecOutQueueRowSum.FreeTensor(xRowSumTensor);
    }
}

} // namespace GROUPED_MATMUL
#endif
#endif
