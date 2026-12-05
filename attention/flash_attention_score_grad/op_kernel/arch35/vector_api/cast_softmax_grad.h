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
 * \file cast_softmax_grad.h
 */
#ifndef CAST_SOFTMAX_GRAD_
#define CAST_SOFTMAX_GRAD_
#include "../flash_attention_score_grad_common.h"
#include "./vf_softmax_grad_front_cast.h"
#include "./vf_anti_quant_softmax_grad_front_cast.h"

using namespace commondef;

template <typename T1>
__aicore__ inline DataCopyPadExtParams<T1> GradPadParams(const FagConstInfo& info)
{
    return {true, 0, static_cast<uint8_t>(info.dAlignToBlock - info.commonConstInfo.dSizeV), 0};
}

template <typename T1>
__aicore__ inline DataCopyExtParams GradCopyParams(int32_t rows, int64_t width, int64_t stride, uint32_t dstStride)
{
    return {static_cast<uint16_t>(rows), static_cast<uint32_t>(width * sizeof(T1)), static_cast<uint32_t>(stride),
            dstStride, 0};
}

template <const uint32_t VECTOR_BASEM, typename S>
__aicore__ inline int64_t GetSoftmaxGradRowOffset(FagRunInfo& runInfo, int32_t loopIdx, int32_t loopSize, S stride)
{
    return runInfo.commonRunInfo.s1oIdx * VECTOR_BASEM * CV_CORE_RATIO * stride +
           runInfo.commonRunInfo.firstHalfS1RealSize * GetSubBlockIdx() * stride + loopIdx * loopSize * stride;
}

template <typename T1, uint32_t HEAD_DIM_ALIGN, bool IS_D_NO_EQUAL>
__aicore__ inline void ClearSoftmaxGradPadding(LocalTensor<T1>& yTensor, LocalTensor<T1>& dxTensor, int32_t curLoopSize)
{
    if constexpr (IS_D_NO_EQUAL) {
        Duplicate<T1>(yTensor, 0, curLoopSize * HEAD_DIM_ALIGN);
        Duplicate<T1>(dxTensor, 0, curLoopSize * HEAD_DIM_ALIGN);
        SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2)));
        WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2)));
    }
}

template <typename T1, typename T2, const uint32_t VECTOR_BASEM = 64, const uint32_t HEAD_DIM_ALIGN = 128,
          const bool IS_D_NO_EQUAL = false>
__aicore__ inline void CopyInSoftmaxGrad(FagConstInfo& constInfo, FagRunInfo& runInfo, int32_t loopIdx,
                                         int32_t curLoopSize, int32_t loopSize, TQue<QuePosition::VECIN, 1>& yInQue,
                                         TQue<QuePosition::VECIN, 1>& dxInQue, GlobalTensor<T1>& dxGm,
                                         GlobalTensor<T1>& yGm)
{
    const auto& dims = constInfo.commonConstInfo;
    const auto& tile = runInfo.commonRunInfo;
    int64_t srcGmOffset = 0;
    int64_t srcGapBytes = 0;
    int64_t bOffset = 0;
    int64_t n2Offset = 0;
    int64_t gOffset = 0;
    int64_t s1Offset = 0;
    if (dims.layoutType == BNGSD) {
        bOffset = tile.boIdx * dims.n2GS1Dv;
        n2Offset = tile.n2oIdx * dims.gS1Dv;
        gOffset = tile.goIdx * dims.s1Dv;
        s1Offset = GetSoftmaxGradRowOffset<VECTOR_BASEM>(runInfo, loopIdx, loopSize, dims.dSizeV);
    } else if (dims.layoutType == SBNGD) {
        s1Offset = GetSoftmaxGradRowOffset<VECTOR_BASEM>(runInfo, loopIdx, loopSize, dims.bN2GDv);
        bOffset = tile.boIdx * dims.n2GDv;
        n2Offset = tile.n2oIdx * dims.gDv;
        gOffset = tile.goIdx * dims.dSizeV;
        srcGapBytes = (dims.bN2GDv - dims.dSizeV) * sizeof(T1);
    } else if (dims.layoutType == BSNGD) {
        bOffset = tile.boIdx * dims.n2GS1Dv;
        s1Offset = GetSoftmaxGradRowOffset<VECTOR_BASEM>(runInfo, loopIdx, loopSize, dims.n2GDv);
        n2Offset = tile.n2oIdx * dims.gDv;
        gOffset = tile.goIdx * dims.dSizeV;
        srcGapBytes = (dims.n2GDv - dims.dSizeV) * sizeof(T1);
    } else if (dims.layoutType == TND) {
        int64_t tndS1PrefixSum = (tile.boIdx == 0 ? 0 : ((__gm__ int64_t*)constInfo.seqS1_addr)[tile.boIdx - 1]);
        bOffset = tndS1PrefixSum * dims.n2G * dims.dSizeV;
        s1Offset = GetSoftmaxGradRowOffset<VECTOR_BASEM>(runInfo, loopIdx, loopSize, dims.n2GDv);
        gOffset = tile.goIdx * dims.dSizeV;
        n2Offset = tile.n2oIdx * dims.gDv;
        srcGapBytes = (dims.n2GDv - dims.dSizeV) * sizeof(T1);
    }
    srcGmOffset = bOffset + n2Offset + gOffset + s1Offset;

    LocalTensor<T1> yTensor = yInQue.AllocTensor<T1>();
    LocalTensor<T1> dxTensor = dxInQue.AllocTensor<T1>();

    ClearSoftmaxGradPadding<T1, HEAD_DIM_ALIGN, IS_D_NO_EQUAL>(yTensor, dxTensor, curLoopSize);

    uint32_t dstGapBlocks = (HEAD_DIM_ALIGN - constInfo.dAlignToBlock) * sizeof(T1) / 32;
    DataCopyPad(dxTensor, dxGm[srcGmOffset], GradCopyParams<T1>(curLoopSize, dims.dSizeV, srcGapBytes, dstGapBlocks),
                GradPadParams<T1>(constInfo));
    DataCopyPad(yTensor, yGm[srcGmOffset], GradCopyParams<T1>(curLoopSize, dims.dSizeV, srcGapBytes, dstGapBlocks),
                GradPadParams<T1>(constInfo));

    yInQue.EnQue(yTensor);
    dxInQue.EnQue(dxTensor);
}

template <typename T1, typename T2, const uint32_t VECTOR_BASEM = 64, const uint32_t HEAD_DIM_ALIGN = 128>
__aicore__ inline void CalculateCastSoftmaxGrad(FagConstInfo& constInfo, int32_t curLoopSize,
                                                TQue<QuePosition::VECIN, 1>& yInQue,
                                                TQue<QuePosition::VECIN, 1>& dxInQue, const LocalTensor<T2>& dstTensor)
{
    LocalTensor<T1> yTensor = yInQue.DeQue<T1>();
    LocalTensor<T1> dxTensor = dxInQue.DeQue<T1>();
    if constexpr (HEAD_DIM_ALIGN <= 256) {
        AscendC::MySoftmaxGradFrontCast<T1, T2, HEAD_DIM_ALIGN, HEAD_DIM_ALIGN>(dstTensor, yTensor, dxTensor,
                                                                                curLoopSize, constInfo.dAlignToBlock);
    } else if (IsSameType<T1, float>::value && constInfo.dAlignToBlock <= 320) {
        AscendC::MySoftmaxGradFrontCast<T1, T2, 320, HEAD_DIM_ALIGN>(dstTensor, yTensor, dxTensor, curLoopSize,
                                                                     constInfo.dAlignToBlock);
    } else if (constInfo.dAlignToBlock <= 384) {
        AscendC::MySoftmaxGradFrontCast<T1, T2, 384, HEAD_DIM_ALIGN>(dstTensor, yTensor, dxTensor, curLoopSize,
                                                                     constInfo.dAlignToBlock);
    } else if (IsSameType<T1, float>::value && constInfo.dAlignToBlock <= 448) {
        AscendC::MySoftmaxGradFrontCast<T1, T2, 448, HEAD_DIM_ALIGN>(dstTensor, yTensor, dxTensor, curLoopSize,
                                                                     constInfo.dAlignToBlock);
    } else if (constInfo.dAlignToBlock <= 512) {
        AscendC::MySoftmaxGradFrontCast<T1, T2, 512, HEAD_DIM_ALIGN>(dstTensor, yTensor, dxTensor, curLoopSize,
                                                                     constInfo.dAlignToBlock);
    } else if (IsSameType<T1, float>::value && constInfo.dAlignToBlock <= 576) {
        AscendC::MySoftmaxGradFrontCast<T1, T2, 576, HEAD_DIM_ALIGN>(dstTensor, yTensor, dxTensor, curLoopSize,
                                                                     constInfo.dAlignToBlock);
    } else if (constInfo.dAlignToBlock <= 640) {
        AscendC::MySoftmaxGradFrontCast<T1, T2, 640, HEAD_DIM_ALIGN>(dstTensor, yTensor, dxTensor, curLoopSize,
                                                                     constInfo.dAlignToBlock);
    } else if (IsSameType<T1, float>::value && constInfo.dAlignToBlock <= 704) {
        AscendC::MySoftmaxGradFrontCast<T1, T2, 704, HEAD_DIM_ALIGN>(dstTensor, yTensor, dxTensor, curLoopSize,
                                                                     constInfo.dAlignToBlock);
    } else {
        AscendC::MySoftmaxGradFrontCast<T1, T2, HEAD_DIM_ALIGN, HEAD_DIM_ALIGN>(dstTensor, yTensor, dxTensor,
                                                                                curLoopSize, constInfo.dAlignToBlock);
    }
    yInQue.FreeTensor(yTensor);
    dxInQue.FreeTensor(dxTensor);
}

#endif
