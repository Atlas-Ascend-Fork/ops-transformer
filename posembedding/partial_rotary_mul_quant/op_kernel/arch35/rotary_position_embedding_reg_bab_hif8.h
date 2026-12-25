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
 * \file rotary_position_embedding_reg_bab.h
 * \brief
 */

#ifndef ROTARY_POSITION_EMBEDDING_REG_BAB_H_HIF8
#define ROTARY_POSITION_EMBEDDING_REG_BAB_H_HIF8

#include "partial_rotary_mul_quant_hif8_common.h"

namespace PartialRotaryMulQuantHiF8 {
using namespace AscendC::MicroAPI;
using namespace AscendC;

template <typename T, AscendC::RoundMode roundMode>
class RotaryPositionEmbeddingBAB {
public:
    __aicore__ inline RotaryPositionEmbeddingBAB(TPipe* pipe, const QuantRopeRegbaseTilingData* tiling)
        : pipe_(pipe),
          tilingData_(tiling){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR cos, GM_ADDR sin, GM_ADDR scale, GM_ADDR y);
    __aicore__ inline void Process();

private:
    constexpr static int32_t bufferNum = 2;
    const QuantRopeRegbaseTilingData* tilingData_;
    TPipe* pipe_;
    int64_t blockIdx_ = 0;
    int64_t dSplitCoef_ = 1;
    uint32_t dSplitSize_ = 0;
    uint32_t dAlign_ = 0;
    uint32_t dAlignNope_ = 0;
    int64_t bIdx_ = 0;
    int64_t sIdx_ = 0;
    int64_t bNum_ = 0;
    int64_t sNum_ = 0;
    int64_t ubFactorS_ = 0;
    int64_t ubFactorN_ = 0;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> cosGm_;
    GlobalTensor<T> sinGm_;
    GlobalTensor<uint8_t> yOutGm_;

    TQue<QuePosition::VECIN, bufferNum> nopeInQue_;
    TQue<QuePosition::VECIN, bufferNum> ropeInQue_;
    TQue<QuePosition::VECIN, bufferNum> cosInQue_;
    TQue<QuePosition::VECIN, bufferNum> sinInQue_;
    TQue<QuePosition::VECOUT, 1> nopeOutQue_;
    TQue<QuePosition::VECOUT, 1> ropeOutQue_;

private:
    uint32_t dAlignH8_ = 0;
    uint32_t dAlignH8Nope_ = 0;
    uint32_t sliceAlign_ = 0;
    TBuf<TPosition::VECCALC> scaleBuffer_;
    float scale_ = 1.0f;
    __aicore__ inline void PrePareParams();
    __aicore__ inline void ProcessNLoop(const int64_t bIdx, const int64_t sIdx, const int64_t currSNum);
    __aicore__ inline void ProcessN(const LocalTensor<T>& sinTensor, const LocalTensor<T>& cosTensor,
                                    const int64_t bIdx, const int64_t sIdx, const int64_t currSNum);
    __aicore__ inline void CopyInNope(LocalTensor<T>& xTensor, int64_t offset, int64_t currSNum, int64_t currDNum);
    __aicore__ inline void CopyInRope(LocalTensor<T>& xTensor, int64_t offset, int64_t currSNum, int64_t currDNum);
    __aicore__ inline void QuantizeNopeRegion(LocalTensor<T>& xTensor, LocalTensor<uint8_t>& nopeUb, int64_t totalRows,
                                              int64_t sliceStart);
    __aicore__ inline void ComputeAndQuantizeRope(LocalTensor<T>& xTensor, LocalTensor<uint8_t>& ropeUb,
                                                  const LocalTensor<T>& sinTensor, const LocalTensor<T>& cosTensor,
                                                  int64_t currSNum, int64_t currDNum, int64_t sliceLen);
    __aicore__ inline void CopyOutRegion(TQue<QuePosition::VECOUT, 1>& outQueue, LocalTensor<uint8_t>& srcUb,
                                         int64_t offset, int64_t currSNum, int64_t currDNum, int64_t dAlignH8,
                                         int64_t dCount, int64_t dStart);
};

template <typename T, AscendC::RoundMode roundMode>
__aicore__ inline void RotaryPositionEmbeddingBAB<T, roundMode>::Init(GM_ADDR x, GM_ADDR cos, GM_ADDR sin,
                                                                      GM_ADDR scale, GM_ADDR y)
{
    scale_ = LoadHiFloat8Scale(scale, tilingData_->hasScale, tilingData_->scale, pipe_, scaleBuffer_);
    this->blockIdx_ = GetBlockIdx();
    if (tilingData_->rotaryMode == static_cast<int64_t>(RotaryPosEmbeddingMode::HALF) ||
        tilingData_->rotaryMode == static_cast<int64_t>(RotaryPosEmbeddingMode::DEEPSEEK_INTERLEAVE)) {
        this->dSplitCoef_ = HALF_INTERLEAVE_COEF;
    } else if (tilingData_->rotaryMode == static_cast<int64_t>(RotaryPosEmbeddingMode::QUARTER)) {
        this->dSplitCoef_ = QUARTER_MODE_COEF;
    }
    this->dSplitSize_ = tilingData_->sliceLength / dSplitCoef_ * sizeof(T);
    this->dAlign_ = ops::CeilAlign<uint32_t>(static_cast<uint32_t>(tilingData_->D), BLOCK_TYPE_SIZE / sizeof(T));
    this->dAlignNope_ = ops::CeilAlign<uint32_t>(
        static_cast<uint32_t>(tilingData_->sliceStart == 0 ? 1 : tilingData_->sliceStart), BLOCK_TYPE_SIZE / sizeof(T));
    this->dAlignH8_ =
        ops::CeilAlign<uint32_t>(static_cast<uint32_t>(tilingData_->sliceLength / dSplitCoef_), BLOCK_TYPE_SIZE) *
        static_cast<uint32_t>(dSplitCoef_);
    this->dAlignH8Nope_ =
        ops::CeilAlign<uint32_t>(static_cast<uint32_t>(tilingData_->sliceStart == 0 ? 1 : tilingData_->sliceStart),
                                 BLOCK_TYPE_SIZE / sizeof(uint8_t));
    this->sliceAlign_ = ops::CeilAlign<uint32_t>(static_cast<uint32_t>(tilingData_->sliceLength / dSplitCoef_),
                                                 BLOCK_TYPE_SIZE / sizeof(T)) *
                        static_cast<uint32_t>(dSplitCoef_);
    ubFactorN_ = tilingData_->ubFactorN;
    ubFactorS_ = tilingData_->ubFactorS;
    this->xGm_.SetGlobalBuffer((__gm__ T*)x);
    this->cosGm_.SetGlobalBuffer((__gm__ T*)cos);
    this->sinGm_.SetGlobalBuffer((__gm__ T*)sin);
    this->yOutGm_.SetGlobalBuffer((__gm__ uint8_t*)y);
    this->pipe_->InitBuffer(nopeInQue_, bufferNum, ubFactorS_ * ubFactorN_ * dAlignNope_ * sizeof(T));
    this->pipe_->InitBuffer(ropeInQue_, bufferNum, ubFactorS_ * ubFactorN_ * sliceAlign_ * sizeof(T));
    this->pipe_->InitBuffer(cosInQue_, bufferNum, ubFactorS_ * sliceAlign_ * sizeof(T));
    this->pipe_->InitBuffer(sinInQue_, bufferNum, ubFactorS_ * sliceAlign_ * sizeof(T));
    this->pipe_->InitBuffer(nopeOutQue_, 1, ubFactorS_ * ubFactorN_ * dAlignH8Nope_ * sizeof(uint8_t));
    this->pipe_->InitBuffer(ropeOutQue_, 1, ubFactorS_ * ubFactorN_ * dAlignH8_ * sizeof(uint8_t));
}

template <typename T, AscendC::RoundMode roundMode>
__aicore__ inline void RotaryPositionEmbeddingBAB<T, roundMode>::PrePareParams()
{
    bIdx_ = blockIdx_ % tilingData_->blockNumB;
    sIdx_ = blockIdx_ / tilingData_->blockNumB;
    bNum_ = tilingData_->blockFactorB;
    sNum_ = tilingData_->blockFactorS;
    if (bIdx_ == tilingData_->blockNumB - 1 && tilingData_->B % tilingData_->blockFactorB != 0) {
        bNum_ = tilingData_->B % tilingData_->blockFactorB;
    }
    if (sIdx_ == tilingData_->blockNumS - 1 && tilingData_->S % tilingData_->blockFactorS != 0) {
        sNum_ = tilingData_->S % tilingData_->blockFactorS;
    }
}

template <typename T, AscendC::RoundMode roundMode>
__aicore__ inline void RotaryPositionEmbeddingBAB<T, roundMode>::Process()
{
    PrePareParams();
    int64_t bIdxStart = bIdx_ * tilingData_->blockFactorB;
    for (int64_t bIdx = bIdxStart; bIdx < bIdxStart + bNum_; bIdx++) {
        int64_t sIdxStart = sIdx_ * tilingData_->blockFactorS;
        int64_t sLoopCnt = ops::CeilDiv(sNum_, ubFactorS_);
        for (int64_t loopIdx = 0; loopIdx < sLoopCnt; loopIdx++) {
            int64_t currSNum = (loopIdx != sLoopCnt - 1) ? ubFactorS_ : sNum_ - loopIdx * ubFactorS_;
            ProcessNLoop(bIdx, sIdxStart + loopIdx * ubFactorS_, currSNum);
        }
    }
}

template <typename T, AscendC::RoundMode roundMode>
__aicore__ inline void RotaryPositionEmbeddingBAB<T, roundMode>::ProcessNLoop(const int64_t bIdx, const int64_t sIdx,
                                                                              const int64_t currSNum)
{
    LocalTensor<T> sinTensor = sinInQue_.AllocTensor<T>();
    LocalTensor<T> cosTensor = cosInQue_.AllocTensor<T>();
    int64_t offset = sIdx * tilingData_->sliceLength;
    DataCopyExtParams copyParams{
        static_cast<uint16_t>(currSNum * dSplitCoef_), dSplitSize_, 0,
        static_cast<uint32_t>((sliceAlign_ - tilingData_->sliceLength) * sizeof(T) / dSplitCoef_ / ops::BLOCK_BYTES),
        0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(sinTensor, sinGm_[offset], copyParams, padParams);
    DataCopyPad(cosTensor, cosGm_[offset], copyParams, padParams);
    sinInQue_.EnQue(sinTensor);
    cosInQue_.EnQue(cosTensor);
    sinTensor = sinInQue_.DeQue<T>();
    cosTensor = cosInQue_.DeQue<T>();
    ProcessN(sinTensor, cosTensor, bIdx, sIdx, currSNum);
    sinInQue_.FreeTensor(sinTensor);
    cosInQue_.FreeTensor(cosTensor);
}

template <typename T, AscendC::RoundMode roundMode>
__aicore__ inline void RotaryPositionEmbeddingBAB<T, roundMode>::ProcessN(const LocalTensor<T>& sinTensor,
                                                                          const LocalTensor<T>& cosTensor,
                                                                          const int64_t bIdx, const int64_t sIdx,
                                                                          const int64_t currSNum)
{
    int64_t baseOffset = (bIdx * tilingData_->S + sIdx) * tilingData_->N * tilingData_->D;
    int64_t sliceStart = tilingData_->sliceStart;
    int64_t sliceLen = tilingData_->sliceLength;
    for (uint32_t idxN = 0; idxN < tilingData_->ubLoopNumN; idxN++) {
        int64_t currDNum = (idxN == tilingData_->ubLoopNumN - 1) ? tilingData_->ubTailFactorN : ubFactorN_;
        int64_t offset = baseOffset + idxN * ubFactorN_ * tilingData_->D;
        int64_t totalRows = currSNum * currDNum;

        LocalTensor<T> nopeTensor = nopeInQue_.AllocTensor<T>();
        LocalTensor<T> ropeTensor = ropeInQue_.AllocTensor<T>();
        CopyInNope(nopeTensor, offset, currSNum, currDNum);
        CopyInRope(ropeTensor, offset, currSNum, currDNum);
        nopeInQue_.EnQue(nopeTensor);
        ropeInQue_.EnQue(ropeTensor);
        nopeTensor = nopeInQue_.DeQue<T>();
        ropeTensor = ropeInQue_.DeQue<T>();

        LocalTensor<uint8_t> nopeUb = nopeOutQue_.AllocTensor<uint8_t>();
        QuantizeNopeRegion(nopeTensor, nopeUb, totalRows, sliceStart);
        CopyOutRegion(nopeOutQue_, nopeUb, offset, currSNum, currDNum, dAlignH8Nope_, sliceStart, 0);

        LocalTensor<uint8_t> ropeUb = ropeOutQue_.AllocTensor<uint8_t>();
        ComputeAndQuantizeRope(ropeTensor, ropeUb, sinTensor, cosTensor, currSNum, currDNum, sliceLen);
        CopyOutRegion(ropeOutQue_, ropeUb, offset, currSNum, currDNum, dAlignH8_, sliceLen, sliceStart);

        nopeInQue_.FreeTensor(nopeTensor);
        ropeInQue_.FreeTensor(ropeTensor);
    }
}

template <typename T, AscendC::RoundMode roundMode>
__aicore__ inline void RotaryPositionEmbeddingBAB<T, roundMode>::CopyInNope(LocalTensor<T>& xTensor, int64_t offset,
                                                                            int64_t currSNum, int64_t currDNum)
{
    int64_t sliceStart = tilingData_->sliceStart;
    DataCopyExtParams copyInParams{static_cast<uint16_t>(currSNum * currDNum),
                                   static_cast<uint32_t>(sliceStart * sizeof(T)),
                                   static_cast<uint32_t>((tilingData_->D - sliceStart) * sizeof(T)),
                                   static_cast<uint32_t>((dAlignNope_ - sliceStart) * sizeof(T) / ops::BLOCK_BYTES), 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    if (tilingData_->sliceStart != 0) {
        DataCopyPad(xTensor, xGm_[offset], copyInParams, padParams);
    }
}

template <typename T, AscendC::RoundMode roundMode>
__aicore__ inline void RotaryPositionEmbeddingBAB<T, roundMode>::CopyInRope(LocalTensor<T>& xTensor, int64_t offset,
                                                                            int64_t currSNum, int64_t currDNum)
{
    int64_t sliceStart = tilingData_->sliceStart;
    int64_t sliceLen = tilingData_->sliceLength;
    int64_t parts =
        tilingData_->rotaryMode == static_cast<int64_t>(RotaryPosEmbeddingMode::DEEPSEEK_INTERLEAVE) ? 1 : dSplitCoef_;
    int64_t segmentLen = sliceLen / parts;
    int64_t segmentAlign = ops::CeilAlign<int64_t>(segmentLen * sizeof(T), ops::BLOCK_BYTES);

    DataCopyExtParams copyInParams{
        static_cast<uint16_t>(currSNum * currDNum), static_cast<uint32_t>(segmentLen * sizeof(T)),
        static_cast<uint32_t>((tilingData_->D - segmentLen) * sizeof(T)),
        static_cast<uint32_t>((sliceAlign_ * sizeof(T) - segmentAlign) / ops::BLOCK_BYTES), 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    for (int64_t segment = 0; segment < parts; ++segment) {
        DataCopyPad(xTensor[segment * sliceAlign_ / parts],
                    xGm_[static_cast<uint64_t>(offset) + static_cast<uint64_t>(sliceStart + segment * segmentLen)],
                    copyInParams, padParams);
    }
}

template <typename T, AscendC::RoundMode roundMode>
__aicore__ inline void RotaryPositionEmbeddingBAB<T, roundMode>::QuantizeNopeRegion(LocalTensor<T>& xTensor,
                                                                                    LocalTensor<uint8_t>& nopeUb,
                                                                                    int64_t totalRows,
                                                                                    int64_t sliceStart)
{
    LocalTensor<hifloat8_t> nopeH8 = nopeUb.template ReinterpretCast<hifloat8_t>();
    __local_mem__ hifloat8_t* nopeAddr = (__local_mem__ hifloat8_t*)nopeH8.GetPhyAddr();
    __local_mem__ T* inAddr = (__local_mem__ T*)xTensor.GetPhyAddr();
    uint16_t nopeLoop = ops::CeilDiv(static_cast<int32_t>(sliceStart), static_cast<int32_t>(VL_FLOAT32_SIZE));
    uint16_t rows = static_cast<uint16_t>(totalRows);
    __VEC_SCOPE__
    {
        RegTensor<float> xReg;
        RegTensor<hifloat8_t> h8Tmp;
        MaskReg preg;
        for (uint16_t i = 0; i < rows; i++) {
            uint32_t sreg = static_cast<uint32_t>(sliceStart);
            for (uint16_t j = 0; j < nopeLoop; j++) {
                preg = UpdateMask<float>(sreg);
                ops::LoadOneTensorForDtypeT<T>(inAddr, xReg, preg, i * dAlignNope_ + j * VL_FLOAT32_SIZE);
                Muls(xReg, xReg, scale_, preg);
                Cast<hifloat8_t, float, Hif8CastTrait<roundMode>>(h8Tmp, xReg, preg);
                DataCopy<hifloat8_t, AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
                    nopeAddr + i * dAlignH8Nope_ + j * VL_FLOAT32_SIZE, h8Tmp, preg);
            }
        }
    }
    nopeOutQue_.template EnQue(nopeUb);
}

template <typename T, AscendC::RoundMode roundMode>
__aicore__ inline void RotaryPositionEmbeddingBAB<T, roundMode>::ComputeAndQuantizeRope(
    LocalTensor<T>& xTensor, LocalTensor<uint8_t>& ropeUb, const LocalTensor<T>& sinTensor,
    const LocalTensor<T>& cosTensor, int64_t currSNum, int64_t currDNum, int64_t sliceLen)
{
    __local_mem__ T* inAddr = (__local_mem__ T*)xTensor.GetPhyAddr();
    __local_mem__ T* sinAddr = (__local_mem__ T*)sinTensor.GetPhyAddr();
    __local_mem__ T* cosAddr = (__local_mem__ T*)cosTensor.GetPhyAddr();
    if (tilingData_->rotaryMode == static_cast<int64_t>(RotaryPosEmbeddingMode::HALF)) {
        HalfAlignVF<T, roundMode>(sinAddr, cosAddr, inAddr, ropeUb, sliceLen, sliceAlign_, sliceAlign_, dAlignH8_,
                                  currSNum, currDNum, scale_);
    } else if (tilingData_->rotaryMode == static_cast<int64_t>(RotaryPosEmbeddingMode::INTERLEAVE)) {
        InterleaveModeVF<T, roundMode>(sinAddr, cosAddr, inAddr, ropeUb, sliceLen, sliceAlign_, sliceAlign_, dAlignH8_,
                                       currSNum, currDNum, scale_);
    } else if (tilingData_->rotaryMode == static_cast<int64_t>(RotaryPosEmbeddingMode::QUARTER)) {
        QuarterAlignVF<T, roundMode>(sinAddr, cosAddr, inAddr, ropeUb, sliceLen, sliceAlign_, sliceAlign_, dAlignH8_,
                                     currSNum, currDNum, scale_);
    } else {
        DeepSeekInterleaveModeVF<T, roundMode>(sinAddr, cosAddr, inAddr, ropeUb, sliceLen, sliceAlign_, sliceAlign_,
                                               dAlignH8_, currSNum, currDNum, scale_);
    }
    ropeOutQue_.template EnQue(ropeUb);
}

template <typename T, AscendC::RoundMode roundMode>
__aicore__ inline void RotaryPositionEmbeddingBAB<T, roundMode>::CopyOutRegion(TQue<QuePosition::VECOUT, 1>& outQueue,
                                                                               LocalTensor<uint8_t>& srcUb,
                                                                               int64_t offset, int64_t currSNum,
                                                                               int64_t currDNum, int64_t dAlignH8,
                                                                               int64_t dCount, int64_t dStart)
{
    srcUb = outQueue.template DeQue<uint8_t>();
    int64_t parts = dStart == tilingData_->sliceStart && dCount == tilingData_->sliceLength ? dSplitCoef_ : 1;
    int64_t segmentLen = dCount / parts;
    int64_t segmentAlign = ops::CeilAlign<int64_t>(segmentLen, ops::BLOCK_BYTES);
    DataCopyExtParams copyOutParams{
        static_cast<uint16_t>(currSNum * currDNum), static_cast<uint32_t>(segmentLen * sizeof(uint8_t)),
        static_cast<uint32_t>((dAlignH8 - segmentAlign) * sizeof(uint8_t) / ops::BLOCK_BYTES),
        static_cast<uint32_t>((tilingData_->D - segmentLen) * sizeof(uint8_t)), 0};
    for (int64_t segment = 0; dCount != 0 && segment < parts; ++segment) {
        DataCopyPad(yOutGm_[static_cast<uint64_t>(offset) + static_cast<uint64_t>(dStart + segment * segmentLen)],
                    srcUb[segment * dAlignH8 / parts], copyOutParams);
    }
    outQueue.FreeTensor(srcUb);
}

} // namespace PartialRotaryMulQuantHiF8
#endif // ROTARY_POSITION_EMBEDDING_REG_BAB_H
