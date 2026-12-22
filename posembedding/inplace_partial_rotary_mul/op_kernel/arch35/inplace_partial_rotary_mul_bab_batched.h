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
 * \file inplace_partial_rotary_mul_bab_batched.h
 * \brief HALF-only BAB (cos/sin broadcast over B and N) implementation for TilingKey 20020.
 *        cos/sin are loaded once per S chunk and stay resident across the whole B loop; X/Y rows are
 *        moved in batches of ubFactorB B-rows (one DataCopyPad per batch and half). When the slice
 *        is block aligned the two half-width copies are merged into one. The numeric path is the
 *        existing HalfAlignVF.
 */

#ifndef INPLACE_PARTIAL_ROTARY_MUL_BAB_BATCHED_H
#define INPLACE_PARTIAL_ROTARY_MUL_BAB_BATCHED_H

#include "inplace_partial_rotary_mul_arpe_common.h"

namespace InplacePartialRotaryMul {
using namespace AscendC;

template <typename T>
class RotaryPositionEmbeddingBABBatched {
public:
    __aicore__ inline RotaryPositionEmbeddingBABBatched(TPipe* pipe, const InplacePartialRopeRegbaseTilingData* tiling)
        : pipe_(pipe),
          tilingData_(tiling){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR cos, GM_ADDR sin, GM_ADDR y);
    __aicore__ inline void Process();

private:
    constexpr static int32_t BUFFER_NUM = 2;
    constexpr static int64_t MERGED_COPY_ALIGN_BYTES = 128;
    const InplacePartialRopeRegbaseTilingData* tilingData_;
    TPipe* pipe_;
    int64_t blockIdx_ = 0;
    int64_t dSplitCoef_ = HALF_INTERLEAVE_COEF;
    int64_t dAlign_ = 0;
    int64_t halfLength_ = 0;
    int64_t halfStride_ = 0;
    int64_t ubGap_ = 0;
    int64_t bIdx_ = 0;
    int64_t sIdx_ = 0;
    int64_t bNum_ = 0;
    int64_t sNum_ = 0;
    int64_t ubFactorS_ = 1;
    int64_t ubFactorN_ = 1;
    int64_t ubFactorB_ = 1;
    int64_t sStart_ = 0;
    int64_t bStart_ = 0;
    bool mergedHalfCopy_ = false;
    bool batchCopy_ = false;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> cosGm_;
    GlobalTensor<T> sinGm_;
    GlobalTensor<T> yOutGm_;

    TQue<QuePosition::VECIN, BUFFER_NUM> xInQue_;
    TQue<QuePosition::VECIN, 1> cosInQue_;
    TQue<QuePosition::VECIN, 1> sinInQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> yOutQue_;

private:
    __aicore__ inline void PrePareParams();
    __aicore__ inline void CopyInCosSin(const LocalTensor<T>& cosTensor, const LocalTensor<T>& sinTensor,
                                        const int64_t sBase, const uint32_t currSNum);
    __aicore__ inline void ProcessBatch(const LocalTensor<T>& sinTensor, const LocalTensor<T>& cosTensor,
                                        const int64_t bBase, const uint32_t currB, const int64_t sBase,
                                        const uint32_t currSNum);
    __aicore__ inline void ProcessBatchOneB(const LocalTensor<T>& sinTensor, const LocalTensor<T>& cosTensor,
                                            const int64_t bIdx, const int64_t sBase, const uint32_t currSNum);
    __aicore__ inline void CopyInRows(const LocalTensor<T>& xTensor, const int64_t gmOffset, const int64_t ubOffset,
                                      const uint32_t rows);
    __aicore__ inline void CopyOutRows(const LocalTensor<T>& yTensor, const int64_t gmOffset, const int64_t ubOffset,
                                       const uint32_t rows);
    __aicore__ inline void CopyInX(const LocalTensor<T>& xTensor, const int64_t bBase, const uint32_t currB,
                                   const int64_t sBase, const uint32_t currSNum, const int64_t idxN,
                                   const uint32_t currNNum);
    __aicore__ inline void CopyOutY(const LocalTensor<T>& yTensor, const int64_t bBase, const uint32_t currB,
                                    const int64_t sBase, const uint32_t currSNum, const int64_t idxN,
                                    const uint32_t currNNum);
    __aicore__ inline void Compute(const LocalTensor<T>& sinTensor, const LocalTensor<T>& cosTensor,
                                   const LocalTensor<T>& inTensor, const LocalTensor<T>& outTensor,
                                   const uint32_t currSNum, const uint32_t currNNum);
};

template <typename T>
__aicore__ inline void RotaryPositionEmbeddingBABBatched<T>::Init(GM_ADDR x, GM_ADDR cos, GM_ADDR sin, GM_ADDR y)
{
    this->blockIdx_ = GetBlockIdx();
    this->dAlign_ =
        ops::CeilAlign<int64_t>(tilingData_->sliceLength / dSplitCoef_, BLOCK_TYPE_SIZE / sizeof(T)) * dSplitCoef_;
    ubFactorN_ = tilingData_->ubFactorN;
    ubFactorS_ = tilingData_->ubFactorS;
    if (ubFactorS_ < 1) {
        ubFactorS_ = 1;
    }
    if (ubFactorN_ < 1) {
        ubFactorN_ = 1;
    }
    ubFactorB_ = tilingData_->ubFactorB;
    if (ubFactorB_ < 1) {
        ubFactorB_ = 1;
    }
    // A single descriptor can only cover several B rows when every N head of a row is moved at once.
    batchCopy_ = (ubFactorB_ > 1) && (tilingData_->ubLoopNumN == 1);
    if (!batchCopy_) {
        ubFactorB_ = 1;
    }
    halfLength_ = tilingData_->sliceLength / HALF_INTERLEAVE_COEF;
    halfStride_ = dAlign_ / HALF_INTERLEAVE_COEF;
    ubGap_ =
        (dAlign_ * sizeof(T) - ops::CeilAlign<int64_t>(halfLength_ * sizeof(T), BLOCK_TYPE_SIZE)) / BLOCK_TYPE_SIZE;
    // A 128B-aligned slice start keeps the merged block inside one 128B
    // transaction; non-128B-aligned starts (e.g. 448B) regress MTE2/MTE3.
    mergedHalfCopy_ = (static_cast<int64_t>(tilingData_->sliceLength * sizeof(T)) % BLOCK_TYPE_SIZE == 0) &&
                      (dAlign_ == tilingData_->sliceLength) &&
                      (static_cast<int64_t>(tilingData_->sliceStart * sizeof(T)) % MERGED_COPY_ALIGN_BYTES == 0);
    this->xGm_.SetGlobalBuffer((__gm__ T*)x);
    this->cosGm_.SetGlobalBuffer((__gm__ T*)cos);
    this->sinGm_.SetGlobalBuffer((__gm__ T*)sin);
    this->yOutGm_.SetGlobalBuffer((__gm__ T*)y);
    const int64_t xBytes = ubFactorB_ * ubFactorS_ * ubFactorN_ * dAlign_ * sizeof(T);
    const int64_t cosSinBytes = ubFactorS_ * dAlign_ * sizeof(T);
    this->pipe_->InitBuffer(xInQue_, BUFFER_NUM, xBytes);
    this->pipe_->InitBuffer(yOutQue_, BUFFER_NUM, xBytes);
    this->pipe_->InitBuffer(cosInQue_, 1, cosSinBytes);
    this->pipe_->InitBuffer(sinInQue_, 1, cosSinBytes);
}

template <typename T>
__aicore__ inline void RotaryPositionEmbeddingBABBatched<T>::PrePareParams()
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
    sStart_ = sIdx_ * tilingData_->blockFactorS;
    bStart_ = bIdx_ * tilingData_->blockFactorB;
}

template <typename T>
__aicore__ inline void RotaryPositionEmbeddingBABBatched<T>::Process()
{
    PrePareParams();
    if (bNum_ <= 0 || sNum_ <= 0) {
        return;
    }
    const int64_t sLoopCnt = ops::CeilDiv(sNum_, ubFactorS_);
    for (int64_t sLoop = 0; sLoop < sLoopCnt; sLoop++) {
        const int64_t sOff = sLoop * ubFactorS_;
        const uint32_t currSNum = static_cast<uint32_t>((sLoop != sLoopCnt - 1) ? ubFactorS_ : (sNum_ - sOff));
        const int64_t sBase = sStart_ + sOff;
        // cos/sin are loaded once per S chunk and stay resident for the whole B loop of this chunk.
        LocalTensor<T> sinTensor = sinInQue_.AllocTensor<T>();
        LocalTensor<T> cosTensor = cosInQue_.AllocTensor<T>();
        CopyInCosSin(cosTensor, sinTensor, sBase, currSNum);
        sinInQue_.EnQue(sinTensor);
        cosInQue_.EnQue(cosTensor);
        sinTensor = sinInQue_.DeQue<T>();
        cosTensor = cosInQue_.DeQue<T>();
        const int64_t bLoopCnt = ops::CeilDiv(bNum_, ubFactorB_);
        for (int64_t bLoop = 0; bLoop < bLoopCnt; bLoop++) {
            const int64_t bOff = bLoop * ubFactorB_;
            const uint32_t currB = static_cast<uint32_t>((bLoop != bLoopCnt - 1) ? ubFactorB_ : (bNum_ - bOff));
            ProcessBatch(sinTensor, cosTensor, bStart_ + bOff, currB, sBase, currSNum);
        }
        sinInQue_.FreeTensor(sinTensor);
        cosInQue_.FreeTensor(cosTensor);
    }
}

template <typename T>
__aicore__ inline void RotaryPositionEmbeddingBABBatched<T>::CopyInCosSin(const LocalTensor<T>& cosTensor,
                                                                          const LocalTensor<T>& sinTensor,
                                                                          const int64_t sBase, const uint32_t currSNum)
{
    const int64_t offset = sBase * tilingData_->sliceLength;
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    if (mergedHalfCopy_) {
        DataCopyExtParams copyParams{static_cast<uint16_t>(currSNum),
                                     static_cast<uint32_t>(tilingData_->sliceLength * sizeof(T)), 0, 0, 0};
        DataCopyPad(sinTensor, sinGm_[offset], copyParams, padParams);
        DataCopyPad(cosTensor, cosGm_[offset], copyParams, padParams);
    } else {
        DataCopyExtParams copyParams{static_cast<uint16_t>(currSNum), static_cast<uint32_t>(halfLength_ * sizeof(T)),
                                     static_cast<uint32_t>(halfLength_ * sizeof(T)), static_cast<uint32_t>(ubGap_), 0};
        DataCopyPad(sinTensor, sinGm_[offset], copyParams, padParams);
        DataCopyPad(cosTensor, cosGm_[offset], copyParams, padParams);
        DataCopyPad(sinTensor[halfStride_], sinGm_[offset + halfLength_], copyParams, padParams);
        DataCopyPad(cosTensor[halfStride_], cosGm_[offset + halfLength_], copyParams, padParams);
    }
}

template <typename T>
__aicore__ inline void RotaryPositionEmbeddingBABBatched<T>::ProcessBatch(const LocalTensor<T>& sinTensor,
                                                                          const LocalTensor<T>& cosTensor,
                                                                          const int64_t bBase, const uint32_t currB,
                                                                          const int64_t sBase, const uint32_t currSNum)
{
    if (!batchCopy_) {
        for (uint32_t bLocal = 0; bLocal < currB; bLocal++) {
            ProcessBatchOneB(sinTensor, cosTensor, bBase + bLocal, sBase, currSNum);
        }
        return;
    }
    // Every N head of a row is moved in the same descriptor, so the whole B batch is one copy.
    const uint32_t currNNum = static_cast<uint32_t>(tilingData_->ubTailFactorN);
    LocalTensor<T> xTensor = xInQue_.AllocTensor<T>();
    LocalTensor<T> yTensor = yOutQue_.AllocTensor<T>();
    CopyInX(xTensor, bBase, currB, sBase, currSNum, 0, currNNum);
    xInQue_.EnQue(xTensor);
    xTensor = xInQue_.DeQue<T>();
    const int64_t slabElems = static_cast<int64_t>(currSNum) * currNNum * dAlign_;
    for (uint32_t bLocal = 0; bLocal < currB; bLocal++) {
        Compute(sinTensor, cosTensor, xTensor[bLocal * slabElems], yTensor[bLocal * slabElems], currSNum, currNNum);
    }
    xInQue_.FreeTensor(xTensor);
    yOutQue_.EnQue(yTensor);
    yTensor = yOutQue_.DeQue<T>();
    CopyOutY(yTensor, bBase, currB, sBase, currSNum, 0, currNNum);
    yOutQue_.FreeTensor(yTensor);
}

template <typename T>
__aicore__ inline void RotaryPositionEmbeddingBABBatched<T>::ProcessBatchOneB(const LocalTensor<T>& sinTensor,
                                                                              const LocalTensor<T>& cosTensor,
                                                                              const int64_t bIdx, const int64_t sBase,
                                                                              const uint32_t currSNum)
{
    for (int64_t idxN = 0; idxN < tilingData_->ubLoopNumN; idxN++) {
        const uint32_t currNNum =
            static_cast<uint32_t>((idxN == tilingData_->ubLoopNumN - 1) ? tilingData_->ubTailFactorN : ubFactorN_);
        LocalTensor<T> xTensor = xInQue_.AllocTensor<T>();
        LocalTensor<T> yTensor = yOutQue_.AllocTensor<T>();
        CopyInX(xTensor, bIdx, 1, sBase, currSNum, idxN, currNNum);
        xInQue_.EnQue(xTensor);
        xTensor = xInQue_.DeQue<T>();
        Compute(sinTensor, cosTensor, xTensor, yTensor, currSNum, currNNum);
        xInQue_.FreeTensor(xTensor);
        yOutQue_.EnQue(yTensor);
        yTensor = yOutQue_.DeQue<T>();
        CopyOutY(yTensor, bIdx, 1, sBase, currSNum, idxN, currNNum);
        yOutQue_.FreeTensor(yTensor);
    }
}

template <typename T>
__aicore__ inline void RotaryPositionEmbeddingBABBatched<T>::CopyInRows(const LocalTensor<T>& xTensor,
                                                                        const int64_t gmOffset, const int64_t ubOffset,
                                                                        const uint32_t rows)
{
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    if (mergedHalfCopy_) {
        DataCopyExtParams copyInParams{
            static_cast<uint16_t>(rows), static_cast<uint32_t>(tilingData_->sliceLength * sizeof(T)),
            static_cast<uint32_t>((tilingData_->D - tilingData_->sliceLength) * sizeof(T)), 0, 0};
        DataCopyPad(xTensor[ubOffset], xGm_[gmOffset], copyInParams, padParams);
    } else {
        DataCopyExtParams copyInParams{static_cast<uint16_t>(rows), static_cast<uint32_t>(halfLength_ * sizeof(T)),
                                       static_cast<uint32_t>((tilingData_->D - halfLength_) * sizeof(T)),
                                       static_cast<uint32_t>(ubGap_), 0};
        DataCopyPad(xTensor[ubOffset], xGm_[gmOffset], copyInParams, padParams);
        DataCopyPad(xTensor[ubOffset + halfStride_], xGm_[gmOffset + halfLength_], copyInParams, padParams);
    }
}

template <typename T>
__aicore__ inline void RotaryPositionEmbeddingBABBatched<T>::CopyOutRows(const LocalTensor<T>& yTensor,
                                                                         const int64_t gmOffset, const int64_t ubOffset,
                                                                         const uint32_t rows)
{
    if (mergedHalfCopy_) {
        DataCopyExtParams copyOutParams{
            static_cast<uint16_t>(rows), static_cast<uint32_t>(tilingData_->sliceLength * sizeof(T)), 0,
            static_cast<uint32_t>((tilingData_->D - tilingData_->sliceLength) * sizeof(T)), 0};
        DataCopyPad(yOutGm_[gmOffset], yTensor[ubOffset], copyOutParams);
    } else {
        DataCopyExtParams copyOutParams{static_cast<uint16_t>(rows), static_cast<uint32_t>(halfLength_ * sizeof(T)),
                                        static_cast<uint32_t>(ubGap_),
                                        static_cast<uint32_t>((tilingData_->D - halfLength_) * sizeof(T)), 0};
        DataCopyPad(yOutGm_[gmOffset], yTensor[ubOffset], copyOutParams);
        DataCopyPad(yOutGm_[gmOffset + halfLength_], yTensor[ubOffset + halfStride_], copyOutParams);
    }
}

template <typename T>
__aicore__ inline void RotaryPositionEmbeddingBABBatched<T>::CopyInX(const LocalTensor<T>& xTensor, const int64_t bBase,
                                                                     const uint32_t currB, const int64_t sBase,
                                                                     const uint32_t currSNum, const int64_t idxN,
                                                                     const uint32_t currNNum)
{
    const int64_t baseOffset = (bBase * tilingData_->S + sBase) * tilingData_->N * tilingData_->D +
                               tilingData_->sliceStart + idxN * ubFactorN_ * tilingData_->D;
    const bool nSplit = currNNum < static_cast<uint32_t>(tilingData_->N);
    const bool fullS = (sBase == 0) && (currSNum == static_cast<uint32_t>(tilingData_->S));
    if (!nSplit && fullS) {
        // 整段 S 且全部 N 驻留时，多个 B 行在 GM 中连续，可用一个描述符批量搬运。
        const uint32_t rows = static_cast<uint32_t>(static_cast<int64_t>(currB) * currSNum * currNNum);
        CopyInRows(xTensor, baseOffset, 0, rows);
        return;
    }
    // 否则按 B 分段搬运：同一 B 内 (s, n) 行连续，不会越过当前 s 段。
    for (uint32_t bLocal = 0; bLocal < currB; ++bLocal) {
        const int64_t bBaseOffset =
            baseOffset + static_cast<int64_t>(bLocal) * tilingData_->S * tilingData_->N * tilingData_->D;
        const int64_t bUbBase = static_cast<int64_t>(bLocal) * currSNum * currNNum * dAlign_;
        if (!nSplit) {
            const uint32_t rows = currSNum * currNNum;
            CopyInRows(xTensor, bBaseOffset, bUbBase, rows);
        } else {
            for (uint32_t sIdx = 0; sIdx < currSNum; ++sIdx) {
                const int64_t srcBase = bBaseOffset + static_cast<int64_t>(sIdx) * tilingData_->N * tilingData_->D;
                const int64_t dstBase = bUbBase + static_cast<int64_t>(sIdx) * currNNum * dAlign_;
                CopyInRows(xTensor, srcBase, dstBase, currNNum);
            }
        }
    }
}

template <typename T>
__aicore__ inline void RotaryPositionEmbeddingBABBatched<T>::CopyOutY(const LocalTensor<T>& yTensor,
                                                                      const int64_t bBase, const uint32_t currB,
                                                                      const int64_t sBase, const uint32_t currSNum,
                                                                      const int64_t idxN, const uint32_t currNNum)
{
    const int64_t baseOffset = (bBase * tilingData_->S + sBase) * tilingData_->N * tilingData_->D +
                               tilingData_->sliceStart + idxN * ubFactorN_ * tilingData_->D;
    const bool nSplit = currNNum < static_cast<uint32_t>(tilingData_->N);
    const bool fullS = (sBase == 0) && (currSNum == static_cast<uint32_t>(tilingData_->S));
    if (!nSplit && fullS) {
        const uint32_t rows = static_cast<uint32_t>(static_cast<int64_t>(currB) * currSNum * currNNum);
        CopyOutRows(yTensor, baseOffset, 0, rows);
        return;
    }
    for (uint32_t bLocal = 0; bLocal < currB; ++bLocal) {
        const int64_t bBaseOffset =
            baseOffset + static_cast<int64_t>(bLocal) * tilingData_->S * tilingData_->N * tilingData_->D;
        const int64_t bUbBase = static_cast<int64_t>(bLocal) * currSNum * currNNum * dAlign_;
        if (!nSplit) {
            const uint32_t rows = currSNum * currNNum;
            CopyOutRows(yTensor, bBaseOffset, bUbBase, rows);
        } else {
            for (uint32_t sIdx = 0; sIdx < currSNum; ++sIdx) {
                const int64_t dstBase = bBaseOffset + static_cast<int64_t>(sIdx) * tilingData_->N * tilingData_->D;
                const int64_t srcBase = bUbBase + static_cast<int64_t>(sIdx) * currNNum * dAlign_;
                CopyOutRows(yTensor, dstBase, srcBase, currNNum);
            }
        }
    }
}

template <typename T>
__aicore__ inline void RotaryPositionEmbeddingBABBatched<T>::Compute(const LocalTensor<T>& sinTensor,
                                                                     const LocalTensor<T>& cosTensor,
                                                                     const LocalTensor<T>& inTensor,
                                                                     const LocalTensor<T>& outTensor,
                                                                     const uint32_t currSNum, const uint32_t currNNum)
{
    HalfAlignVF<T>(sinTensor, cosTensor, inTensor, outTensor, tilingData_->sliceLength, dAlign_, currSNum, currNNum);
}

} // namespace InplacePartialRotaryMul
#endif // INPLACE_PARTIAL_ROTARY_MUL_BAB_BATCHED_H
