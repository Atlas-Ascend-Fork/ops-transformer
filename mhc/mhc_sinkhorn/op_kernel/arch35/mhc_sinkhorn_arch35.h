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
 * \file mhc_sinkhorn_arch35.h
 * \brief mhc_sinkhorn
 */

#ifndef ASCENDC_MHC_SINKHORN_ARCH35_H
#define ASCENDC_MHC_SINKHORN_ARCH35_H

#include "kernel_operator.h"
#include "op_kernel/math_util.h"
#include "op_kernel/platform_util.h"
#include "mhc_sinkhorn_struct.h"
#include "mhc_sinkhorn_tiling_key.h"

namespace MhcSinkhorn {
using namespace AscendC;

constexpr int64_t MASK_BUFFER_SIZE = 64;
constexpr int64_t MAX_BUFFER_SIZE = 256;
constexpr uint32_t MASK_4 = 0b00000000000000001111111111111111;
constexpr uint32_t MASK_6 = 0b00000000111111111111111111111111;
constexpr uint32_t MASK_8 = 0b11111111111111111111111111111111;
constexpr int64_t MASK_NUM = 8;
constexpr int64_t DOUBLE = 2;
constexpr int64_t INDEX_BLOCK_LEN = 8;
constexpr int64_t BLOCK_SIZE = 32;
constexpr int64_t DOUBLE_BUFFER = 2;
constexpr int64_t TRIPLE_BUFFER = 3;
static const int64_t N_VALID_4 = 4;
static const int64_t N_VALID_6 = 6;
static const int64_t N_VALID_8 = 8;

template <typename T, bool OUT_FLAG>
class MhcSinkhornSimd {
public:
    __aicore__ inline MhcSinkhornSimd(TPipe& pipe, const MhcSinkhornTilingData& tilingData)
        : pipe_(pipe),
          tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR h_res, GM_ADDR y, GM_ADDR norm_out, GM_ADDR sum_out, GM_ADDR tiling);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CalcSoftmax(int32_t handleNum);
    template <bool ADDS_EPS>
    __aicore__ inline void CalcColNorm(const LocalTensor<float>& normInLocal, const LocalTensor<float>& sumInLocal,
                                       int32_t handleNum);
    __aicore__ inline void CalcRowNorm(const LocalTensor<float>& normInLocal, int32_t handleNum);
    __aicore__ inline void CopyIn(int32_t loopIdx, int32_t handleNum);
    __aicore__ inline void CopyOut(int32_t loopIdx, int32_t handleNum);
    __aicore__ inline void ScatterOutFromNorm(const LocalTensor<float>& normOutLocal, int32_t handleNum);
    __aicore__ inline void CreateIndexAndMask();
    __aicore__ inline void CopyNormOut(const LocalTensor<float>& normOutLocal, int64_t curNormSize,
                                       int64_t normOutOfset);
    __aicore__ inline void CopySumOut(const LocalTensor<float>& sumOutLocal, int64_t curSumSize, int64_t sumOutOfset);

    GlobalTensor<float> hRes_;
    GlobalTensor<float> y_;
    GlobalTensor<float> normOut_;
    GlobalTensor<float> sumOut_;

    TPipe& pipe_;
    TQue<QuePosition::VECIN, 1> inputQue_;
    TQue<QuePosition::VECOUT, 1> outputQue_;
    TQue<QuePosition::VECOUT, 1> normOutQue_;
    TQue<QuePosition::VECOUT, 1> sumColQue_;
    TQue<QuePosition::VECOUT, 1> sumRowQue_;

    TBuf<TPosition::VECCALC> maskBuffer_;
    TBuf<TPosition::VECCALC> midBuffer_; // 广播索引 lane/8
    TBuf<TPosition::VECCALC> sumBuffer_; // 输入 gather 索引 rowIndex

    const MhcSinkhornTilingData& tilingData_;
    int64_t blockIdx_{0};
    int64_t loop_{0};
    int64_t tailHandelSize_{0};
    int64_t nnSize_{0};
    int64_t nAlign_{0};
    int64_t nnAligSize_{0};
    int64_t iterCnt_{0};
    int64_t blockDataNum_{0};
};

template <typename T, bool OUT_FLAG>
__aicore__ inline void MhcSinkhornSimd<T, OUT_FLAG>::Init(GM_ADDR h_res, GM_ADDR y, GM_ADDR norm_out, GM_ADDR sum_out,
                                                          GM_ADDR tiling)
{
    blockIdx_ = GetBlockIdx();
    blockDataNum_ = Ops::Base::GetUbBlockSize() / sizeof(float);
    iterCnt_ = tilingData_.num_iters * DOUBLE;
    nAlign_ = Ops::Base::CeilAlign(tilingData_.n, blockDataNum_);
    nnSize_ = tilingData_.n * tilingData_.n;
    nnAligSize_ = tilingData_.n * nAlign_;

    hRes_.SetGlobalBuffer((__gm__ float*)h_res + GetBlockIdx() * tilingData_.tNormCore * nnSize_);
    y_.SetGlobalBuffer((__gm__ float*)y + GetBlockIdx() * tilingData_.tNormCore * nnSize_);
    normOut_.SetGlobalBuffer((__gm__ float*)norm_out);
    sumOut_.SetGlobalBuffer((__gm__ float*)sum_out);

    pipe_.InitBuffer(maskBuffer_, MASK_BUFFER_SIZE);
    pipe_.InitBuffer(midBuffer_, MAX_BUFFER_SIZE);
    pipe_.InitBuffer(sumBuffer_, MAX_BUFFER_SIZE);

    auto inputNum = Ops::Base::CeilAlign(tilingData_.tUbFactor * nnSize_, blockDataNum_);
    pipe_.InitBuffer(inputQue_, DOUBLE_BUFFER, inputNum * sizeof(float));
    pipe_.InitBuffer(outputQue_, DOUBLE_BUFFER, inputNum * sizeof(float));
    pipe_.InitBuffer(normOutQue_, TRIPLE_BUFFER, tilingData_.tUbFactor * nnAligSize_ * sizeof(float));
    pipe_.InitBuffer(sumColQue_, DOUBLE_BUFFER, tilingData_.tUbFactor * nAlign_ * sizeof(float));
    if constexpr (OUT_FLAG) {
        pipe_.InitBuffer(sumRowQue_, DOUBLE_BUFFER, tilingData_.tUbFactor * nAlign_ * sizeof(float));
    } else {
        pipe_.InitBuffer(sumRowQue_, DOUBLE_BUFFER, blockDataNum_ * sizeof(float));
    }
    loop_ = tilingData_.tNormCoreLoop;
    tailHandelSize_ = tilingData_.tUbFactorTail;    // 尾循环处理的数量
    if (blockIdx_ == tilingData_.usedCoreNum - 1) { //  尾核
        loop_ = tilingData_.tTailCoreLoop;
        tailHandelSize_ = tilingData_.tUbTailTail;
    }
}

__simd_vf__ void CreateIndexAndMaskVf(int32_t nnSizeVal, __ubuf__ int32_t* rowIdxAddr, __ubuf__ int32_t* broadcastAddr)
{
    Reg::RegTensor<int32_t> orderReg;
    Reg::RegTensor<int32_t> tmpReg1;
    Reg::RegTensor<int32_t> tmpReg2;
    Reg::RegTensor<int32_t> tmpReg3;
    Reg::RegTensor<int32_t> dupReg1;
    Reg::RegTensor<int32_t> dupReg2;
    Reg::RegTensor<int32_t> brcIdxReg;
    Reg::RegTensor<int32_t> rowIdxReg;
    Reg::MaskReg maskReg = Reg::CreateMask<uint32_t>();
    Reg::MaskReg allMask = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();

    // rowIndex[l] = (l % 8) + (l / 8) * nnSize —— 输入 gather 索引
    Reg::Duplicate(dupReg1, static_cast<int32_t>(INDEX_BLOCK_LEN));
    Reg::Duplicate(dupReg2, nnSizeVal);
    Reg::Arange(orderReg, static_cast<int32_t>(0));
    Reg::Div(tmpReg1, orderReg, dupReg1, maskReg);
    Reg::Mul(tmpReg2, tmpReg1, dupReg1, maskReg);
    Reg::Sub(tmpReg2, orderReg, tmpReg2, maskReg);
    Reg::Mul(tmpReg3, tmpReg1, dupReg2, maskReg);
    Reg::Add(rowIdxReg, tmpReg2, tmpReg3, maskReg);
    Reg::DataCopy<int32_t, Reg::StoreDist::DIST_NORM>(rowIdxAddr, rowIdxReg, allMask);

    // broadcastIdx[l] = l / 8 —— 块内 lane0 广播索引
    Reg::Div(brcIdxReg, orderReg, dupReg1, allMask);
    Reg::DataCopy<int32_t, Reg::StoreDist::DIST_NORM>(broadcastAddr, brcIdxReg, allMask);

    Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
}

// mask / 广播索引 / gather 索引构建一次，各 VF 入口 LoadAlign 复用
template <typename T, bool OUT_FLAG>
__aicore__ inline void MhcSinkhornSimd<T, OUT_FLAG>::CreateIndexAndMask()
{
    LocalTensor<uint32_t> maskLocal = maskBuffer_.Get<uint32_t>();
    LocalTensor<int32_t> midLocal = midBuffer_.Get<int32_t>();
    LocalTensor<int32_t> sumLocal = sumBuffer_.Get<int32_t>();
    __local_mem__ int32_t* broadcastAddr = (__local_mem__ int32_t*)midLocal.GetPhyAddr();
    __local_mem__ int32_t* rowIdxAddr = (__local_mem__ int32_t*)sumLocal.GetPhyAddr();

    uint32_t mask = 0;
    if (tilingData_.n == N_VALID_4) {
        mask = MASK_4;
    } else if (tilingData_.n == N_VALID_6) {
        mask = MASK_6;
    } else if (tilingData_.n == N_VALID_8) {
        mask = MASK_8;
    }
    Duplicate(maskLocal, mask, MASK_NUM);

    int32_t nnSizeVal = static_cast<int32_t>(nnSize_);
    CreateIndexAndMaskVf(nnSizeVal, rowIdxAddr, broadcastAddr);
}

template <typename T, bool OUT_FLAG>
__aicore__ inline void MhcSinkhornSimd<T, OUT_FLAG>::CopyIn(int32_t loopIdx, int32_t handleNum)
{
    LocalTensor<float> inputLocal = inputQue_.AllocTensor<float>();
    int64_t inputOffset = loopIdx * tilingData_.tUbFactor * nnSize_;
    uint32_t handleSize = handleNum * nnSize_ * sizeof(float);
    DataCopyPadExtParams<float> dataCopyPadExtParams{false, 0, 0, 0};
    DataCopyExtParams dataCopyExtParams{1, handleSize, 0, 0, 0};
    DataCopyPad(inputLocal, hRes_[inputOffset], dataCopyExtParams, dataCopyPadExtParams);

    inputQue_.EnQue(inputLocal);
}

template <typename T, bool OUT_FLAG>
__aicore__ inline void MhcSinkhornSimd<T, OUT_FLAG>::CopyOut(int32_t loopIdx, int32_t handleNum)
{
    LocalTensor<float> outputLocal = outputQue_.DeQue<float>();
    int64_t outOffset = loopIdx * tilingData_.tUbFactor * nnSize_;
    uint32_t handleSize = handleNum * nnSize_ * sizeof(float);

    DataCopyExtParams dataCopyExtParams{1, handleSize, 0, 0, 0};
    DataCopyPad(y_[outOffset], outputLocal, dataCopyExtParams);
    outputQue_.FreeTensor<float>(outputLocal);
}

__simd_vf__ void CalcSoftmaxVf(int32_t nnSizeVal, uint16_t loopSize, uint32_t handleSize, __ubuf__ uint32_t* maskAddr,
                               __ubuf__ int32_t* broadcastAddr, __ubuf__ int32_t* rowIdxAddr, uint32_t copyLen,
                               int32_t nVal, __ubuf__ float* inputAddr, uint16_t blockCnt, uint16_t vflen,
                               uint32_t handleLen, __ubuf__ float* normOutAddr, float epsVal,
                               __ubuf__ float* sumOutAddr)
{
    Reg::RegTensor<float> inputReg;
    Reg::RegTensor<float> midReg;
    Reg::RegTensor<float> midBrcReg;
    Reg::RegTensor<float> sumReg;
    Reg::RegTensor<float> sumBrcReg;
    Reg::RegTensor<float> sumoutReg;
    Reg::RegTensor<float> epsReg;

    Reg::RegTensor<int32_t> rowIndexReg;
    Reg::RegTensor<int32_t> broadcastReg;

    Reg::AddrReg normAddrReg;
    Reg::AddrReg sumAddrReg;
    Reg::MaskReg maskRegCalc;
    Reg::MaskReg maskRegCopy;
    Reg::MaskReg maskRegFresh;

    Reg::MaskReg maskReg = Reg::CreateMask<uint32_t>();
    Reg::LoadAlign(rowIndexReg, rowIdxAddr);
    Reg::LoadAlign(broadcastReg, broadcastAddr);
    Reg::Duplicate(epsReg, epsVal);

    for (uint16_t i = 0; i < loopSize; i++) {
        /* 32B按mask处理 */
        maskRegFresh = Reg::UpdateMask<uint32_t>(handleSize);
        Reg::LoadAlign(maskRegCalc, maskAddr);
        Reg::MaskAnd(maskRegCalc, maskRegCalc, maskRegFresh, maskReg);
        /* 32B全部处理 */
        maskRegCopy = Reg::UpdateMask<uint32_t>(copyLen);

        Reg::Duplicate(sumoutReg, static_cast<float>(0));
        for (uint16_t nIdx = 0; nIdx < static_cast<uint16_t>(nVal); nIdx++) {
            Reg::DataCopyGather(inputReg, inputAddr + (i * blockCnt * nnSizeVal) + nIdx * nVal,
                                (Reg::RegTensor<uint32_t>&)(rowIndexReg), maskRegCalc);
            Reg::ReduceMaxWithDataBlock(midReg, inputReg, maskRegCalc);
            Reg::Gather(midBrcReg, midReg, (Reg::RegTensor<uint32_t>&)(broadcastReg));
            Reg::Sub(inputReg, inputReg, midBrcReg, maskRegCalc);
            Reg::Exp(inputReg, inputReg, maskRegCalc);

            Reg::ReduceSumWithDataBlock(sumReg, inputReg, maskRegCalc);
            Reg::Gather(sumBrcReg, sumReg, (Reg::RegTensor<uint32_t>&)(broadcastReg));
            Reg::Div(inputReg, inputReg, sumBrcReg, maskRegCalc);
            /* 搬出normout[0]（不含 eps） */
            normAddrReg = Reg::CreateAddrReg<float>(i, vflen, nIdx, handleLen);
            Reg::DataCopy(normOutAddr, inputReg, normAddrReg, maskRegCopy);
            Reg::Add(inputReg, inputReg, epsReg, maskRegCalc);
            Reg::Add(sumoutReg, sumoutReg, inputReg, maskRegCalc);
        }
        /* 搬出sumout[1]：Σ(softmax+eps) 末端 +eps，padding 列保持 0 */
        Reg::Add(sumoutReg, sumoutReg, epsReg, maskRegCalc);
        sumAddrReg = Reg::CreateAddrReg<float>(i, vflen);
        Reg::DataCopy(sumOutAddr, sumoutReg, sumAddrReg, maskRegCopy);
    }
}

template <typename T, bool OUT_FLAG>
__aicore__ inline void MhcSinkhornSimd<T, OUT_FLAG>::CalcSoftmax(int32_t handleNum)
{
    LocalTensor<float> inputLocal = inputQue_.DeQue<float>();
    LocalTensor<float> normOutLocal = normOutQue_.AllocTensor<float>();
    LocalTensor<float> sumOutLocal = sumColQue_.AllocTensor<float>();
    __ubuf__ float* inputAddr = (__ubuf__ float*)inputLocal.GetPhyAddr();
    __ubuf__ float* normOutAddr = (__ubuf__ float*)normOutLocal.GetPhyAddr();
    __ubuf__ float* sumOutAddr = (__ubuf__ float*)sumOutLocal.GetPhyAddr();

    LocalTensor<uint32_t> maskLocal = maskBuffer_.Get<uint32_t>();
    LocalTensor<int32_t> midLocal = midBuffer_.Get<int32_t>();
    LocalTensor<int32_t> sumLocal = sumBuffer_.Get<int32_t>();
    __ubuf__ uint32_t* maskAddr = (__ubuf__ uint32_t*)maskLocal.GetPhyAddr();
    __ubuf__ int32_t* broadcastAddr = (__ubuf__ int32_t*)midLocal.GetPhyAddr();
    __ubuf__ int32_t* rowIdxAddr = (__ubuf__ int32_t*)sumLocal.GetPhyAddr();

    uint16_t vflen = Ops::Base::GetVRegSize() / sizeof(float);
    uint16_t blockCnt = Ops::Base::GetVRegSize() / Ops::Base::GetUbBlockSize();
    uint32_t copyLen = handleNum * blockDataNum_;
    uint32_t handleSize = handleNum * blockDataNum_;
    uint32_t handleLen = handleSize;
    uint16_t loopSize = Ops::Base::CeilDiv(static_cast<uint16_t>(handleNum), blockCnt);
    int32_t nVal = static_cast<int32_t>(tilingData_.n);
    int32_t nnSizeVal = static_cast<int32_t>(nnSize_);
    float epsVal = tilingData_.eps;
    CalcSoftmaxVf(nnSizeVal, loopSize, handleSize, maskAddr, broadcastAddr, rowIdxAddr, copyLen, nVal, inputAddr,
                  blockCnt, vflen, handleLen, normOutAddr, epsVal, sumOutAddr);

    inputQue_.FreeTensor<float>(inputLocal);
    normOutQue_.EnQue(normOutLocal);
    sumColQue_.EnQue(sumOutLocal);
}

template <bool ADDS_EPS>
__simd_vf__ void CalcColNormVf(uint16_t loopSize, uint32_t handleSize, __ubuf__ uint32_t* maskAddr, uint32_t copyLen,
                               uint16_t vflen, __ubuf__ float* sumInAddr, float epsVal, int32_t nVal,
                               uint32_t handleLen, __ubuf__ float* normInAddr, __ubuf__ float* normOutAddr)
{
    Reg::RegTensor<float> normReg;
    Reg::RegTensor<float> sumOutReg;

    Reg::AddrReg normAddrReg;
    Reg::AddrReg sumAddrReg;
    Reg::MaskReg maskRegCalc;
    Reg::MaskReg maskRegCopy;
    Reg::MaskReg maskRegFresh;

    Reg::MaskReg maskReg = Reg::CreateMask<uint32_t>();
    /* 跨步 VEC store→load 定序 */
    Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
    for (uint16_t i = 0; i < loopSize; i++) {
        maskRegFresh = Reg::UpdateMask<uint32_t>(handleSize);
        Reg::LoadAlign(maskRegCalc, maskAddr);
        Reg::MaskAnd(maskRegCalc, maskRegCalc, maskRegFresh, maskReg);
        maskRegCopy = Reg::UpdateMask<uint32_t>(copyLen);

        sumAddrReg = Reg::CreateAddrReg<uint32_t>(i, vflen);
        Reg::DataCopy(sumOutReg, sumInAddr, sumAddrReg);
        for (uint16_t nIdx = 0; nIdx < static_cast<uint16_t>(nVal); nIdx++) {
            normAddrReg = Reg::CreateAddrReg<uint32_t>(i, vflen, nIdx, handleLen);
            Reg::DataCopy(normReg, normInAddr, normAddrReg);
            if constexpr (ADDS_EPS) {
                Reg::Adds(normReg, normReg, epsVal, maskRegCalc); // stage1 专属
            }
            Reg::Div(normReg, normReg, sumOutReg, maskRegCalc);
            Reg::DataCopy(normOutAddr, normReg, normAddrReg, maskRegCopy);
        }
    }
}

template <typename T, bool OUT_FLAG>
template <bool ADDS_EPS>
__aicore__ inline void MhcSinkhornSimd<T, OUT_FLAG>::CalcColNorm(const LocalTensor<float>& normInLocal,
                                                                 const LocalTensor<float>& sumInLocal,
                                                                 int32_t handleNum)
{
    LocalTensor<float> normOutLocal = normOutQue_.AllocTensor<float>();
    __ubuf__ float* normOutAddr = (__ubuf__ float*)normOutLocal.GetPhyAddr();
    __ubuf__ float* normInAddr = (__ubuf__ float*)normInLocal.GetPhyAddr();
    __ubuf__ float* sumInAddr = (__ubuf__ float*)sumInLocal.GetPhyAddr();

    LocalTensor<uint32_t> maskLocal = maskBuffer_.Get<uint32_t>();
    __ubuf__ uint32_t* maskAddr = (__ubuf__ uint32_t*)maskLocal.GetPhyAddr();

    uint16_t vflen = Ops::Base::GetVRegSize() / sizeof(float);
    uint32_t copyLen = handleNum * blockDataNum_;
    uint32_t handleSize = handleNum * blockDataNum_;
    uint32_t handleLen = handleSize;
    uint16_t blockCnt = Ops::Base::GetVRegSize() / Ops::Base::GetUbBlockSize();
    uint16_t loopSize = Ops::Base::CeilDiv(static_cast<uint16_t>(handleNum), blockCnt);
    int32_t nVal = static_cast<int32_t>(tilingData_.n);
    float epsVal = tilingData_.eps;
    CalcColNormVf<ADDS_EPS>(loopSize, handleSize, maskAddr, copyLen, vflen, sumInAddr, epsVal, nVal, handleLen,
                            normInAddr, normOutAddr);

    normOutQue_.EnQue(normOutLocal);
}
template <typename T, bool OUT_FLAG>
__simd_vf__ void CalcRowNormVf(uint16_t loopSize, uint16_t tailLoopHandleNum, uint16_t blockCnt, uint32_t handleSize,
                               __ubuf__ uint32_t* maskAddr, __ubuf__ int32_t* broadcastAddr, uint32_t copyLen,
                               int32_t nVal, uint16_t vflen, uint32_t handleLen, __ubuf__ float* normInAddr,
                               __ubuf__ float* normOutAddr, float epsVal, __ubuf__ float* sumRowOutAddr,
                               int32_t handleNum, __ubuf__ float* sumColOutAddr)
{
    Reg::RegTensor<float> normReg;
    Reg::RegTensor<float> sumReg;
    Reg::RegTensor<float> sumBrcReg;
    Reg::RegTensor<float> sumoutReg;
    Reg::UnalignRegForStore uReg;

    Reg::RegTensor<int32_t> broadcastReg;

    Reg::AddrReg sumAddrReg;
    Reg::AddrReg normAddrReg;
    Reg::MaskReg maskRegCalc;
    Reg::MaskReg maskRegCopy;
    Reg::MaskReg maskRegFresh;
    Reg::MaskReg maskReg;
    __ubuf__ float* sumOfset = sumRowOutAddr;

    maskReg = Reg::CreateMask<uint32_t>();
    /* 跨步 VEC store→load 定序 */
    Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
    Reg::LoadAlign(broadcastReg, broadcastAddr);
    for (uint16_t i = 0; i < loopSize; i++) {
        uint16_t postUpdateStride = (i == loopSize - 1) ? tailLoopHandleNum : blockCnt;
        maskRegFresh = Reg::UpdateMask<uint32_t>(handleSize);
        Reg::LoadAlign(maskRegCalc, maskAddr);
        Reg::MaskAnd(maskRegCalc, maskRegCalc, maskRegFresh, maskReg);
        maskRegCopy = Reg::UpdateMask<uint32_t>(copyLen);

        Reg::Duplicate(sumoutReg, static_cast<float>(0));
        for (uint16_t nIdx = 0; nIdx < static_cast<uint16_t>(nVal); nIdx++) {
            normAddrReg = Reg::CreateAddrReg<uint32_t>(i, vflen, nIdx, handleLen);
            Reg::DataCopy(normReg, normInAddr, normAddrReg);
            Reg::ReduceSumWithDataBlock(sumReg, normReg, maskRegCalc);
            /* rowsum+eps：store 与 div 共用同一值 */
            Reg::Adds(sumReg, sumReg, epsVal, maskReg);
            Reg::Gather(sumBrcReg, sumReg, (Reg::RegTensor<uint32_t>&)(broadcastReg));
            if constexpr (OUT_FLAG) {
                /* 搬出sumout[2i]：[i][m] 转置布局，非对齐搬运 */
                sumOfset = sumRowOutAddr + i * blockCnt + nIdx * handleNum;
                Reg::StoreUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(sumOfset, sumReg, uReg, postUpdateStride);
                Reg::StoreUnAlignPost<float, Reg::PostLiteral::POST_MODE_UPDATE>(sumOfset, uReg, 0);
            }
            Reg::Div(normReg, normReg, sumBrcReg, maskRegCalc);
            Reg::DataCopy(normOutAddr, normReg, normAddrReg, maskRegCopy);
            Reg::Add(sumoutReg, sumoutReg, normReg, maskRegCalc);
        }
        /* 搬出sumout[2i+1]：Σ norm[2i] 末端 +eps，padding 列保持 0 */
        Reg::Adds(sumoutReg, sumoutReg, epsVal, maskRegCalc);
        sumAddrReg = Reg::CreateAddrReg<uint32_t>(i, vflen);
        Reg::DataCopy(sumColOutAddr, sumoutReg, sumAddrReg, maskRegCopy);
    }
}

template <typename T, bool OUT_FLAG>
__aicore__ inline void MhcSinkhornSimd<T, OUT_FLAG>::CalcRowNorm(const LocalTensor<float>& normInLocal,
                                                                 int32_t handleNum)
{
    LocalTensor<float> normOutLocal = normOutQue_.AllocTensor<float>();
    LocalTensor<float> sumColOutLocal = sumColQue_.AllocTensor<float>();
    LocalTensor<float> sumRowLocal = sumRowQue_.AllocTensor<float>();
    __ubuf__ float* normOutAddr = (__ubuf__ float*)normOutLocal.GetPhyAddr();
    __ubuf__ float* normInAddr = (__ubuf__ float*)normInLocal.GetPhyAddr();
    __ubuf__ float* sumColOutAddr = (__ubuf__ float*)sumColOutLocal.GetPhyAddr();
    __ubuf__ float* sumRowOutAddr = (__ubuf__ float*)sumRowLocal.GetPhyAddr();

    LocalTensor<uint32_t> maskLocal = maskBuffer_.Get<uint32_t>();
    LocalTensor<int32_t> midLocal = midBuffer_.Get<int32_t>();
    __ubuf__ uint32_t* maskAddr = (__ubuf__ uint32_t*)maskLocal.GetPhyAddr();
    __ubuf__ int32_t* broadcastAddr = (__ubuf__ int32_t*)midLocal.GetPhyAddr();

    uint16_t vflen = Ops::Base::GetVRegSize() / sizeof(float);
    uint16_t blockCnt = Ops::Base::GetVRegSize() / Ops::Base::GetUbBlockSize();
    uint32_t copyLen = handleNum * blockDataNum_;
    uint32_t handleSize = handleNum * blockDataNum_;
    uint32_t handleLen = handleSize;
    uint16_t loopSize = Ops::Base::CeilDiv(static_cast<uint16_t>(handleNum), blockCnt);
    uint16_t tailLoopHandleNum = static_cast<uint16_t>(handleNum - (loopSize - 1) * blockCnt);
    int32_t nVal = static_cast<int32_t>(tilingData_.n);
    float epsVal = tilingData_.eps;
    CalcRowNormVf<T, OUT_FLAG>(loopSize, tailLoopHandleNum, blockCnt, handleSize, maskAddr, broadcastAddr, copyLen,
                               nVal, vflen, handleLen, normInAddr, normOutAddr, epsVal, sumRowOutAddr, handleNum,
                               sumColOutAddr);

    normOutQue_.EnQue(normOutLocal);
    sumColQue_.EnQue(sumColOutLocal);
    sumRowQue_.EnQue(sumRowLocal);
}
__simd_vf__ void ScatterOutFromNormVf(int32_t nnSizeVal, uint16_t loopSize, uint32_t handleSize,
                                      __ubuf__ uint32_t* maskAddr, __ubuf__ int32_t* rowIdxAddr, int32_t nVal,
                                      uint16_t vflen, uint32_t handleLen, __ubuf__ float* normOutAddr,
                                      __ubuf__ float* outputAddr, uint16_t blockCnt)
{
    Reg::RegTensor<float> normReg;
    Reg::RegTensor<int32_t> rowIndexReg;

    Reg::AddrReg normAddrReg;
    Reg::MaskReg maskRegCalc;
    Reg::MaskReg maskRegFresh;

    Reg::MaskReg maskReg = Reg::CreateMask<uint32_t>();
    /* 跨步 VEC store→load 定序 */
    Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
    Reg::LoadAlign(rowIndexReg, rowIdxAddr);
    for (uint16_t i = 0; i < loopSize; i++) {
        maskRegFresh = Reg::UpdateMask<uint32_t>(handleSize);
        Reg::LoadAlign(maskRegCalc, maskAddr);
        Reg::MaskAnd(maskRegCalc, maskRegCalc, maskRegFresh, maskReg);
        for (uint16_t nIdx = 0; nIdx < static_cast<uint16_t>(nVal); nIdx++) {
            normAddrReg = Reg::CreateAddrReg<uint32_t>(i, vflen, nIdx, handleLen);
            Reg::DataCopy(normReg, normOutAddr, normAddrReg);
            Reg::DataCopyScatter(outputAddr + (i * blockCnt * nnSizeVal) + nIdx * nVal, normReg,
                                 (Reg::RegTensor<uint32_t>&)(rowIndexReg), maskRegCalc);
        }
    }
}

template <typename T, bool OUT_FLAG>
__aicore__ inline void MhcSinkhornSimd<T, OUT_FLAG>::ScatterOutFromNorm(const LocalTensor<float>& normOutLocal,
                                                                        int32_t handleNum)
{
    LocalTensor<float> outputLocal = outputQue_.AllocTensor<float>();
    __ubuf__ float* normOutAddr = (__ubuf__ float*)normOutLocal.GetPhyAddr();
    __ubuf__ float* outputAddr = (__ubuf__ float*)outputLocal.GetPhyAddr();

    LocalTensor<uint32_t> maskLocal = maskBuffer_.Get<uint32_t>();
    LocalTensor<int32_t> sumLocal = sumBuffer_.Get<int32_t>();
    __ubuf__ uint32_t* maskAddr = (__ubuf__ uint32_t*)maskLocal.GetPhyAddr();
    __ubuf__ int32_t* rowIdxAddr = (__ubuf__ int32_t*)sumLocal.GetPhyAddr();

    uint16_t vflen = Ops::Base::GetVRegSize() / sizeof(float);
    uint16_t blockCnt = Ops::Base::GetVRegSize() / Ops::Base::GetUbBlockSize();
    uint32_t handleSize = handleNum * blockDataNum_;
    uint32_t handleLen = handleSize;
    uint16_t loopSize = Ops::Base::CeilDiv(static_cast<uint16_t>(handleNum), blockCnt);
    int32_t nVal = static_cast<int32_t>(tilingData_.n);
    int32_t nnSizeVal = static_cast<int32_t>(nnSize_);
    ScatterOutFromNormVf(nnSizeVal, loopSize, handleSize, maskAddr, rowIdxAddr, nVal, vflen, handleLen, normOutAddr,
                         outputAddr, blockCnt);
    outputQue_.EnQue(outputLocal);
}

// GM 写出：out_flag=0 时不落盘（if constexpr 编译期消除）
template <typename T, bool OUT_FLAG>
__aicore__ inline void MhcSinkhornSimd<T, OUT_FLAG>::CopyNormOut(const LocalTensor<float>& normOutLocal,
                                                                 int64_t curNormSize, int64_t normOutOfset)
{
    if constexpr (OUT_FLAG) {
        uint32_t normOutLen = static_cast<uint32_t>(curNormSize * sizeof(float));
        DataCopyExtParams normCopyExtParams{1, normOutLen, 0, 0, 0};
        DataCopyPad(normOut_[normOutOfset], normOutLocal, normCopyExtParams);
    }
}

template <typename T, bool OUT_FLAG>
__aicore__ inline void MhcSinkhornSimd<T, OUT_FLAG>::CopySumOut(const LocalTensor<float>& sumOutLocal,
                                                                int64_t curSumSize, int64_t sumOutOfset)
{
    if constexpr (OUT_FLAG) {
        uint32_t sumOutLen = static_cast<uint32_t>(curSumSize * sizeof(float));
        DataCopyExtParams sumCopyExtParams{1, sumOutLen, 0, 0, 0};
        DataCopyPad(sumOut_[sumOutOfset], sumOutLocal, sumCopyExtParams);
    }
}

template <typename T, bool OUT_FLAG>
__aicore__ inline void MhcSinkhornSimd<T, OUT_FLAG>::Process()
{
    if (blockIdx_ >= tilingData_.usedCoreNum) {
        return;
    }

    CreateIndexAndMask();

    auto normStartOfset = GetBlockIdx() * iterCnt_ * tilingData_.tNormCore * nnAligSize_;
    auto sumStartOfset = GetBlockIdx() * iterCnt_ * tilingData_.tNormCore * nAlign_;
    auto normStride = iterCnt_ * tilingData_.tUbFactor * nnAligSize_;
    auto sumStride = iterCnt_ * tilingData_.tUbFactor * nAlign_;

    for (int64_t loopIdx = 0; loopIdx < loop_; loopIdx++) {
        auto handleNum = (loopIdx == loop_ - 1) ? tailHandelSize_ : tilingData_.tUbFactor;
        auto curNormSize = handleNum * tilingData_.n * nAlign_;
        auto curSumSize = handleNum * nAlign_;
        auto normLoopStride = loopIdx * normStride;
        auto sumLoopStride = loopIdx * sumStride;

        CopyIn(loopIdx, handleNum);
        CalcSoftmax(handleNum);

        LocalTensor<float> norm0Local = normOutQue_.DeQue<float>();
        LocalTensor<float> sum1Local = sumColQue_.DeQue<float>();
        CalcColNorm<true>(norm0Local, sum1Local, handleNum);

        auto normOutOfset = normStartOfset + normLoopStride;
        auto sumOutOfset = sumStartOfset + sumLoopStride + curSumSize;
        CopyNormOut(norm0Local, curNormSize, normOutOfset);
        CopySumOut(sum1Local, curSumSize, sumOutOfset);
        normOutQue_.FreeTensor<float>(norm0Local);
        sumColQue_.FreeTensor<float>(sum1Local);

        for (int64_t iter = 1; iter < tilingData_.num_iters; iter++) {
            LocalTensor<float> normRowLocal = normOutQue_.DeQue<float>();
            CalcRowNorm(normRowLocal, handleNum);

            normOutOfset = normStartOfset + normLoopStride + (2 * iter - 1) * curNormSize;
            CopyNormOut(normRowLocal, curNormSize, normOutOfset);
            normOutQue_.FreeTensor<float>(normRowLocal);

            LocalTensor<float> normColLocal = normOutQue_.DeQue<float>();
            LocalTensor<float> sumColLocal = sumColQue_.DeQue<float>();
            CalcColNorm<false>(normColLocal, sumColLocal, handleNum);

            normOutOfset = normStartOfset + normLoopStride + 2 * iter * curNormSize;
            sumOutOfset = sumStartOfset + sumLoopStride + (2 * iter + 1) * curSumSize;
            CopyNormOut(normColLocal, curNormSize, normOutOfset);
            CopySumOut(sumColLocal, curSumSize, sumOutOfset);
            normOutQue_.FreeTensor<float>(normColLocal);
            sumColQue_.FreeTensor<float>(sumColLocal);

            LocalTensor<float> sumRowLocal = sumRowQue_.DeQue<float>();
            sumOutOfset = sumStartOfset + sumLoopStride + 2 * iter * curSumSize;
            CopySumOut(sumRowLocal, curSumSize, sumOutOfset);
            sumRowQue_.FreeTensor<float>(sumRowLocal);
        }

        LocalTensor<float> normLastLocal = normOutQue_.DeQue<float>();
        ScatterOutFromNorm(normLastLocal, handleNum);
        normOutOfset = normStartOfset + normLoopStride + (iterCnt_ - 1) * curNormSize;
        CopyNormOut(normLastLocal, curNormSize, normOutOfset);
        normOutQue_.FreeTensor<float>(normLastLocal);

        CopyOut(loopIdx, handleNum);
    }
}
} // namespace MhcSinkhorn

#endif
