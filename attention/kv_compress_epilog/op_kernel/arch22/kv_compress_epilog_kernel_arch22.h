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
 * \file kv_compress_epilog_kernel_arch22.h
 * \brief KV compress epilog arch22 (DAV_2201) kernel: quant_mode=1 (int8 动态 per-group 量化), 标准矢量 API
 */

#ifndef KV_COMPRESS_EPILOG_KERNEL_ARCH22_H
#define KV_COMPRESS_EPILOG_KERNEL_ARCH22_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace AscendC;

namespace KvCompressEpilogOps {

constexpr int32_t BYTE_BLOCK_A22 = 32;   // UB 对齐粒度 (字节)
constexpr int64_t SCALE_SLOTS_A22 = 128; // WholeReduceMax 显式 mask 路径 dst 实际写入远超声明的 32B block
                                         // (实测溢出 >=288B 且不被 PipeBarrier<PIPE_V> 确定排空, rowFactor>=2 时
                                         // 末组写跨行污染 amax 槽), 槽位加宽到 512B 使写约束在本组槽内
constexpr int64_t SCALE_BLKS_A22 = 8;      // 组数上限槽位 (d=512/64=7 组, 留 1 组余量)
constexpr float INT8_ABS_MAX_A22 = 127.0f; // int8 量化幅值上限 (兼作 scale=amax/127 的除数)
// f32 工作区采用两个连续平面，消除逐行地址计算并允许跨行单条矢量调用：
//   [0, rf*nope)             pass1 abs / pass2 量化商区 qf（pass1 后允许覆盖原 x）
//   [rf*nope, 2*rf*nope)     scale 广播乘数区；量化后复用为 half 桥接区
// 紧凑 scale 暂存 q16 缓冲区，不覆盖首平面保留的原始 x。
constexpr int64_t F32_WORK_PLANES_A22 = 2;

__aicore__ inline int32_t CeilAlignA22(int32_t a, int32_t b)
{
    return (a + b - 1) / b * b;
}

// GM -> UB 批量搬入 (连续 2D x, srcStride 为元素数)
template <typename T>
__aicore__ inline void CopyInRowsA22(const GlobalTensor<T>& srcGm, const LocalTensor<T>& dstLocal, uint16_t rows,
                                     uint32_t rowElems, uint32_t srcStrideElems)
{
    DataCopyPadExtParams<T> padParams;
    padParams.isPad = false;
    padParams.leftPadding = 0;
    padParams.rightPadding = 0;
    padParams.paddingValue = 0;

    DataCopyExtParams copyParams;
    copyParams.blockCount = rows;
    copyParams.blockLen = rowElems * sizeof(T);
    copyParams.srcStride = srcStrideElems * sizeof(T);
    copyParams.dstStride = 0;
    DataCopyPad(dstLocal, srcGm, copyParams, padParams);
}

// UB -> GM 单行散写 (copyLen 单位: 字节)
template <typename T>
__aicore__ inline void CopyOutRowA22(const GlobalTensor<T>& dstGm, const LocalTensor<T>& srcLocal, uint32_t copyLen)
{
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = copyLen;
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPad(dstGm, srcLocal, copyParams);
}

template <typename T0, typename U, typename T1>
class KvCompressEpilogArch22 {
public:
    __aicore__ inline KvCompressEpilogArch22(TPipe* pipe)
        : pipe_(pipe)
    {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR slotMapping, GM_ADDR kvCache,
                                const KvCompressEpilogTilingData* tilingData);

    __aicore__ inline void Process();

private:
    __aicore__ inline void Compute(const LocalTensor<T1>& kvLocal, const LocalTensor<T0>& xLocal, int64_t rf);
    __aicore__ inline void Scatter(const LocalTensor<T1>& kvLocal, int64_t slotBase, int64_t rf);

    TPipe* pipe_ = nullptr;

    GlobalTensor<T0> xGm;
    GlobalTensor<U> slotMappingGm;
    GlobalTensor<T1> kvCacheGm;

    TQue<QuePosition::VECIN, 2> xQue;
    TQue<QuePosition::VECOUT, 2> kvCacheQue;
    TBuf<QuePosition::VECCALC> f32Buf;   // 每行 F32_ROW_ELEMS_A22 个 f32 工作区 (Cast/Abs/Div 复用)
    TBuf<QuePosition::VECCALC> q16Buf;   // 每行 nopeElems 个 int16 (RNE 中间量, f32->s16->half->int8 链路)
    TBuf<QuePosition::VECCALC> scaleBuf; // amax 缓冲: 每组独占 512B 槽位 (SCALE_SLOTS_A22=128 f32)

    const KvCompressEpilogTilingData* tilingData = nullptr;

    int64_t d_ = 0;
    int64_t kvCacheCol_ = 0;
    int64_t scaleCol_ = 0;
    int64_t perGroupSize_ = 0;
    int64_t nopeElems_ = 0;        // = scaleCol * perGroupSize
    int64_t ropeElems_ = 0;        // = d - nopeElems
    int64_t nopeByteOff_ = 0;      // = ropeElems * sizeof(T0)
    int64_t scaleByteOff_ = 0;     // = nopeByteOff + nopeElems
    int64_t xRowStride_ = 0;       // x 行 GM 步长 (元素)
    int64_t xRowElemsAlign_ = 0;   // x 行 UB 步长 (元素, 32B 对齐)
    int64_t outRowBytesAlign_ = 0; // 输出行 UB 步长 (字节, 32B 对齐)
    int64_t q16RowElemsAlign_ = 0; // q16 行 UB 步长 (元素, 32B 对齐)
};

template <typename T0, typename U, typename T1>
__aicore__ inline void KvCompressEpilogArch22<T0, U, T1>::Init(GM_ADDR x, GM_ADDR slotMapping, GM_ADDR kvCache,
                                                               const KvCompressEpilogTilingData* tilingDataPtr)
{
    tilingData = tilingDataPtr;
    d_ = tilingData->d;
    kvCacheCol_ = tilingData->kvCacheCol;
    scaleCol_ = tilingData->scaleCol;
    perGroupSize_ = tilingData->perGroupSize;
    xRowStride_ = tilingData->xRowStride;
    nopeElems_ = scaleCol_ * perGroupSize_;
    ropeElems_ = d_ - nopeElems_;
    nopeByteOff_ = ropeElems_ * static_cast<int64_t>(sizeof(T0));
    scaleByteOff_ = nopeByteOff_ + nopeElems_;
    xRowElemsAlign_ = CeilAlignA22(static_cast<int32_t>(d_ * sizeof(T0)), BYTE_BLOCK_A22) / sizeof(T0);
    outRowBytesAlign_ = CeilAlignA22(static_cast<int32_t>(kvCacheCol_), BYTE_BLOCK_A22);
    q16RowElemsAlign_ =
        CeilAlignA22(static_cast<int32_t>(nopeElems_ * sizeof(int16_t)), BYTE_BLOCK_A22) / sizeof(int16_t);

    int64_t xGmBaseOffset = GetBlockIdx() * tilingData->rowOfFormerBlock * xRowStride_;
    xGm.SetGlobalBuffer((__gm__ T0*)x + xGmBaseOffset);
    kvCacheGm.SetGlobalBuffer((__gm__ T1*)kvCache);
    slotMappingGm.SetGlobalBuffer((__gm__ U*)slotMapping);

    const int64_t rf = tilingData->rowFactor;
    pipe_->InitBuffer(xQue, 2, rf * xRowElemsAlign_ * sizeof(T0));
    pipe_->InitBuffer(kvCacheQue, 2, rf * outRowBytesAlign_);
    pipe_->InitBuffer(f32Buf, rf * nopeElems_ * F32_WORK_PLANES_A22 * sizeof(float));
    pipe_->InitBuffer(q16Buf, rf * q16RowElemsAlign_ * sizeof(int16_t));
    pipe_->InitBuffer(scaleBuf, rf * SCALE_SLOTS_A22 * SCALE_BLKS_A22 * sizeof(float));
}

template <typename T0, typename U, typename T1>
__aicore__ inline void KvCompressEpilogArch22<T0, U, T1>::Compute(const LocalTensor<T1>& kvLocal,
                                                                  const LocalTensor<T0>& xLocal, int64_t rf)
{
    LocalTensor<uint32_t> rowU32 = kvLocal.template ReinterpretCast<uint32_t>();
    LocalTensor<T0> rowB16 = kvLocal.template ReinterpretCast<T0>();
    LocalTensor<int8_t> rowI8 = kvLocal.template ReinterpretCast<int8_t>();
    LocalTensor<float> f32All = f32Buf.Get<float>();
    LocalTensor<int16_t> q16All = q16Buf.Get<int16_t>();
    LocalTensor<float> scaleAll = scaleBuf.Get<float>();

    const event_t eventVToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_V));
    Duplicate(rowU32, static_cast<uint32_t>(0), static_cast<uint32_t>(rf * outRowBytesAlign_ / sizeof(uint32_t)));
    SetFlag<HardEvent::V_V>(eventVToV);
    WaitFlag<HardEvent::V_V>(eventVToV);

    const uint32_t groupU32 = static_cast<uint32_t>(perGroupSize_);
    const uint32_t scaleColU32 = static_cast<uint32_t>(scaleCol_);
    const uint32_t totalNopeU32 = static_cast<uint32_t>(rf * nopeElems_);
    const int64_t scaleBOff = rf * nopeElems_;
    LocalTensor<float> scaleB = f32All[scaleBOff];

    // rope 按行 stride 一次拷贝；分平面输入使 nope Cast 可整块执行。
    DataCopyParams ropeCopyParams{
        static_cast<uint16_t>(rf), static_cast<uint16_t>(ropeElems_ * sizeof(T0) / BYTE_BLOCK_A22), 0,
        static_cast<uint16_t>((outRowBytesAlign_ - ropeElems_ * sizeof(T0)) / BYTE_BLOCK_A22)};
    DataCopy(rowB16, xLocal[rf * nopeElems_], ropeCopyParams);
    Cast<float, T0>(f32All, xLocal, RoundMode::CAST_NONE, totalNopeU32);
    PipeBarrier<PIPE_V>();

    // Abs 写入第二平面，首平面保留原始 f32 供 pass2 直接做除法。
    Abs(scaleB, f32All, totalNopeU32);
    PipeBarrier<PIPE_V>();

    // 保留跨行 BlockReduceMax；WholeReduceMax 和标量收集按行处理，避免跨行槽位歧义。
    for (int64_t g = 0; g < scaleCol_; g++) {
        BlockReduceMax<float>(scaleAll[g * SCALE_SLOTS_A22], scaleB[g * perGroupSize_], static_cast<int32_t>(rf),
                              groupU32, 128, 1, static_cast<uint8_t>(nopeElems_ / 8));
    }
    PipeBarrier<PIPE_V>();
    for (int64_t r = 0; r < rf; r++) {
        for (int64_t g = 0; g < scaleCol_; g++) {
            WholeReduceMax<float>(scaleAll[896 + r * SCALE_SLOTS_A22 * SCALE_BLKS_A22 + g * 8],
                                  scaleAll[r * SCALE_SLOTS_A22 * SCALE_BLKS_A22 + g * SCALE_SLOTS_A22], 8, 1,
                                  SCALE_SLOTS_A22 * SCALE_BLKS_A22, 1, SCALE_SLOTS_A22 * SCALE_BLKS_A22,
                                  ReduceOrder::ORDER_ONLY_VALUE);
        }
    }
    PipeBarrier<PIPE_V>();

    // q16 在量化输出前尚未使用，复用其前 rf*8 个 f32 槽保存紧凑 scale，保留首平面的原始 x。
    LocalTensor<float> scaleCompact = q16All.template ReinterpretCast<float>();
    const event_t eventVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    const event_t eventSToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    Duplicate(scaleCompact, 1.0f, static_cast<int32_t>(rf * 8));
    SetFlag<HardEvent::V_S>(eventVToS);
    WaitFlag<HardEvent::V_S>(eventVToS);
    for (int64_t r = 0; r < rf; r++) {
        LocalTensor<float> scaleRow = scaleAll[896 + r * 128 * 8];
        for (int64_t g = 0; g < scaleCol_; g++) {
            float amax = scaleRow.GetValue(g * 8);
            scaleCompact.SetValue(r * 8 + g, amax == 0.0f ? INT8_ABS_MAX_A22 : amax);
        }
    }
    SetFlag<HardEvent::S_V>(eventSToV);
    WaitFlag<HardEvent::S_V>(eventSToV);

    Muls(scaleCompact, scaleCompact, 1.0f / INT8_ABS_MAX_A22, static_cast<int32_t>(rf * 8));
    PipeBarrier<PIPE_V>();
    for (int64_t r = 0; r < rf; r++) {
        Cast<T0, float>(rowB16[r * outRowBytesAlign_ / sizeof(T0) + scaleByteOff_ / sizeof(T0)], scaleCompact[r * 8],
                        RoundMode::CAST_RINT, scaleColU32);
    }
    PipeBarrier<PIPE_V>();
    // 就地取倒数作为 Mul 的 broadcast 源。
    Reciprocal<float>(scaleCompact, scaleCompact, static_cast<int32_t>(rf * 8));
    PipeBarrier<PIPE_V>();
    uint32_t srcShape[2] = {scaleColU32, 1};
    uint32_t dstShape[2] = {scaleColU32, groupU32};
    if (rf > 1) {
        // 每次取 8 个 scale（7 个有效值 + 1 个对齐槽），分别广播到 group 内的一个 32B 块。
        // 对齐槽落在下一行起点，会被下一 repeat 覆盖；末行单独 Broadcast，避免越界写。
        BrcbRepeatParams brcbParams(static_cast<uint16_t>(groupU32 / 8), static_cast<uint16_t>(nopeElems_ / 8));
        for (int64_t b = 0; b < groupU32 / 8; b++) {
            Brcb<float>(scaleB[b * 8], scaleCompact, static_cast<uint8_t>(rf - 1), brcbParams);
        }
    }
    Broadcast<float, 2, 1>(scaleB[(rf - 1) * nopeElems_], scaleCompact[(rf - 1) * 8], dstShape, srcShape);
    PipeBarrier<PIPE_V>();

    // 首平面始终保留原始 f32，无需再次从 bf16 重建。
    Mul(f32All, f32All, scaleB, totalNopeU32);
    PipeBarrier<PIPE_V>();
    Cast<int16_t, float>(q16All, f32All, RoundMode::CAST_RINT, totalNopeU32);
    PipeBarrier<PIPE_V>();
    Maxs(q16All, q16All, static_cast<int16_t>(-INT8_ABS_MAX_A22), totalNopeU32);
    Mins(q16All, q16All, static_cast<int16_t>(INT8_ABS_MAX_A22), totalNopeU32);
    PipeBarrier<PIPE_V>();
    LocalTensor<half> h16All = scaleB.template ReinterpretCast<half>();
    Cast<half, int16_t>(h16All, q16All, RoundMode::CAST_NONE, totalNopeU32);
    PipeBarrier<PIPE_V>();
    LocalTensor<int8_t> q8All = q16All.template ReinterpretCast<int8_t>();
    Cast<int8_t, half>(q8All, h16All, RoundMode::CAST_RINT, totalNopeU32);
    PipeBarrier<PIPE_V>();
    DataCopyParams int8CopyParams{static_cast<uint16_t>(rf), static_cast<uint16_t>(nopeElems_ / BYTE_BLOCK_A22), 0,
                                  static_cast<uint16_t>((outRowBytesAlign_ - nopeElems_) / BYTE_BLOCK_A22)};
    DataCopy(rowI8[nopeByteOff_], q8All, int8CopyParams);
}

template <typename T0, typename U, typename T1>
__aicore__ inline void KvCompressEpilogArch22<T0, U, T1>::Scatter(const LocalTensor<T1>& kvLocal, int64_t slotBase,
                                                                  int64_t rf)
{
    // slot 直读 GM, slot==-1 丢弃; 行 GM 地址 = blockIdx * blkStride + posInBlock * rowStride
    const int64_t blkSize = tilingData->kvCacheBlockSize;
    const int64_t blkStride = tilingData->kvCacheBlockStride;
    const int64_t rowStride = tilingData->kvCacheRowStride;
    if ((blkSize & (blkSize - 1)) == 0) {
        int64_t shift = 0;
        while ((static_cast<int64_t>(1) << shift) < blkSize) {
            shift++;
        }
        const int64_t mask = blkSize - 1;
        for (int64_t r = 0; r < rf; r++) {
            int64_t slot = static_cast<int64_t>(slotMappingGm.GetValue(slotBase + r));
            if (slot == -1) {
                continue;
            }
            int64_t gmOffset = (slot >> shift) * blkStride + (slot & mask) * rowStride;
            CopyOutRowA22(kvCacheGm[gmOffset], kvLocal[r * outRowBytesAlign_], static_cast<uint32_t>(kvCacheCol_));
        }
        return;
    }
    for (int64_t r = 0; r < rf; r++) {
        int64_t slot = static_cast<int64_t>(slotMappingGm.GetValue(slotBase + r));
        if (slot == -1) {
            continue;
        }
        int64_t block = slot / blkSize;
        int64_t posInBlock = slot % blkSize;
        int64_t gmOffset = block * blkStride + posInBlock * rowStride;
        CopyOutRowA22(kvCacheGm[gmOffset], kvLocal[r * outRowBytesAlign_], static_cast<uint32_t>(kvCacheCol_));
    }
}

template <typename T0, typename U, typename T1>
__aicore__ inline void KvCompressEpilogArch22<T0, U, T1>::Process()
{
    int64_t rowOuterLoop =
        (GetBlockIdx() == GetBlockNum() - 1) ? tilingData->rowLoopOfTailBlock : tilingData->rowLoopOfFormerBlock;
    int64_t tailRowFactor = (GetBlockIdx() == GetBlockNum() - 1) ? tilingData->tailRowFactorOfTailBlock :
                                                                   tilingData->tailRowFactorOfFormerBlock;
    if (rowOuterLoop <= 0) {
        return;
    }
    const int64_t rowFactorC = tilingData->rowFactor;
    const int64_t slotBlkBase = GetBlockIdx() * tilingData->rowOfFormerBlock;
    const uint32_t nopeCol = static_cast<uint32_t>(nopeElems_);
    const uint32_t ropeCol = static_cast<uint32_t>(ropeElems_);
    const uint32_t nopeSrcStride = static_cast<uint32_t>(xRowStride_ - nopeElems_);
    const uint32_t ropeSrcStride = static_cast<uint32_t>(xRowStride_ - ropeElems_);

    int64_t rf0 = (rowOuterLoop == 1) ? tailRowFactor : rowFactorC;
    LocalTensor<T0> x0 = xQue.template AllocTensor<T0>();
    CopyInRowsA22(xGm[0], x0, static_cast<uint16_t>(rf0), nopeCol, nopeSrcStride);
    CopyInRowsA22(xGm[nopeElems_], x0[rf0 * nopeElems_], static_cast<uint16_t>(rf0), ropeCol, ropeSrcStride);
    xQue.template EnQue(x0);

    LocalTensor<T1> prevKv;
    int64_t prevSlotBase = 0;
    int64_t prevRF = 0;
    bool havePrev = false;

    for (int64_t i = 0; i < rowOuterLoop; i++) {
        int64_t curRowFactor = (i == rowOuterLoop - 1) ? tailRowFactor : rowFactorC;
        // 预取下一块搬入 (其 MTE2 与本块量化、上一块散写并行)
        if (i + 1 < rowOuterLoop) {
            int64_t nextRF = (i + 1 == rowOuterLoop - 1) ? tailRowFactor : rowFactorC;
            int64_t nextXBase = (i + 1) * rowFactorC * d_;
            LocalTensor<T0> xn = xQue.template AllocTensor<T0>();
            CopyInRowsA22(xGm[nextXBase], xn, static_cast<uint16_t>(nextRF), nopeCol, nopeSrcStride);
            CopyInRowsA22(xGm[nextXBase + nopeElems_], xn[nextRF * nopeElems_], static_cast<uint16_t>(nextRF), ropeCol,
                          ropeSrcStride);
            xQue.template EnQue(xn);
        }
        // 量化本块 (VEC)
        LocalTensor<T0> xl = xQue.template DeQue<T0>();
        LocalTensor<T1> curKv = kvCacheQue.template AllocTensor<T1>();
        Compute(curKv, xl, curRowFactor);
        xQue.template FreeTensor(xl);
        kvCacheQue.template EnQue(curKv);

        if (havePrev) {
            Scatter(prevKv, prevSlotBase, prevRF);
            kvCacheQue.template FreeTensor(prevKv);
        }
        prevKv = kvCacheQue.template DeQue<T1>();
        prevSlotBase = slotBlkBase + i * rowFactorC;
        prevRF = curRowFactor;
        havePrev = true;
    }
    if (havePrev) {
        Scatter(prevKv, prevSlotBase, prevRF);
        kvCacheQue.template FreeTensor(prevKv);
    }
}

} // namespace KvCompressEpilogOps

#endif // KV_COMPRESS_EPILOG_KERNEL_ARCH22_H
