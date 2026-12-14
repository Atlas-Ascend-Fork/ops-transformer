/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KV_COMPRESS_EPILOG_QUANT_HIF4_H
#define KV_COMPRESS_EPILOG_QUANT_HIF4_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kv_compress_epilog_quant_hif_common.h"

namespace KvCompressEpilogHif4Ops {
using namespace AscendC;
using KvCompressEpilogHifCommon::KCE_HIF_GROUP_ELE_NUM;
using KvCompressEpilogHifCommon::KCE_HIF_QUE_DEPTH;
using KvCompressEpilogHifCommon::KCE_HIF_SCALE_ROW_ALIGN;
using KvCompressEpilogHifCommon::KCE_HIF_VL_U32;

constexpr int64_t KCE_HIF4_GROUP_BYTE_NUM = 32; // 64 * 0.5 byte
constexpr int64_t DQ_HIFP4_CAST_COPYOUT_PACK4_NUM = 4;
constexpr int64_t DIGIT_TWO = 2;
constexpr int64_t DIGIT_FOUR = 4;
constexpr int64_t DIGIT_EIGHT = 8;
// 紧凑 scale 暂存尾部预留 512B
constexpr int64_t KCE_HIF4_SCALE_PACK_SLACK = 512;
// 输出槽 data 段与 maxper4 工作区共用：maxper4 生命期止于 VF 链前段，ComputeOut 覆写为量化结果
// 各 VF 阶段每迭代处理的 group 数(与 host 侧对齐约束联动)，满块/尾块循环数在 Process 内派生
static constexpr int64_t HIFP4_OUTPUT_REG_ONELOOP_GROUP_NUM = 8;         // ComputeMaxPer4/ComputeTmpScale
static constexpr int64_t HIFP4_OUTPUT_SCALE_REG_ONELOOP_GROUP_NUM = 256; // ComputeEa/ComputeScale
static constexpr int64_t HIFP4_MAXPER8_REG_ONELOOP_GROUP_NUM = 16;       // ComputeMaxPer8
static constexpr int64_t HIFP4_OUT_REG_ONELOOP_GROUP_NUM = 2;            // ComputeOut(每 128 元素寄存器)
// LayoutV: 1 = layout1 平铺 2D（cache [N, rowStride]，slot 即行号，行落点 slot * rowStride）；
//         2 = layout2 分页 4D（token bundle 落点 block * blockStride + pos * bundleSize）。
template <typename ST, typename TSlot, uint32_t LayoutV>
class KvCompressEpilogHif4Kernel {
public:
    __aicore__ inline explicit KvCompressEpilogHif4Kernel(TPipe* pipe)
        : pipe_(pipe)
    {}

    __aicore__ inline void Init(GM_ADDR cache, GM_ADDR x, GM_ADDR slotMapping,
                                const KvCompressEpilogTilingData* __restrict tilingData);
    __aicore__ inline void Process();

protected:
    __aicore__ inline int64_t LoopCount() const
    {
        return GetBlockIdx() == GetBlockNum() - 1 ? tilingData_->rowLoopOfTailBlock : tilingData_->rowLoopOfFormerBlock;
    }
    __aicore__ inline int64_t RowsInLoop(int64_t loop, int64_t loops) const
    {
        if (loop != loops - 1) {
            return tilingData_->rowFactor;
        }
        const int64_t tail = GetBlockIdx() == GetBlockNum() - 1 ? tilingData_->tailRowFactorOfTailBlock :
                                                                  tilingData_->tailRowFactorOfFormerBlock;
        // 尾批行数由 tiling 给出（整除时即满批 rowFactor）
        return tail == 0 ? tilingData_->rowFactor : tail;
    }
    // cache 行 data 段落点：layout1 slot*rowStride；layout2 block*blockStride + pos*bundleSize
    __aicore__ inline int64_t CacheDataOffset(int64_t slot) const
    {
        if constexpr (LayoutV == 2) {
            const int64_t block = slot / tilingData_->kvCacheBlockSize;
            const int64_t pos = slot % tilingData_->kvCacheBlockSize;
            return block * tilingData_->kvCacheBlockStride + pos * tilingData_->layout2TokenBundleSize;
        } else {
            return slot * tilingData_->kvCacheRowStride;
        }
    }

    __aicore__ inline int64_t CopyInRows(int64_t loop, int64_t rows);
    __aicore__ inline void Scatter(int64_t validRows);
    __aicore__ inline void ComputeAll(int64_t rows, int64_t regLoop, int64_t maxPer8RegLoop, int64_t eaRegLoop,
                                      int64_t scaleRegLoop, int64_t outRegLoop, __ubuf__ uint16_t* scalePadAddr);
    __aicore__ inline void ComputeMaxPer4(uint16_t regLoop, __ubuf__ float* xAddr1, __ubuf__ uint16_t* maxPer4BufAddr);
    __aicore__ inline void ComputeMaxPer8(uint16_t maxPer8RegLoop, __ubuf__ uint16_t* maxPer4BufReadAddr,
                                          __ubuf__ uint16_t* max64RawBufAddr, __ubuf__ uint16_t* maxPer8BufAddr);
    __aicore__ inline void ComputeEa(uint16_t eaRegLoop, __ubuf__ uint16_t* max64RawReadAddr,
                                     __ubuf__ uint16_t* e8BufAddr, __ubuf__ uint16_t* eaRecBufAddr);
    __aicore__ inline void ComputeTmpScale(uint16_t regLoop, __ubuf__ uint16_t* maxPer4BufRead2Addr,
                                           __ubuf__ uint16_t* maxPer8BufReadAddr, __ubuf__ uint16_t* e8BufRead1Addr,
                                           __ubuf__ uint32_t* e1p8BufAddr, __ubuf__ uint8_t* e1p16BufAddr,
                                           __ubuf__ uint16_t* tmpScaleAddr);
    __aicore__ inline void ComputeScale(uint16_t scaleRegLoop, __ubuf__ uint8_t* e8BufRead2Addr,
                                        __ubuf__ uint8_t* e1p8BufReadAddr, __ubuf__ uint8_t* e1p16BufReadAddr,
                                        __ubuf__ uint16_t* scaleAddr);
    // 把紧凑 scale（行距 scaleRowBytes_）重排为 32B 行距（scaleRowStride_）的 UB 布局
    __aicore__ inline void RepackScale(uint16_t rows, __ubuf__ uint32_t* packedAddr, __ubuf__ uint32_t* padAddr);
    __aicore__ inline void ComputeOut(uint16_t outRegLoop, __ubuf__ ST* xAddr2, __ubuf__ uint16_t* tmpScaleReadAddr,
                                      __ubuf__ int32_t* yAddr);

private:
    const KvCompressEpilogTilingData* __restrict tilingData_{nullptr};
    TPipe* pipe_{nullptr};
    int64_t blockIdx_{0};
    // Eb/Ec 比较阈值
    bfloat16_t e8Thresh_ = static_cast<bfloat16_t>(4.0F);
    bfloat16_t e16Thresh_ = static_cast<bfloat16_t>(2.0F);

    TQue<QuePosition::VECIN, KCE_HIF_QUE_DEPTH> inQueueX_;
    TQue<QuePosition::VECOUT, KCE_HIF_QUE_DEPTH> outQueue_;
    TQue<QuePosition::VECOUT, KCE_HIF_QUE_DEPTH> scalePadQueue_;
    TBuf<TPosition::VECCALC> slotBuf_;

    TBuf<TPosition::VECCALC> bufScalePacked_;
    TBuf<TPosition::VECCALC> bufE8_;
    TBuf<TPosition::VECCALC> buf1E8_;
    TBuf<TPosition::VECCALC> buf1E16_;
    TBuf<TPosition::VECCALC> bufTmpScale_;
    TBuf<TPosition::VECCALC> bufMaxPer8_;
    TBuf<TPosition::VECCALC> bufMax64Raw_;
    TBuf<TPosition::VECCALC> bufEaRec_;

    GlobalTensor<ST> xGm_;
    GlobalTensor<TSlot> slotGm_;
    GlobalTensor<uint8_t> yGm_;

    DataCopyExtParams dataCopyInParams_;
    DataCopyExtParams dataCopyOutParams_;
    DataCopyExtParams dataCopyOutScaleParams_;
    DataCopyPadExtParams<ST> padParams_;

    int64_t sysRegLen_ = 256;
    int64_t gmCopyInRegStep_ = 0;
    int64_t gmCopyOutRegStep_ = 0;
    int64_t gmCopyOutScaleRegStep_ = 0;
    int64_t gmCopyInRegStep2_ = 0;
    int64_t gmCopyTmpBufE8Step_ = 0;
    int64_t gmCopyTmpBufOtherStep_ = 0;

    // RepackScale 的行内定值（不随批变化，Init 中算好）
    uint32_t colsPerRow = 0; // 行内 group 数（= groupsPerRow_），内层循环的 lane 计数
    uint32_t padCols = 0;    // 32B 对齐行距，单位：uint32 word
    uint16_t rowVecNum = 0;  // 每行向量数 = ceil(colsPerRow / KCE_HIF_VL_U32)

    int64_t groupsPerRow_ = 0;     // 单行 group 数 = d / 64（ValidateShapes 保证 d % 64 == 0）
    int64_t rowFactor_ = 0;        // 批内行数（tiling group 容量公式得出）
    int64_t scaleSegOffBytes_ = 0; // 输出槽内 scale 段字节偏移 = 每行 data 段字节数 = d/2
    int64_t scaleRowBytes_ = 0;    // 单行 scale 字节数 = (d/64)*4 = d/16
    int64_t scaleRowStride_ = 0;   // scale 行在 UB 中的占用 = RoundUp(scaleRowBytes_, 32)
    constexpr static Reg::CastTrait castTrait_ = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                  Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    constexpr static Reg::CastTrait castTraitReciprocalCast = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                                               Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
};

template <typename ST, typename TSlot, uint32_t LayoutV>
__aicore__ inline void KvCompressEpilogHif4Kernel<ST, TSlot, LayoutV>::Init(
    GM_ADDR cache, GM_ADDR x, GM_ADDR slotMapping, const KvCompressEpilogTilingData* __restrict tilingData)
{
    tilingData_ = tilingData;
    blockIdx_ = GetBlockIdx();
    const int64_t d = tilingData_->d;
    groupsPerRow_ = d / KCE_HIF_GROUP_ELE_NUM;
    rowFactor_ = tilingData_->rowFactor;
    const int64_t alignGroupNum = tilingData_->alignGroupNum;

    xGm_.SetGlobalBuffer((__gm__ ST*)x);
    slotGm_.SetGlobalBuffer((__gm__ TSlot*)slotMapping);
    yGm_.SetGlobalBuffer((__gm__ uint8_t*)cache);

    scaleRowBytes_ = groupsPerRow_ * sizeof(float);
    scaleRowStride_ =
        (scaleRowBytes_ + KCE_HIF_SCALE_ROW_ALIGN - 1) / KCE_HIF_SCALE_ROW_ALIGN * KCE_HIF_SCALE_ROW_ALIGN;

    pipe_->InitBuffer(inQueueX_, KCE_HIF_QUE_DEPTH, alignGroupNum * KCE_HIF_GROUP_ELE_NUM * sizeof(ST));
    pipe_->InitBuffer(outQueue_, KCE_HIF_QUE_DEPTH, alignGroupNum * KCE_HIF4_GROUP_BYTE_NUM);
    pipe_->InitBuffer(scalePadQueue_, KCE_HIF_QUE_DEPTH, rowFactor_ * scaleRowStride_);
    pipe_->InitBuffer(slotBuf_, (rowFactor_ * static_cast<int64_t>(sizeof(TSlot)) + KCE_HIF_SCALE_ROW_ALIGN - 1) /
                                    KCE_HIF_SCALE_ROW_ALIGN * KCE_HIF_SCALE_ROW_ALIGN);

    pipe_->InitBuffer(bufScalePacked_, alignGroupNum * sizeof(float) + KCE_HIF4_SCALE_PACK_SLACK);

    pipe_->InitBuffer(bufE8_, alignGroupNum * sizeof(int16_t));
    pipe_->InitBuffer(buf1E8_, alignGroupNum * sizeof(int32_t));
    pipe_->InitBuffer(buf1E16_, alignGroupNum * sizeof(int16_t));
    pipe_->InitBuffer(bufTmpScale_, alignGroupNum * 32 * sizeof(int16_t)); // 64B / group
    pipe_->InitBuffer(bufMax64Raw_, alignGroupNum * sizeof(uint16_t));
    pipe_->InitBuffer(bufEaRec_, alignGroupNum * sizeof(uint16_t));
    pipe_->InitBuffer(bufMaxPer8_, alignGroupNum * 8 * sizeof(int16_t)); // 16B / group
    scaleSegOffBytes_ = groupsPerRow_ * KCE_HIF4_GROUP_BYTE_NUM;

    dataCopyInParams_.blockCount = 1;
    dataCopyInParams_.blockLen = static_cast<uint32_t>(d * sizeof(ST));
    dataCopyInParams_.srcStride = 0;
    dataCopyInParams_.dstStride = 0;

    // 每行 data 段 d/2 字节 + scale 段 (d/64)*4 字节，行内布局 [data | scale]
    dataCopyOutParams_.blockCount = 1;
    dataCopyOutParams_.blockLen = static_cast<uint32_t>(groupsPerRow_ * KCE_HIF4_GROUP_BYTE_NUM);
    dataCopyOutParams_.srcStride = 0;
    dataCopyOutParams_.dstStride = 0;
    dataCopyOutScaleParams_.blockCount = 1;
    dataCopyOutScaleParams_.blockLen = static_cast<uint32_t>(groupsPerRow_ * sizeof(float));
    dataCopyOutScaleParams_.srcStride = 0;
    dataCopyOutScaleParams_.dstStride = 0;

    padParams_.isPad = false;
    padParams_.leftPadding = 0;
    padParams_.rightPadding = 0;

    gmCopyInRegStep_ = sysRegLen_ / sizeof(float) * 2;
    gmCopyOutRegStep_ = sysRegLen_ / sizeof(int32_t) / DQ_HIFP4_CAST_COPYOUT_PACK4_NUM; // 16：每 64B 打包段 4 group
    gmCopyOutScaleRegStep_ = sysRegLen_ / sizeof(float);
    gmCopyInRegStep2_ = sysRegLen_ / sizeof(ST);
    gmCopyTmpBufE8Step_ = sysRegLen_ * DIGIT_TWO;
    gmCopyTmpBufOtherStep_ = sysRegLen_;

    colsPerRow = static_cast<uint32_t>(groupsPerRow_);
    padCols = static_cast<uint32_t>(scaleRowStride_ / DIGIT_FOUR);
    rowVecNum = static_cast<uint16_t>((colsPerRow + KCE_HIF_VL_U32 - 1) / KCE_HIF_VL_U32);
}

template <typename ST, typename TSlot, uint32_t LayoutV>
__aicore__ inline int64_t KvCompressEpilogHif4Kernel<ST, TSlot, LayoutV>::CopyInRows(int64_t loop, int64_t rows)
{
    // 逐行读 slot，无效行跳过；有效行紧排搬入 xLocal（第 valid 行落在 valid*d 元素），
    // 有效 slot 记入 UB slotBuf_，供 Scatter 直接使用，返回本批有效行数。
    LocalTensor<ST> xLocal = inQueueX_.template AllocTensor<ST>();
    LocalTensor<TSlot> slotLocal = slotBuf_.Get<TSlot>();
    const int64_t baseRow = blockIdx_ * tilingData_->rowOfFormerBlock + loop * rowFactor_;
    const int64_t d = tilingData_->d;

    int64_t validRows = 0;
    for (int64_t r = 0; r < rows; r++) {
        const int64_t slot = static_cast<int64_t>(slotGm_.GetValue(baseRow + r));
        if (slot < 0 || slot >= tilingData_->cacheRows) {
            continue;
        }
        slotLocal.SetValue(validRows, static_cast<TSlot>(slot));
        DataCopyPad(xLocal[validRows * d], xGm_[(baseRow + r) * d], dataCopyInParams_, padParams_, true);
        validRows++;
    }
    inQueueX_.template EnQue(xLocal);
    return validRows;
}

template <typename ST, typename TSlot, uint32_t LayoutV>
__aicore__ inline void KvCompressEpilogHif4Kernel<ST, TSlot, LayoutV>::Scatter(int64_t validRows)
{
    // 紧排后的前 validRows 行全部有效，直接按 slotBuf_ 里的落点搬出 cache 行
    // [data d/2B | scale (d/64)*4B]
    LocalTensor<uint8_t> yLocal = outQueue_.template DeQue<uint8_t>();
    LocalTensor<uint8_t> scaleLocal = scalePadQueue_.template DeQue<uint8_t>();
    LocalTensor<TSlot> slotLocal = slotBuf_.Get<TSlot>();

    const int64_t dataRowBytes = groupsPerRow_ * KCE_HIF4_GROUP_BYTE_NUM;
    for (int64_t r = 0; r < validRows; r++) {
        const int64_t slot = static_cast<int64_t>(slotLocal.GetValue(r));
        const int64_t gmOffset = CacheDataOffset(slot);
        DataCopyPad(yGm_[gmOffset], yLocal[r * dataRowBytes], dataCopyOutParams_);
        DataCopyPad(yGm_[gmOffset + scaleSegOffBytes_], scaleLocal[r * scaleRowStride_], dataCopyOutScaleParams_);
    }
    outQueue_.template FreeTensor(yLocal);
    scalePadQueue_.template FreeTensor(scaleLocal);
}

template <typename ST, typename TSlot, uint32_t LayoutV>
__aicore__ inline void KvCompressEpilogHif4Kernel<ST, TSlot, LayoutV>::ComputeAll(
    int64_t rows, int64_t regLoop, int64_t maxPer8RegLoop, int64_t eaRegLoop, int64_t scaleRegLoop, int64_t outRegLoop,
    __ubuf__ uint16_t* scalePadAddr)
{
    LocalTensor<ST> x = inQueueX_.template DeQue<ST>();
    LocalTensor<uint8_t> y = outQueue_.template AllocTensor<uint8_t>();
    // 紧凑 scale 暂存：ComputeScale 按 4B/group 紧凑写出，RepackScale 再重排进 32B 行距的输出槽
    LocalTensor<uint8_t> packedScale = bufScalePacked_.Get<uint8_t>();

    LocalTensor<uint16_t> e8buf = bufE8_.Get<uint16_t>();
    LocalTensor<uint8_t> e1p8buf = buf1E8_.Get<uint8_t>();
    LocalTensor<uint8_t> e1p16buf = buf1E16_.Get<uint8_t>();
    LocalTensor<uint16_t> tmpscale = bufTmpScale_.Get<uint16_t>();
    LocalTensor<uint16_t> maxper8 = bufMaxPer8_.Get<uint16_t>();
    LocalTensor<uint16_t> max64raw = bufMax64Raw_.Get<uint16_t>();
    LocalTensor<uint16_t> earec = bufEaRec_.Get<uint16_t>();

    auto xAddr1 = (__ubuf__ float*)x.GetPhyAddr();
    auto xAddr2 = (__ubuf__ ST*)x.GetPhyAddr();
    auto yAddr = (__ubuf__ int32_t*)y.GetPhyAddr();
    auto scaleAddr = (__ubuf__ uint16_t*)packedScale.GetPhyAddr();

    auto e8BufAddr = (__ubuf__ uint16_t*)e8buf.GetPhyAddr();
    auto e8BufAddr2 = (__ubuf__ uint8_t*)e8buf.GetPhyAddr();
    auto e1p8BufAddr = (__ubuf__ uint32_t*)e1p8buf.GetPhyAddr();
    auto e1p16BufAddr = (__ubuf__ uint8_t*)e1p16buf.GetPhyAddr();
    auto tmpScaleAddr = (__ubuf__ uint16_t*)tmpscale.GetPhyAddr();
    // maxper4 工作区与 y 输出槽共用：生命期止于 VF 链前段，ComputeOut 覆写为量化结果
    auto maxPer4BufAddr = (__ubuf__ uint16_t*)y.GetPhyAddr();
    auto maxPer8BufAddr = (__ubuf__ uint16_t*)maxper8.GetPhyAddr();
    auto max64RawBufAddr = (__ubuf__ uint16_t*)max64raw.GetPhyAddr();
    auto eaRecBufAddr = (__ubuf__ uint16_t*)earec.GetPhyAddr();

    auto e8BufRead2Addr = e8BufAddr2;
    auto e1p8BufReadAddr = (__ubuf__ uint8_t*)e1p8buf.GetPhyAddr();
    auto e1p16BufReadAddr = e1p16BufAddr;
    auto tmpScaleReadAddr = tmpScaleAddr;
    auto maxPer4BufReadAddr = maxPer4BufAddr;
    auto maxPer4BufRead2Addr = maxPer4BufAddr;
    auto maxPer8BufReadAddr = maxPer8BufAddr;
    auto max64RawReadAddr = max64RawBufAddr;

    // 6 个相位共用同一 __VEC_SCOPE__（相位间 UB 读写依赖由向量核按序执行保证）
    {
        ComputeMaxPer4(static_cast<uint16_t>(regLoop), xAddr1, maxPer4BufAddr);
        ComputeMaxPer8(static_cast<uint16_t>(maxPer8RegLoop), maxPer4BufReadAddr, max64RawBufAddr, maxPer8BufAddr);
        ComputeEa(static_cast<uint16_t>(eaRegLoop), max64RawReadAddr, e8BufAddr, eaRecBufAddr);
        ComputeTmpScale(static_cast<uint16_t>(regLoop), maxPer4BufRead2Addr, maxPer8BufReadAddr, e8BufAddr, e1p8BufAddr,
                        e1p16BufAddr, tmpScaleAddr);
        ComputeScale(static_cast<uint16_t>(scaleRegLoop), e8BufRead2Addr, e1p8BufReadAddr, e1p16BufReadAddr, scaleAddr);
        ComputeOut(static_cast<uint16_t>(outRegLoop), xAddr2, tmpScaleReadAddr, yAddr);
    }
    // 紧凑 scale -> 32B 行距输出槽（Scatter 逐行搬出时 UB 源地址恒 32B 对齐）
    RepackScale(static_cast<uint16_t>(rows), (__ubuf__ uint32_t*)scaleAddr, (__ubuf__ uint32_t*)scalePadAddr);

    outQueue_.template EnQue(y);
    inQueueX_.template FreeTensor(x);
}

template <typename ST, typename TSlot, uint32_t LayoutV>
__aicore__ inline void KvCompressEpilogHif4Kernel<ST, TSlot, LayoutV>::RepackScale(uint16_t rows,
                                                                                   __ubuf__ uint32_t* packedAddr,
                                                                                   __ubuf__ uint32_t* padAddr)
{
    __VEC_SCOPE__
    {
        Reg::RegTensor<uint32_t> vreg;
        Reg::UnalignRegForLoad ureg;
        __ubuf__ uint32_t* srcRow = packedAddr;
        __ubuf__ uint32_t* dstRow = padAddr;
        for (uint16_t r = 0; r < rows; r++) {
            uint32_t sreg = colsPerRow;
            for (uint16_t vecIdx = 0; vecIdx < rowVecNum; vecIdx++) {
                Reg::MaskReg mask = Reg::UpdateMask<uint32_t>(sreg);
                Reg::LoadUnAlignPre(ureg, srcRow + vecIdx * KCE_HIF_VL_U32);
                Reg::LoadUnAlign(vreg, ureg, srcRow + vecIdx * KCE_HIF_VL_U32);
                Reg::DataCopy<uint32_t, Reg::StoreDist::DIST_NORM_B32>(dstRow + vecIdx * KCE_HIF_VL_U32, vreg, mask);
            }
            srcRow += colsPerRow;
            dstRow += padCols;
        }
    }
}

template <typename ST, typename TSlot, uint32_t LayoutV>
__aicore__ inline void KvCompressEpilogHif4Kernel<ST, TSlot, LayoutV>::ComputeMaxPer4(uint16_t regLoop,
                                                                                      __ubuf__ float* xAddr1,
                                                                                      __ubuf__ uint16_t* maxPer4BufAddr)
{
    __VEC_SCOPE__
    {
        Reg::RegTensor<ST> vregIn1, vregIn2, vregIn3, vregIn4, vregMax1, vregMax2, vregOut;
        Reg::RegTensor<bfloat16_t> vregOutbf16;
        Reg::RegTensor<uint16_t> expMaskBF16;
        Reg::MaskReg maskAll = Reg::CreateMask<uint8_t>();
        Reg::Duplicate(expMaskBF16, 0x7fff);
        static constexpr Reg::CastTrait castTraitHalf2Bf16 = {Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN,
                                                              Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        // 2 条双目载入各走独立指针（相差 1 记录，步长 2 记录）
        __ubuf__ float* xStream0 = xAddr1;
        __ubuf__ float* xStream1 = xAddr1 + gmCopyInRegStep_;
        for (uint16_t loopIdx = 0; loopIdx < regLoop; loopIdx++) {
            Reg::DataCopy<float, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B32>(
                (Reg::RegTensor<float>&)vregIn1, (Reg::RegTensor<float>&)vregIn2, xStream0,
                gmCopyInRegStep_ * DIGIT_TWO);
            Reg::And((Reg::RegTensor<uint16_t>&)vregIn1, (Reg::RegTensor<uint16_t>&)vregIn1, expMaskBF16, maskAll);
            Reg::And((Reg::RegTensor<uint16_t>&)vregIn2, (Reg::RegTensor<uint16_t>&)vregIn2, expMaskBF16, maskAll);
            Reg::DataCopy<float, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B32>(
                (Reg::RegTensor<float>&)vregIn3, (Reg::RegTensor<float>&)vregIn4, xStream1,
                gmCopyInRegStep_ * DIGIT_TWO);
            Reg::And((Reg::RegTensor<uint16_t>&)vregIn3, (Reg::RegTensor<uint16_t>&)vregIn3, expMaskBF16, maskAll);
            Reg::And((Reg::RegTensor<uint16_t>&)vregIn4, (Reg::RegTensor<uint16_t>&)vregIn4, expMaskBF16, maskAll);
            Reg::Max(vregMax1, vregIn1, vregIn2, maskAll);
            Reg::Max(vregMax2, vregIn3, vregIn4, maskAll);
            Reg::DeInterleave(vregMax1, vregMax2, vregMax1, vregMax2);
            Reg::Max(vregOut, vregMax1, vregMax2, maskAll);
            if constexpr (IsSameType<ST, half>::value) {
                Reg::Cast<bfloat16_t, ST, castTraitHalf2Bf16>(vregOutbf16, vregOut, maskAll);
                Reg::DataCopy<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(
                    maxPer4BufAddr, (Reg::RegTensor<uint16_t>&)vregOutbf16, gmCopyInRegStep2_, maskAll);
            } else {
                Reg::DataCopy<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(
                    maxPer4BufAddr, (Reg::RegTensor<uint16_t>&)vregOut, gmCopyInRegStep2_, maskAll);
            }
        }
    }
    return;
}

template <typename ST, typename TSlot, uint32_t LayoutV>
__aicore__ inline void KvCompressEpilogHif4Kernel<ST, TSlot, LayoutV>::ComputeMaxPer8(
    uint16_t maxPer8RegLoop, __ubuf__ uint16_t* maxPer4BufReadAddr, __ubuf__ uint16_t* max64RawBufAddr,
    __ubuf__ uint16_t* maxPer8BufAddr)
{
    __VEC_SCOPE__
    {
        Reg::RegTensor<bfloat16_t> vreg0Maxper4, vreg1Maxper4, vreg0Maxper8, vreg0Maxper64, vreg1Maxper64;
        Reg::UnalignReg ureg1;
        Reg::MaskReg maskAll = Reg::CreateMask<uint8_t>();
        // 本循环只算 max8/max64；max64 由 ReduceMaxWithDataBlock 压缩暂存(每寄存器 8 有效值)，
        // Ea 的 Mul(1/7)+Cast(E6M2) 移到压缩数据上的 ComputeEa 执行
        for (uint16_t loopIdx = 0; loopIdx < maxPer8RegLoop; loopIdx++) {
            Reg::DataCopy<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B16>(
                (Reg::RegTensor<uint16_t>&)vreg0Maxper4, (Reg::RegTensor<uint16_t>&)vreg1Maxper4, maxPer4BufReadAddr,
                gmCopyInRegStep2_ * DIGIT_TWO);
            Reg::Max(vreg0Maxper8, vreg0Maxper4, vreg1Maxper4, maskAll);
            Reg::Interleave(vreg0Maxper4, vreg1Maxper4, vreg0Maxper4, vreg1Maxper4);

            Reg::ReduceMaxWithDataBlock<uint16_t>((Reg::RegTensor<uint16_t>&)vreg0Maxper64,
                                                  (Reg::RegTensor<uint16_t>&)vreg0Maxper4, maskAll);
            Reg::ReduceMaxWithDataBlock<uint16_t>((Reg::RegTensor<uint16_t>&)vreg1Maxper64,
                                                  (Reg::RegTensor<uint16_t>&)vreg1Maxper4, maskAll);

            Reg::DataCopy<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(
                maxPer8BufAddr, (Reg::RegTensor<uint16_t>&)vreg0Maxper8, gmCopyInRegStep2_, maskAll);
            Reg::DataCopyUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(
                max64RawBufAddr, (Reg::RegTensor<uint16_t>&)vreg0Maxper64, ureg1, 8);
            Reg::DataCopyUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(
                max64RawBufAddr, (Reg::RegTensor<uint16_t>&)vreg1Maxper64, ureg1, 8);
        }
        Reg::DataCopyUnAlignPost(max64RawBufAddr, ureg1, 0);
    }
    return;
}

template <typename ST, typename TSlot, uint32_t LayoutV>
__aicore__ inline void KvCompressEpilogHif4Kernel<ST, TSlot, LayoutV>::ComputeEa(uint16_t eaRegLoop,
                                                                                 __ubuf__ uint16_t* max64RawReadAddr,
                                                                                 __ubuf__ uint16_t* e8BufAddr,
                                                                                 __ubuf__ uint16_t* eaRecBufAddr)
{
    __VEC_SCOPE__
    {
        Reg::RegTensor<bfloat16_t> vreg0Max64, vreg1Max64;
        Reg::RegTensor<uint16_t> vreg0E6m2, vreg1E6m2, vregBf16E6M2ScaleBias;
        Reg::MaskReg maskAll = Reg::CreateMask<uint8_t>();
        Reg::Duplicate(vregBf16E6M2ScaleBias, 0x3e12); // ≈1/7 (Ea = Vmax/7 后取 E6M2)
        static constexpr Reg::CastTrait castTraitE6M2 = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                                         Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        // 在压缩后的 max64 上换算 Ea，fp8 码字写入 e8 缓冲；
        // ReciprocalCast(E6M2→bf16) 移至 ComputeTmpScale，经 e8 缓冲内存往返物化后执行
        __ubuf__ uint16_t* m64Stream0 = max64RawReadAddr;
        __ubuf__ uint16_t* m64Stream1 = max64RawReadAddr + gmCopyInRegStep2_;
        __ubuf__ uint16_t* e8Stream0 = e8BufAddr;
        __ubuf__ uint16_t* e8Stream1 = e8BufAddr + gmCopyInRegStep2_;
        for (uint16_t loopIdx = 0; loopIdx < eaRegLoop; loopIdx++) {
            Reg::DataCopy<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_NORM>(
                (Reg::RegTensor<uint16_t>&)vreg0Max64, m64Stream0, gmCopyInRegStep2_ * DIGIT_TWO);
            Reg::DataCopy<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_NORM>(
                (Reg::RegTensor<uint16_t>&)vreg1Max64, m64Stream1, gmCopyInRegStep2_ * DIGIT_TWO);
            Reg::Mul(vreg0Max64, vreg0Max64, (Reg::RegTensor<bfloat16_t>&)vregBf16E6M2ScaleBias, maskAll);
            Reg::Mul(vreg1Max64, vreg1Max64, (Reg::RegTensor<bfloat16_t>&)vregBf16E6M2ScaleBias, maskAll);
            Reg::Cast<fp8_e6m2_t, bfloat16_t, castTraitE6M2>((Reg::RegTensor<fp8_e6m2_t>&)vreg0E6m2, vreg0Max64,
                                                             maskAll); // 只有前8位才是有效值
            Reg::Cast<fp8_e6m2_t, bfloat16_t, castTraitE6M2>((Reg::RegTensor<fp8_e6m2_t>&)vreg1E6m2, vreg1Max64,
                                                             maskAll); // 只有前8位才是有效值
            Reg::DataCopy<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(e8Stream0, (Reg::RegTensor<uint16_t>&)vreg0E6m2,
                                                                        gmCopyInRegStep2_ * DIGIT_TWO, maskAll);
            Reg::DataCopy<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(e8Stream1, (Reg::RegTensor<uint16_t>&)vreg1E6m2,
                                                                        gmCopyInRegStep2_ * DIGIT_TWO, maskAll);
        }
    }
    return;
}

template <typename ST, typename TSlot, uint32_t LayoutV>
__aicore__ inline void KvCompressEpilogHif4Kernel<ST, TSlot, LayoutV>::ComputeTmpScale(
    uint16_t regLoop, __ubuf__ uint16_t* maxPer4BufRead2Addr, __ubuf__ uint16_t* maxPer8BufReadAddr,
    __ubuf__ uint16_t* e8BufRead1Addr, __ubuf__ uint32_t* e1p8BufAddr, __ubuf__ uint8_t* e1p16BufAddr,
    __ubuf__ uint16_t* tmpScaleAddr)
{
    __VEC_SCOPE__
    {
        Reg::RegTensor<bfloat16_t> vreg0Maxper4, vreg0Maxper8, vreg0Maxper64, vb16_EaRecBf16, vregTmpScale;
        Reg::RegTensor<bfloat16_t> vregNum1, vregNumhalf;
        Reg::MaskReg vb1E8Comp, vb1E16Comp, maskAll = Reg::CreateMask<uint8_t>();
        Reg::UnalignReg ureg1;

        Reg::Duplicate(vregNum1, 1.0F);
        Reg::Duplicate(vregNumhalf, static_cast<bfloat16_t>(0.5F));
        // Ea 的 fp8 码字经 E2B_B16 从 e8 缓冲读回(每 8 group 广播)，内存往返物化量化后再取倒数
        for (uint16_t loopIdx = 0; loopIdx < regLoop; loopIdx++) {
            Reg::DataCopy<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_E2B_B16>(
                (Reg::RegTensor<uint16_t>&)vreg0Maxper64, e8BufRead1Addr, 8);
            Reg::DataCopy<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_US_B16>(
                (Reg::RegTensor<uint16_t>&)vreg0Maxper8, maxPer8BufReadAddr, 64);
            Reg::DataCopy<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_NORM>(
                (Reg::RegTensor<uint16_t>&)vreg0Maxper4, maxPer4BufRead2Addr, 128);

            Reg::ReciprocalCast<bfloat16_t, fp8_e6m2_t, castTraitReciprocalCast>(
                (Reg::RegTensor<bfloat16_t>&)vb16_EaRecBf16, (Reg::RegTensor<fp8_e6m2_t>&)vreg0Maxper64, maskAll);
            Reg::Mul(vreg0Maxper8, vreg0Maxper8, vb16_EaRecBf16, maskAll);
            Reg::CompareScalar<bfloat16_t, CMPMODE::GE>(vb1E8Comp, vreg0Maxper8, e8Thresh_, maskAll);
            Reg::Select(vreg0Maxper8, vregNumhalf, vregNum1, vb1E8Comp);
            Reg::Mul(vreg0Maxper4, vreg0Maxper4, vb16_EaRecBf16, maskAll);
            Reg::Mul(vreg0Maxper4, vreg0Maxper4, vreg0Maxper8, maskAll);
            Reg::CompareScalar<bfloat16_t, CMPMODE::GE>(vb1E16Comp, vreg0Maxper4, e16Thresh_, maskAll);
            Reg::Select(vreg0Maxper4, vregNumhalf, vregNum1, vb1E16Comp);
            Reg::Mul(vreg0Maxper4, vreg0Maxper4, vreg0Maxper8, maskAll);
            Reg::Mul(vregTmpScale, vreg0Maxper4, vb16_EaRecBf16, maskAll);

            Reg::DataCopy<uint16_t, Reg::StoreDist::DIST_INTLV_B16>(tmpScaleAddr + loopIdx * gmCopyTmpBufOtherStep_,
                                                                    (Reg::RegTensor<uint16_t>&)vregTmpScale,
                                                                    (Reg::RegTensor<uint16_t>&)vregTmpScale, maskAll);

            Reg::DataCopyUnAlign<uint32_t>(e1p8BufAddr, vb1E8Comp, ureg1);

            Reg::DataCopy<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::MaskDist::DIST_PACK>(e1p16BufAddr,
                                                                                                 vb1E16Comp, 16);
        }
        Reg::DataCopyUnAlignPost<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE>(e1p8BufAddr, ureg1, 0);
    }
    return;
}

template <typename ST, typename TSlot, uint32_t LayoutV>
__aicore__ inline void KvCompressEpilogHif4Kernel<ST, TSlot, LayoutV>::ComputeScale(uint16_t scaleRegLoop,
                                                                                    __ubuf__ uint8_t* e8BufRead2Addr,
                                                                                    __ubuf__ uint8_t* e1p8BufReadAddr,
                                                                                    __ubuf__ uint8_t* e1p16BufReadAddr,
                                                                                    __ubuf__ uint16_t* scaleAddr)
{
    __VEC_SCOPE__
    {
        Reg::RegTensor<uint8_t> vreg0E8, vreg1E8, vreg1E16First, vreg1E16Second;
        Reg::MaskReg maskAll = Reg::CreateMask<uint8_t>();
        // e1p16 的 2 条载入各走独立指针（相差 1 块，步长 2 块）
        __ubuf__ uint8_t* e16Stream0 = e1p16BufReadAddr;
        __ubuf__ uint8_t* e16Stream1 = e1p16BufReadAddr + gmCopyTmpBufOtherStep_;
        for (uint16_t loopIdx = 0; loopIdx < scaleRegLoop; loopIdx++) {
            Reg::DataCopy<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DS_B8>(
                vreg0E8, e8BufRead2Addr, gmCopyTmpBufE8Step_);
            Reg::DataCopy<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_NORM>(
                vreg1E8, e1p8BufReadAddr, gmCopyTmpBufOtherStep_);
            Reg::DataCopy<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_NORM>(
                vreg1E16First, e16Stream0, gmCopyTmpBufOtherStep_ * DIGIT_TWO);
            Reg::DataCopy<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_NORM>(
                vreg1E16Second, e16Stream1, gmCopyTmpBufOtherStep_ * DIGIT_TWO);

            Reg::Interleave<uint8_t>(vreg0E8, vreg1E8, vreg0E8, vreg1E8);
            Reg::DataCopy<uint16_t, Reg::StoreDist::DIST_INTLV_B16>(scaleAddr + loopIdx * gmCopyTmpBufE8Step_,
                                                                    (Reg::RegTensor<uint16_t>&)vreg0E8,
                                                                    (Reg::RegTensor<uint16_t>&)vreg1E16First, maskAll);
            Reg::DataCopy<uint16_t, Reg::StoreDist::DIST_INTLV_B16>(
                scaleAddr + loopIdx * gmCopyTmpBufE8Step_ + gmCopyTmpBufOtherStep_, (Reg::RegTensor<uint16_t>&)vreg1E8,
                (Reg::RegTensor<uint16_t>&)vreg1E16Second, maskAll);
        }
    }
    return;
}

template <typename ST, typename TSlot, uint32_t LayoutV>
__aicore__ inline void KvCompressEpilogHif4Kernel<ST, TSlot, LayoutV>::ComputeOut(uint16_t outRegLoop,
                                                                                  __ubuf__ ST* xAddr2,
                                                                                  __ubuf__ uint16_t* tmpScaleReadAddr,
                                                                                  __ubuf__ int32_t* yAddr)
{
    __VEC_SCOPE__
    {
        Reg::RegTensor<ST> vregOut0, vregOut1;
        Reg::RegTensor<bfloat16_t> vregOutbf16_0, vregOutbf16_1;
        Reg::RegTensor<fp4x2_e1m2_t> vbOut0, vbOut1;
        Reg::RegTensor<uint16_t> vregScaleTmp0, vregScaleTmp1;
        Reg::MaskReg maskAll = Reg::CreateMask<uint8_t>();
        static constexpr Reg::CastTrait castTraitHalf2Bf16 = {Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN,
                                                              Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        // 每迭代 2 条独立 load->mul->cast->store 链，循环次数减半；奇数收尾复用 stream0
        __ubuf__ ST* xStream0 = xAddr2;
        __ubuf__ ST* xStream1 = xAddr2 + gmCopyInRegStep2_;
        __ubuf__ uint16_t* tsStream0 = tmpScaleReadAddr;
        __ubuf__ uint16_t* tsStream1 = tmpScaleReadAddr + gmCopyOutScaleRegStep_;
        __ubuf__ int32_t* yStream0 = yAddr;
        __ubuf__ int32_t* yStream1 = yAddr + gmCopyOutRegStep_;
        for (uint16_t loopIdx = 0; loopIdx < outRegLoop / DIGIT_TWO; loopIdx++) {
            // 先批量发 4 条载入，再各自计算/存储
            if constexpr (IsSameType<ST, half>::value) {
                Reg::DataCopy<ST, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_NORM>(
                    vregOut0, xStream0, gmCopyInRegStep2_ * DIGIT_TWO);
                Reg::DataCopy<ST, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_NORM>(
                    vregOut1, xStream1, gmCopyInRegStep2_ * DIGIT_TWO);
                Reg::Cast<bfloat16_t, ST, castTraitHalf2Bf16>((Reg::RegTensor<bfloat16_t>&)vregOutbf16_0, vregOut0,
                                                              maskAll);
                Reg::Cast<bfloat16_t, ST, castTraitHalf2Bf16>((Reg::RegTensor<bfloat16_t>&)vregOutbf16_1, vregOut1,
                                                              maskAll);
            } else {
                Reg::DataCopy<ST, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_NORM>(
                    vregOutbf16_0, xStream0, gmCopyInRegStep2_ * DIGIT_TWO);
                Reg::DataCopy<ST, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_NORM>(
                    vregOutbf16_1, xStream1, gmCopyInRegStep2_ * DIGIT_TWO);
            }
            Reg::DataCopy<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_US_B16>(
                vregScaleTmp0, tsStream0, gmCopyOutScaleRegStep_ * DIGIT_TWO);
            Reg::DataCopy<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_US_B16>(
                vregScaleTmp1, tsStream1, gmCopyOutScaleRegStep_ * DIGIT_TWO);
            Reg::Mul((Reg::RegTensor<bfloat16_t>&)vregOutbf16_0, (Reg::RegTensor<bfloat16_t>&)vregOutbf16_0,
                     (Reg::RegTensor<bfloat16_t>&)vregScaleTmp0, maskAll);
            Reg::Mul((Reg::RegTensor<bfloat16_t>&)vregOutbf16_1, (Reg::RegTensor<bfloat16_t>&)vregOutbf16_1,
                     (Reg::RegTensor<bfloat16_t>&)vregScaleTmp1, maskAll);
            Reg::Cast<fp4x2_e1m2_t, bfloat16_t, castTrait_>(vbOut0, (Reg::RegTensor<bfloat16_t>&)vregOutbf16_0,
                                                            maskAll);
            Reg::Cast<fp4x2_e1m2_t, bfloat16_t, castTrait_>(vbOut1, (Reg::RegTensor<bfloat16_t>&)vregOutbf16_1,
                                                            maskAll);
            Reg::DataCopy<int32_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::StoreDist::DIST_PACK4_B32>(
                yStream0, (Reg::RegTensor<int32_t>&)vbOut0, gmCopyOutRegStep_ * DIGIT_TWO, maskAll);
            Reg::DataCopy<int32_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::StoreDist::DIST_PACK4_B32>(
                yStream1, (Reg::RegTensor<int32_t>&)vbOut1, gmCopyOutRegStep_ * DIGIT_TWO, maskAll);
        }
        // 奇数收尾：复用 stream0
        if (outRegLoop % DIGIT_TWO == 1) {
            if constexpr (IsSameType<ST, half>::value) {
                Reg::DataCopy<ST, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_NORM>(
                    vregOut0, xStream0, gmCopyInRegStep2_ * DIGIT_TWO);
                Reg::Cast<bfloat16_t, ST, castTraitHalf2Bf16>((Reg::RegTensor<bfloat16_t>&)vregOutbf16_0, vregOut0,
                                                              maskAll);
            } else {
                Reg::DataCopy<ST, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_NORM>(
                    vregOutbf16_0, xStream0, gmCopyInRegStep2_ * DIGIT_TWO);
            }
            Reg::DataCopy<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_US_B16>(
                vregScaleTmp0, tsStream0, gmCopyOutScaleRegStep_ * DIGIT_TWO);
            Reg::Mul((Reg::RegTensor<bfloat16_t>&)vregOutbf16_0, (Reg::RegTensor<bfloat16_t>&)vregOutbf16_0,
                     (Reg::RegTensor<bfloat16_t>&)vregScaleTmp0, maskAll);
            Reg::Cast<fp4x2_e1m2_t, bfloat16_t, castTrait_>(vbOut0, (Reg::RegTensor<bfloat16_t>&)vregOutbf16_0,
                                                            maskAll);
            Reg::DataCopy<int32_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::StoreDist::DIST_PACK4_B32>(
                yStream0, (Reg::RegTensor<int32_t>&)vbOut0, gmCopyOutRegStep_ * DIGIT_TWO, maskAll);
        }
    }
    return;
}

template <typename ST, typename TSlot, uint32_t LayoutV>
__aicore__ inline void KvCompressEpilogHif4Kernel<ST, TSlot, LayoutV>::Process()
{
    if (blockIdx_ >= tilingData_->usedCoreNum) {
        return;
    }

    const int64_t loops = LoopCount();
    if (loops <= 0) {
        return;
    }

    for (int64_t loop = 0; loop < loops; ++loop) {
        const int64_t curRows = RowsInLoop(loop, loops);
        const int64_t validRows = CopyInRows(loop, curRows);
        if (validRows <= 0) {
            // 本批全部无效：释放已搬入的空批，直接跳过计算与散写
            LocalTensor<ST> x = inQueueX_.template DeQue<ST>();
            inQueueX_.template FreeTensor(x);
            continue;
        }
        // 计算循环数按本批有效行覆盖的 group 数派生；ceil 后的上界不超过
        // host 侧 256 对齐的 alignGroupNum（缓冲按 alignGroupNum 申请）
        const int64_t validGroups = validRows * groupsPerRow_;
        const int64_t regLoop =
            (validGroups + HIFP4_OUTPUT_REG_ONELOOP_GROUP_NUM - 1) / HIFP4_OUTPUT_REG_ONELOOP_GROUP_NUM;
        const int64_t maxPer8RegLoop =
            (validGroups + HIFP4_MAXPER8_REG_ONELOOP_GROUP_NUM - 1) / HIFP4_MAXPER8_REG_ONELOOP_GROUP_NUM;
        // ComputeEa 与 ComputeScale 同为 256 group/迭代
        const int64_t scaleRegLoop =
            (validGroups + HIFP4_OUTPUT_SCALE_REG_ONELOOP_GROUP_NUM - 1) / HIFP4_OUTPUT_SCALE_REG_ONELOOP_GROUP_NUM;
        const int64_t outRegLoop =
            (validGroups + HIFP4_OUT_REG_ONELOOP_GROUP_NUM - 1) / HIFP4_OUT_REG_ONELOOP_GROUP_NUM;

        LocalTensor<uint8_t> scalePad = scalePadQueue_.template AllocTensor<uint8_t>();
        ComputeAll(validRows, regLoop, maxPer8RegLoop, scaleRegLoop, scaleRegLoop, outRegLoop,
                   (__ubuf__ uint16_t*)scalePad.GetPhyAddr());
        scalePadQueue_.template EnQue(scalePad);
        Scatter(validRows);
    }
}

} // namespace KvCompressEpilogHif4Ops
#endif
