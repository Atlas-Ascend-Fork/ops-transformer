/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KV_COMPRESS_EPILOG_QUANT_HIF8_H
#define KV_COMPRESS_EPILOG_QUANT_HIF8_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kv_compress_epilog_quant_hif_common.h"

#ifndef FLOAT_OVERFLOW_MODE_CTRL
#define FLOAT_OVERFLOW_MODE_CTRL 60
#endif

namespace KvCompressEpilogHif8Ops {
using namespace AscendC;
using KvCompressEpilogHifCommon::KCE_HIF_GROUP_ELE_NUM;
using KvCompressEpilogHifCommon::KCE_HIF_SCALE_ROW_ALIGN;
using KvCompressEpilogHifCommon::KCE_HIF_QUE_DEPTH;
using KvCompressEpilogHifCommon::KCE_HIF_VL_U32;

static constexpr uint16_t DIGIT_TWO = 2;

// LayoutV: 1 = layout1 平铺 2D（cache [N, rowStride]，slot 即行号，行落点 slot * rowStride）；
//         2 = layout2 分页 4D（token bundle 落点 block * blockStride + pos * bundleSize）。
template <typename ST, typename TSlot, uint32_t LayoutV>
class KvCompressEpilogHif8Kernel {
public:
    __aicore__ inline explicit KvCompressEpilogHif8Kernel(TPipe* pipe)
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

    __aicore__ inline int64_t CeilAlign(int64_t x, int64_t y) const
    {
        return (x + y - 1) / y * y;
    }

    __aicore__ inline int64_t CopyInRows(int64_t loop, int64_t rows);
    __aicore__ inline void Scatter(int64_t validRows);
    __aicore__ inline void ComputeHiF8VF(uint16_t rows, float xScale);

private:
    const KvCompressEpilogTilingData* __restrict tilingData_{nullptr};
    TPipe* pipe_{nullptr};
    int64_t blockIdx_{0};

    TQue<QuePosition::VECIN, KCE_HIF_QUE_DEPTH> inQueueX_;
    TQue<QuePosition::VECOUT, KCE_HIF_QUE_DEPTH> outQueue_;
    TBuf<TPosition::VECCALC> slotBuf_;

    GlobalTensor<ST> xGm_;
    GlobalTensor<TSlot> slotGm_;
    GlobalTensor<uint8_t> yGm_;

    DataCopyExtParams dataCopyInParams_;
    DataCopyExtParams dataCopyOutParams_;
    DataCopyPadExtParams<ST> padParams_;

    int64_t rowFactor_ = 0;
    int64_t xSingleRowByte = 0;
    int64_t outSingleRowByte = 0;
    float xScale_ = 1.0f;

    uint16_t loops = 0;
    uint32_t xRowStride = 0;
    uint32_t xTwoRowStride = 0;
    uint32_t yRowStride = 0;
    uint32_t yTwoRowStride = 0;

    static constexpr Reg::CastTrait castTraitF32toHif8 = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                                          Reg::MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};
    static constexpr Reg::CastTrait castTraitB162B32 = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                        Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
};

template <typename ST, typename TSlot, uint32_t LayoutV>
__aicore__ inline void KvCompressEpilogHif8Kernel<ST, TSlot, LayoutV>::Init(
    GM_ADDR cache, GM_ADDR x, GM_ADDR slotMapping, const KvCompressEpilogTilingData* __restrict tilingData)
{
    tilingData_ = tilingData;
    blockIdx_ = GetBlockIdx();
    rowFactor_ = tilingData_->rowFactor;
    xSingleRowByte = CeilAlign(tilingData_->d * sizeof(ST), KCE_HIF_SCALE_ROW_ALIGN);
    outSingleRowByte = CeilAlign(tilingData_->d, KCE_HIF_SCALE_ROW_ALIGN);
    // 静态量化：整行共用的量化系数由属性 x_scale 经 tiling 下发
    xScale_ = tilingData_->scalesAttr;

    xGm_.SetGlobalBuffer((__gm__ ST*)x);
    slotGm_.SetGlobalBuffer((__gm__ TSlot*)slotMapping);
    yGm_.SetGlobalBuffer((__gm__ uint8_t*)cache);

    pipe_->InitBuffer(inQueueX_, KCE_HIF_QUE_DEPTH, rowFactor_ * xSingleRowByte);
    pipe_->InitBuffer(outQueue_, KCE_HIF_QUE_DEPTH, rowFactor_ * outSingleRowByte);
    pipe_->InitBuffer(slotBuf_, CeilAlign(rowFactor_ * static_cast<int64_t>(sizeof(TSlot)), KCE_HIF_SCALE_ROW_ALIGN));

    dataCopyInParams_.blockCount = 1;
    dataCopyInParams_.blockLen = static_cast<uint32_t>(tilingData_->d * sizeof(ST));
    dataCopyInParams_.srcStride = 0;
    dataCopyInParams_.dstStride = 0;

    // cache 行仅 data 段 d 字节（hif8 一元素一字节），无 scale 段
    dataCopyOutParams_.blockCount = 1;
    dataCopyOutParams_.blockLen = static_cast<uint32_t>(tilingData_->d);
    dataCopyOutParams_.srcStride = 0;
    dataCopyOutParams_.dstStride = 0;

    padParams_.isPad = false;
    padParams_.leftPadding = 0;
    padParams_.rightPadding = 0;

    loops = static_cast<uint16_t>((tilingData_->d + KCE_HIF_VL_U32 - 1) / KCE_HIF_VL_U32);
    xRowStride = static_cast<uint32_t>(xSingleRowByte / sizeof(ST));
    xTwoRowStride = static_cast<uint32_t>(xRowStride * DIGIT_TWO);
    yRowStride = static_cast<uint32_t>(outSingleRowByte);
    yTwoRowStride = static_cast<uint32_t>(yRowStride * DIGIT_TWO);

    AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
}

template <typename ST, typename TSlot, uint32_t LayoutV>
__aicore__ inline int64_t KvCompressEpilogHif8Kernel<ST, TSlot, LayoutV>::CopyInRows(int64_t loop, int64_t rows)
{
    // 逐行读 slot，只把有效行紧排搬入 xLocal（第 valid 行落在 valid*xRowStride），
    // 同时把有效 slot 记入 UB slotBuf_，供 Scatter 直接使用，返回本批有效行数。
    LocalTensor<ST> xLocal = inQueueX_.template AllocTensor<ST>();
    LocalTensor<TSlot> slotLocal = slotBuf_.Get<TSlot>();
    const int64_t baseRow = blockIdx_ * tilingData_->rowOfFormerBlock + loop * rowFactor_;

    int64_t validRows = 0;
    for (int64_t r = 0; r < rows; r++) {
        const int64_t slot = static_cast<int64_t>(slotGm_.GetValue(baseRow + r));
        if (slot < 0 || slot >= tilingData_->cacheRows) {
            continue;
        }
        slotLocal.SetValue(validRows, static_cast<TSlot>(slot));
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202))
        DataCopyPad(xLocal[validRows * xRowStride], xGm_[(baseRow + r) * tilingData_->d], dataCopyInParams_, padParams_,
                    true);
#else
        DataCopyPad(xLocal[validRows * xRowStride], xGm_[(baseRow + r) * tilingData_->d], dataCopyInParams_,
                    padParams_);
#endif
        validRows++;
    }
    inQueueX_.template EnQue(xLocal);
    return validRows;
}

template <typename ST, typename TSlot, uint32_t LayoutV>
__aicore__ inline void KvCompressEpilogHif8Kernel<ST, TSlot, LayoutV>::Scatter(int64_t validRows)
{
    // 紧排后的前 validRows 行全部有效，直接按 slotBuf_ 里的落点搬出 cache 行 data 段（d 字节）
    LocalTensor<uint8_t> yLocal = outQueue_.template DeQue<uint8_t>();
    LocalTensor<TSlot> slotLocal = slotBuf_.Get<TSlot>();

    for (int64_t r = 0; r < validRows; r++) {
        const int64_t slot = static_cast<int64_t>(slotLocal.GetValue(r));
        DataCopyPad(yGm_[CacheDataOffset(slot)], yLocal[r * outSingleRowByte], dataCopyOutParams_);
    }
    outQueue_.template FreeTensor(yLocal);
}

template <typename ST, typename TSlot, uint32_t LayoutV>
__aicore__ inline void KvCompressEpilogHif8Kernel<ST, TSlot, LayoutV>::ComputeHiF8VF(uint16_t rows, float xScale)
{
    LocalTensor<ST> x = inQueueX_.template DeQue<ST>();
    LocalTensor<hifloat8_t> y = outQueue_.template AllocTensor<hifloat8_t>();

    auto xAddr = (__ubuf__ ST*)x.GetPhyAddr();
    auto yAddr = (__ubuf__ hifloat8_t*)y.GetPhyAddr();

    uint16_t halfRow = rows / DIGIT_TWO;
    uint16_t remainRow = halfRow * DIGIT_TWO;
    uint16_t tailRow = rows - remainRow;

    uint32_t curSize = tilingData_->d;

    auto xAddr1 = xAddr + xRowStride;
    auto xAddrRemain = xAddr + remainRow * xRowStride;
    auto yAddr1 = yAddr + yRowStride;
    auto yAddrRemain = yAddr + remainRow * yRowStride;

    __VEC_SCOPE__
    {
        Reg::RegTensor<ST> xB16Reg1;
        Reg::RegTensor<ST> xB16Reg2;
        Reg::RegTensor<float> xReg1;
        Reg::RegTensor<float> xReg2;
        Reg::RegTensor<float> yB32Reg1;
        Reg::RegTensor<float> yB32Reg2;
        Reg::RegTensor<hifloat8_t> yReg1;
        Reg::RegTensor<hifloat8_t> yReg2;
        Reg::MaskReg maskReg;

        // 整行共用 x_scale（属性语义与 mode2 rope 静态量化一致：先乘 x_scale 再取 HiF8）
        for (uint16_t r = 0; r < halfRow; ++r) {
            uint32_t sreg0 = curSize;
            for (uint16_t l = 0; l < loops; ++l) {
                maskReg = AscendC::Reg::UpdateMask<float>(sreg0);
                AscendC::Reg::AddrReg xRegAddr = AscendC::Reg::CreateAddrReg<ST>(r, xTwoRowStride, l, KCE_HIF_VL_U32);
                AscendC::Reg::AddrReg yRegAddr =
                    AscendC::Reg::CreateAddrReg<hifloat8_t>(r, yTwoRowStride, l, KCE_HIF_VL_U32);

                Reg::LoadAlign<ST, Reg::LoadDist::DIST_UNPACK_B16>(xB16Reg1, xAddr, xRegAddr);
                Reg::LoadAlign<ST, Reg::LoadDist::DIST_UNPACK_B16>(xB16Reg2, xAddr1, xRegAddr);
                Reg::Cast<float, ST, castTraitB162B32>(xReg1, xB16Reg1, maskReg);
                Reg::Cast<float, ST, castTraitB162B32>(xReg2, xB16Reg2, maskReg);
                Reg::Muls(yB32Reg1, xReg1, xScale, maskReg);
                Reg::Muls(yB32Reg2, xReg2, xScale, maskReg);
                Reg::Cast<hifloat8_t, float, castTraitF32toHif8>(yReg1, yB32Reg1, maskReg);
                Reg::Cast<hifloat8_t, float, castTraitF32toHif8>(yReg2, yB32Reg2, maskReg);
                Reg::StoreAlign<hifloat8_t, Reg::StoreDist::DIST_PACK4_B32>(yAddr, yReg1, yRegAddr, maskReg);
                Reg::StoreAlign<hifloat8_t, Reg::StoreDist::DIST_PACK4_B32>(yAddr1, yReg2, yRegAddr, maskReg);
            }
        }
        for (uint16_t r = 0; r < tailRow; ++r) {
            for (uint16_t l = 0; l < loops; ++l) {
                maskReg = AscendC::Reg::UpdateMask<float>(curSize);
                Reg::LoadAlign<ST, Reg::LoadDist::DIST_UNPACK_B16>(xB16Reg1, xAddrRemain + l * KCE_HIF_VL_U32);
                Reg::Cast<float, ST, castTraitB162B32>(xReg1, xB16Reg1, maskReg);
                Reg::Muls(yB32Reg1, xReg1, xScale, maskReg);
                Reg::Cast<hifloat8_t, float, castTraitF32toHif8>(yReg1, yB32Reg1, maskReg);
                Reg::StoreAlign<hifloat8_t, Reg::StoreDist::DIST_PACK4_B32>(yAddrRemain + l * KCE_HIF_VL_U32, yReg1,
                                                                            maskReg);
            }
        }
    }

    outQueue_.template EnQue(y);
    inQueueX_.template FreeTensor(x);
}

template <typename ST, typename TSlot, uint32_t LayoutV>
__aicore__ inline void KvCompressEpilogHif8Kernel<ST, TSlot, LayoutV>::Process()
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
            // 本批全部无效：仍需释放已搬入的空批，直接跳过计算与散写
            LocalTensor<ST> x = inQueueX_.template DeQue<ST>();
            inQueueX_.template FreeTensor(x);
            continue;
        }
        ComputeHiF8VF(static_cast<uint16_t>(validRows), xScale_);
        Scatter(validRows);
    }
}

} // namespace KvCompressEpilogHif8Ops
#endif
