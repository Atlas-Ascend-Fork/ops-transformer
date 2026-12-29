/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MEGA_MOE_HIF4_ACTIVATION_ARCH92_H
#define MEGA_MOE_HIF4_ACTIVATION_ARCH92_H

#include "../common/mega_moe_layout_arch92.h"
#include "../../arch35_92/blaze/epilogue/mega_moe_block_epilogue_activation_mx_quant.h"
#include "../../arch35_92/common/mega_moe_sync.h"
#include "../../../../common/moe/op_kernel/quantize_functions.h"

namespace MegaMoeImpl {

template <typename Hif4Element>
struct Arch92Hif4ActivationQuant {
    static constexpr TensorStorageSpec STORAGE{StorageFormat::HIF4};
    static constexpr uint32_t SCALE_BYTES_RATIO = TensorStorageSpec::HIF4_SCALE_BYTES / MXFP_MULTI_BASE_SIZE;

    static __aicore__ inline uint64_t MxScaleOffsetToHif4Bytes(uint64_t mxScaleOffset)
    {
        return mxScaleOffset * SCALE_BYTES_RATIO;
    }

    struct QuantTile {
        LocalTensor<uint8_t> data;
        LocalTensor<float> scale;
    };

    // 输入槽按 1024 个元素对齐，尾部原地补零；量化结果和三个临时区复用另一槽。
    static __aicore__ inline QuantTile Quantize(const LocalTensor<bfloat16_t>& activation,
                                                const LocalTensor<uint8_t>& scratch, uint32_t elements)
    {
        const auto layout = LayoutArch92::CalcHif4QuantUbLayout(elements);
        constexpr auto ubAlignment = MemoryLayoutDetail::ALIGN_32;
        const uint32_t scaleOffset =
            MemoryLayoutDetail::CeilAlign(CalcStorageDataBytes(elements, STORAGE), ubAlignment);
        const uint32_t e8Offset =
            scaleOffset + MemoryLayoutDetail::CeilAlign(STORAGE.ScaleRowBytes(elements), ubAlignment);
        const uint32_t e1p8Offset = e8Offset + layout.e8Bytes;
        const uint32_t e1p16Offset = e1p8Offset + layout.e1p8Bytes;
        const auto scale = scratch[scaleOffset].template ReinterpretCast<float>();
        const auto e8 = scratch[e8Offset].template ReinterpretCast<bfloat16_t>();
        const uint32_t sourceElements = layout.sourceBytes / sizeof(bfloat16_t);
        if (sourceElements > elements) {
            auto pad = activation[elements].template ReinterpretCast<int16_t>();
            Duplicate<int16_t>(pad, 0, sourceElements - elements);
        }
        PipeBarrier<PIPE_V>();
        Quant::Hif4Compute<bfloat16_t, Hif4Element>(
            reinterpret_cast<__ubuf__ bfloat16_t*>(activation.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint8_t*>(scratch.GetPhyAddr()),
            reinterpret_cast<__ubuf__ bfloat16_t*>(e8.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint8_t*>(scratch[e1p8Offset].GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint8_t*>(scratch[e1p16Offset].GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(scale.GetPhyAddr()), elements);
        return {scratch, scale};
    }
};

// 两种格式共用激活状态，HiF4 只替换量化和写回。
template <typename Hif4Element>
class Arch92Hif4InputEpilogue : public BlockEpilogueActivationMxQuant<fp8_e4m3fn_t, bfloat16_t, L1_TILE_N> {
    using Base = BlockEpilogueActivationMxQuant<fp8_e4m3fn_t, bfloat16_t, L1_TILE_N>;
    using HiF4Quant = Arch92Hif4ActivationQuant<Hif4Element>;

public:
    __aicore__ inline void Init(const Params& p, TensorStorageSpec storage)
    {
        if constexpr (g_coreType == AIV) {
            outputHif4_ = storage.format == StorageFormat::HIF4;
            Base::Init(p);
        }
    }

    __aicore__ inline void UpdateGlobalAddr(const BlockCoord& offset)
    {
        if (outputHif4_) {
            Base::UpdateGlobalAddr(HiF4ByteOffsets(offset));
        } else {
            Base::UpdateGlobalAddr(offset);
        }
    }

    __aicore__ inline void operator()(bool topkWeightsPrefetch, const BlockShape& shape, const BlockCoord& offset,
                                      uint16_t pingpongIdx)
    {
        if (!outputHif4_) {
            Base::operator()(topkWeightsPrefetch, shape, offset, pingpongIdx);
            return;
        }
        if (Get<M_VALUE>(shape) == 0) {
            return;
        }
        const auto tile = PrepareTileExecutionContext(shape, offset, pingpongIdx);
        SelectRuntimeBool(
            topkWeightsPrefetch, [&](auto prefetchTag) __attribute__((always_inline, cce_aicore)) {
                if (actMode_ == static_cast<uint8_t>(ActMode::GELU)) {
                    RunGeluActivationTile<decltype(prefetchTag)::value>(tile);
                } else {
                    RunGatedActivationTile<decltype(prefetchTag)::value>(tile);
                }
            });

        // A6 从 GM 搬入的激活始终位于第一槽，量化输出和临时区位于第二槽。
        const uint32_t tileCapacity = tileM_ * L1_TILE_N;
        const uint32_t slotBytes = tileCapacity * sizeof(bfloat16_t);
        LocalTensor<bfloat16_t> activation(TPosition::VECCALC, 0U, tileCapacity);
        LocalTensor<uint8_t> scratch(TPosition::VECCALC, slotBytes, slotBytes);
        const auto& geometry = tile.geometry;
        const auto out = HiF4Quant::Quantize(activation, scratch, geometry.rowCount * geometry.outputRowStrideElements);
        PipeFence<PIPE_V, PIPE_MTE3, SYNC_EVENT_ID0>();

        constexpr auto storage = HiF4Quant::STORAGE;
        const auto bytes =
            HiF4ByteOffsets({static_cast<int64_t>(tile.outputOffset), static_cast<int64_t>(tile.scaleOffset)});
        const auto rows = static_cast<uint16_t>(geometry.rowCount);
        const auto dataRowBytes = static_cast<uint32_t>(CalcStorageDataBytes(geometry.columnCount, storage));
        const auto dataPitch = static_cast<uint64_t>(CalcStorageDataBytes(intermediateHiddenSize_, storage));
        const auto dataUbPitch = static_cast<uint32_t>(CalcStorageDataBytes(geometry.outputRowStrideElements, storage));
        const auto scaleRowBytes = static_cast<uint32_t>(storage.ScaleRowBytes(geometry.columnCount));
        const auto scalePitch = static_cast<uint64_t>(storage.ScaleRowBytes(intermediateHiddenSize_));
        const auto scaleUbPitch = static_cast<uint32_t>(storage.ScaleRowBytes(geometry.outputRowStrideElements));
        CopyUbToGm(quantOutputGlobal_ + Get<Y_IDX>(bytes), reinterpret_cast<__ubuf__ uint8_t*>(out.data.GetPhyAddr()),
                   CopyRows{rows, dataRowBytes, dataPitch, dataUbPitch});
        CopyUbToGm(quantScaleGlobal_ + Get<Y_SCALE_IDX>(bytes),
                   reinterpret_cast<__ubuf__ uint8_t*>(out.scale.GetPhyAddr()),
                   CopyRows{rows, scaleRowBytes, scalePitch, scaleUbPitch});
        PipeFence<PIPE_MTE3, PIPE_V, SYNC_EVENT_ID0>();
        PipeFence<PIPE_MTE3, PIPE_S, SYNC_EVENT_ID0>();
    }

private:
    static __aicore__ inline BlockCoord HiF4ByteOffsets(const BlockCoord& logical)
    {
        // GMM1 的统一坐标仍按 FP8 数据、MX scale 给出，实际写回前统一转为 HiF4 字节偏移。
        return {CalcStorageDataBytes(Get<Y_IDX>(logical), HiF4Quant::STORAGE),
                static_cast<int64_t>(HiF4Quant::MxScaleOffsetToHif4Bytes(Get<Y_SCALE_IDX>(logical)))};
    }

    bool outputHif4_{false};
};

} // namespace MegaMoeImpl

#endif
