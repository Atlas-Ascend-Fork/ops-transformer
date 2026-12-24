/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef TEXT_GATED_RESIDUAL_GRAD_EPILOGUE_TILE_H
#define TEXT_GATED_RESIDUAL_GRAD_EPILOGUE_TILE_H

#include "text_gated_residual_grad_constants.h"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/local_tensor_buffer.hpp"
#include "catlass/detail/alignment.hpp"
#include "catlass/epilogue/tile/tile_cast.hpp"
#include "catlass/epilogue/tile/tile_elemwise_muls.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemv/tile/tile_vmuls.hpp"
#include "catlass/epilogue/tile/copy_gm_to_ub_tla.hpp"
#include "catlass/epilogue/tile/copy_ub_to_gm_tla.hpp"
#include "tla/tensor.hpp"

namespace TextGatedResidualGrad {

// Tiling assigns disjoint byte ranges within the CATLASS resource. Keep the
// element extent on each view, including any padding required by DMA.
struct GradientVectorScratch {
    const Catlass::Arch::LocalTensorBufferBase* buffer{nullptr};

    template <class Element>
    CATLASS_DEVICE auto GetWithOffset(uint32_t count, uint32_t byteOffset) const
    {
        auto view = buffer->GetBufferByByte<Element>(byteOffset);
        view.SetSize(count);
        return view;
    }
};

// The block epilogue owns events and double buffering. Tiles describe only the
// valid region and its GM stride, including non-aligned gate and projection tails.
template <class Element, bool Stream = false>
struct GradientTileCopy {
#if CATLASS_ARCH == HC_GRAD_ARCH_A5
    using Arch = Catlass::Arch::Ascend950;
#else
    using Arch = Catlass::Arch::AtlasA2;
#endif
    using Row = Catlass::layout::RowMajor;

    CATLASS_DEVICE static auto Global(GM_ADDR address, uint64_t offset, uint32_t rows, uint32_t cols, uint32_t stride)
    {
        AscendC::GlobalTensor<Element> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(address) + offset);
        if constexpr (Stream) {
            gm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        return tla::MakeTensor(gm, tla::MakeLayoutFromTag(Row(rows, cols, stride)), Catlass::Arch::PositionGM{});
    }

    CATLASS_DEVICE static void Load(const AscendC::LocalTensor<Element>& dst, GM_ADDR address, uint64_t offset,
                                    uint32_t rows, uint32_t cols, uint32_t stride)
    {
        auto gm = Global(address, offset, rows, cols, stride);
        auto ub = tla::MakeTensor(dst, tla::MakeLayoutFromTag(Row(rows, cols, cols)), Catlass::Arch::PositionUB{});
        Catlass::Epilogue::Tile::CopyGm2UbTla<Arch, decltype(gm), decltype(ub)>{}(ub, gm);
    }

    CATLASS_DEVICE static void Store(GM_ADDR address, uint64_t offset, const AscendC::LocalTensor<Element>& src,
                                     uint32_t rows, uint32_t cols, uint32_t stride)
    {
        auto gm = Global(address, offset, rows, cols, stride);
        auto ub = tla::MakeTensor(src, tla::MakeLayoutFromTag(Row(rows, cols, cols)), Catlass::Arch::PositionUB{});
        Catlass::Epilogue::Tile::CopyUb2GmTla<Arch, decltype(ub), decltype(gm)>{}(gm, ub);
    }
};

// The final epilogue has exclusive use of Vector UB after dgamma reduction.
// One input can arrive while Vector casts the preceding tile and MTE3 drains its predecessor.
template <class Element>
struct GradientStoreWeights {
    static constexpr uint32_t tile = 8192U;
    struct Shape {
        static constexpr uint32_t COUNT = tile;
    };
    using Row = Catlass::layout::RowMajor;
    using CastTile = Catlass::Epilogue::Tile::TileCast<typename GradientTileCopy<Element>::Arch,
                                                       Catlass::Gemm::GemmType<Element, Row>,
                                                       Catlass::Gemm::GemmType<float, Row>, Shape>;

    CATLASS_DEVICE void operator()(GM_ADDR src, GM_ADDR dst, uint64_t elements, const GradientVectorScratch& ub,
                                   uint32_t ubBytes, uint32_t lane, uint32_t lanes) const
    {
        using namespace AscendC;
        constexpr uint32_t bytesPerElement = 2U * (sizeof(float) + sizeof(Element));
        const uint32_t capacity = ::Min(tile, (ubBytes / bytesPerElement) & ~HC_GRAD_VECTOR_ALIGN_MASK);
        const uint64_t stride = static_cast<uint64_t>(lanes) * capacity;
        uint64_t offset = static_cast<uint64_t>(lane) * capacity;
        if (offset >= elements || capacity == 0U) {
            return;
        }
        LocalTensor<float> input[2] = {ub.GetWithOffset<float>(capacity, 0U),
                                       ub.GetWithOffset<float>(capacity, capacity * sizeof(float))};
        const uint32_t outputBase = 2U * capacity * sizeof(float);
        LocalTensor<Element> output[2] = {ub.GetWithOffset<Element>(capacity, outputBase),
                                          ub.GetWithOffset<Element>(capacity, outputBase + capacity * sizeof(Element))};
        for (uint32_t stage = 0U; stage < 2U; ++stage) {
            SetFlag<HardEvent::V_MTE2>(stage);
            SetFlag<HardEvent::MTE3_V>(stage);
        }
        uint32_t stage = 0U;
        uint32_t count = static_cast<uint32_t>(::Min<uint64_t>(capacity, elements - offset));
        LoadStage(input[stage], src, offset, count, stage);
        for (; offset < elements; offset += stride) {
            const uint64_t next = offset + stride;
            const uint32_t other = stage ^ 1U;
            const uint32_t nextCount =
                next < elements ? static_cast<uint32_t>(::Min<uint64_t>(capacity, elements - next)) : 0U;
            if (nextCount != 0U) {
                LoadStage(input[other], src, next, nextCount, other);
            }
            CastAndStoreStage(input[stage], output[stage], dst, offset, count, stage);
            stage = other;
            count = nextCount;
        }
        for (uint32_t buffer = 0U; buffer < 2U; ++buffer) {
            WaitFlag<HardEvent::V_MTE2>(buffer);
            WaitFlag<HardEvent::MTE3_V>(buffer);
        }
    }

private:
    CATLASS_DEVICE static void LoadStage(const AscendC::LocalTensor<float>& input, GM_ADDR src, uint64_t offset,
                                         uint32_t count, uint32_t stage)
    {
        using namespace AscendC;
        WaitFlag<HardEvent::V_MTE2>(stage);
        GradientTileCopy<float>::Load(input, src, offset, 1U, count, count);
        SetFlag<HardEvent::MTE2_V>(stage);
    }

    CATLASS_DEVICE static void CastAndStoreStage(const AscendC::LocalTensor<float>& input,
                                                 const AscendC::LocalTensor<Element>& output, GM_ADDR dst,
                                                 uint64_t offset, uint32_t count, uint32_t stage)
    {
        using namespace AscendC;
        WaitFlag<HardEvent::MTE2_V>(stage);
        WaitFlag<HardEvent::MTE3_V>(stage);
        if (count == tile) {
            CastTile{}(output, input);
        } else {
            Cast(output, input, RoundMode::CAST_RINT, count);
        }
        SetFlag<HardEvent::V_MTE2>(stage);
        SetFlag<HardEvent::V_MTE3>(stage);
        WaitFlag<HardEvent::V_MTE3>(stage);
        GradientTileCopy<Element>::Store(dst, offset, output, 1U, count, count);
        SetFlag<HardEvent::MTE3_V>(stage);
    }
};

using GradientFp32Row = Catlass::Gemm::GemmType<float, Catlass::layout::RowMajor>;
using GradientVmuls = Catlass::Gemv::Tile::TileVmuls<GradientTileCopy<float>::Arch, GradientFp32Row>;

#if CATLASS_ARCH == HC_GRAD_ARCH_A5
// A5 can issue a full repeat for TileVmuls's external mask. Give it only
// complete vectors and use length-based tiles for the remaining gate rows.
struct GradientScaleTile {
    CATLASS_DEVICE void operator()(const AscendC::LocalTensor<float>& dst, const AscendC::LocalTensor<float>& src,
                                   float scale, uint32_t count) const
    {
        constexpr uint32_t repeat = Catlass::BYTE_PER_VECTOR_FRACTAL / sizeof(float);
        using Tail = Catlass::Epilogue::Tile::TileElemWiseMuls<GradientTileCopy<float>::Arch, GradientFp32Row,
                                                               HC_GRAD_VECTOR_ALIGN>;
        uint32_t offset = count / repeat * repeat;
        if (offset != 0U) {
            GradientVmuls{}(dst, src, scale, offset);
        }
        for (; count - offset >= HC_GRAD_VECTOR_ALIGN; offset += HC_GRAD_VECTOR_ALIGN) {
            Tail{}(dst[offset], src[offset], scale);
        }
        if (offset < count) {
            // An unpadded channel fragment has no fixed length in CATLASS v1.5.0.
            AscendC::Muls(dst[offset], src[offset], scale, count - offset);
        }
    }
};
#else
using GradientScaleTile = GradientVmuls;
#endif

// Both supported devices use the same rounded FP32 exp/add/div sequence.
// The caller supplies disjoint scratch tiles so in-place sigmoid is supported.
struct GradientSigmoidTile {
    CATLASS_DEVICE void operator()(AscendC::LocalTensor<float> dst, AscendC::LocalTensor<float> src,
                                   AscendC::LocalTensor<float> ones, AscendC::LocalTensor<float> denom,
                                   uint32_t count) const
    {
        constexpr uint32_t capacity = HC_GRAD_SIGMOID_CHUNK;
        AscendC::Duplicate(ones, 1.0f, capacity);
        for (uint32_t offset = 0; offset < count; offset += capacity) {
            const uint32_t length = ::Min(count - offset, capacity);
            GradientScaleTile{}(denom, src[offset], -1.0f, length);
            AscendC::Exp(denom, denom, length);
            AscendC::Adds(denom, denom, 1.0f, length);
            AscendC::Div(dst[offset], ones, denom, static_cast<int32_t>(length));
        }
    }
};
} // namespace TextGatedResidualGrad
#endif
