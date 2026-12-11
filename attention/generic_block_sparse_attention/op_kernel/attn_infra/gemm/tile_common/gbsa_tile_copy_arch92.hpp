/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSA_TILE_COPY_ARCH92_HPP
#define GBSA_TILE_COPY_ARCH92_HPP

#include "gbsa_gemm_tile_copy.hpp"
#include "gbsa_copy_gm_to_l1_a5.hpp"
#include "gbsa_copy_l1_to_l0a_a5.hpp"
#include "gbsa_copy_l1_to_l0b_a5.hpp"
#include "../../epilogue/tile_common/gbsa_epilogue_tile_copy.hpp"

namespace NpuArch::Gemm::helper {

// The A5 selector covers this alias when building with the C310 compatibility macros.
#if (__CCE_AICORE__ != 310)
template <>
struct ElementAccumulatorSelector<fp8_e4m3fn_t, fp8_e4m3fn_t> {
    using ElementAccumulator = float;
};
#endif

template <>
struct L0ALayoutSelector<Arch::Ascend960DT> {
    using Layout = layout::zN;
};

} // namespace NpuArch::Gemm::helper

namespace NpuArch::Gemm::Tile {

constexpr AscendC::FixpipeConfig GBSA_ARCH92_FIXPIPE_UB = {AscendC::CO2Layout::ROW_MAJOR, true};

// The operand transfers use the same instruction parameters and layouts on both architectures.
template <class TensorSrc, class TensorDst>
struct TileCopyTla<
    Arch::Ascend960DT, TensorSrc, TensorDst,
    std::enable_if_t<(TensorSrc::position == AscendC::TPosition::GM && TensorDst::position == AscendC::TPosition::A1) ||
                     (TensorSrc::position == AscendC::TPosition::A1 &&
                      (TensorDst::position == AscendC::TPosition::A2 ||
                       TensorDst::position == AscendC::TPosition::B2))>>
    : TileCopyTla<Arch::AtlasA5, TensorSrc, TensorDst> {};

struct CopyL0CToUbArch92 {
    template <class TensorDst, class TensorSrc>
    __aicore__ inline void operator()(const TensorDst& dst, const TensorSrc& src)
    {
        static_assert(TensorSrc::position == AscendC::TPosition::CO1 &&
                      TensorDst::position == AscendC::TPosition::VECCALC &&
                      tla::detail::isRowMajor<typename TensorDst::Layout>::value);
        AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> params;
        params.nSize = tla::get<1>(dst.shape());
        params.mSize = tla::get<0>(dst.shape());
        params.srcStride = tla::get<1, 1>(src.stride()) / tla::get<0, 0>(src.stride());
        params.dstStride = tla::get<0>(dst.stride());
        params.quantPre = CopyL0CToDstQuantMode<Arch::Ascend960DT, typename TensorSrc::Element,
                                                typename TensorDst::Element, ScaleGranularity::NO_QUANT>::VALUE;
        params.reluEn = false;
        params.unitFlag = 0;
        params.dualDstCtl = 0;
        params.subBlockId = 0;
        AscendC::Fixpipe<typename TensorDst::Element, typename TensorSrc::Element, GBSA_ARCH92_FIXPIPE_UB>(
            dst.data()[dst.layout()(dst.coord())], src.data()[src.layout()(src.coord())], params);
    }
};

template <class ElementA, class LayoutA, class ElementB, class LayoutB, class ElementC>
struct PackedTileCopyArch92
    : PackedTileCopyTla<Arch::Ascend960DT, ElementA, LayoutA, ElementB, LayoutB, ElementC, layout::RowMajor> {
    template <class TensorC>
    using CopyL0CToDst = CopyL0CToUbArch92;
};

} // namespace NpuArch::Gemm::Tile

namespace NpuArch::Epilogue::Tile {

template <class TensorSrc, class TensorDst>
struct CopyUb2GmTla<Arch::Ascend960DT, TensorSrc, TensorDst> : CopyUb2GmTla<Arch::AtlasA5, TensorSrc, TensorDst> {};

} // namespace NpuArch::Epilogue::Tile

#endif // GBSA_TILE_COPY_ARCH92_HPP
