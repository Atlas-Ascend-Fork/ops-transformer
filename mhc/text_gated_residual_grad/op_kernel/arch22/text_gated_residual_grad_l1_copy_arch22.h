/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef TEXT_GATED_RESIDUAL_GRAD_L1_COPY_ARCH22_H
#define TEXT_GATED_RESIDUAL_GRAD_L1_COPY_ARCH22_H

#include "catlass/gemm/tile/tile_copy.hpp"

namespace TextGatedResidualGrad {

// CATLASS zN advances across fractal columns, and nZ across fractal rows.
constexpr uint32_t L1_ZN_COLUMN_PANEL_STRIDE_INDEX = 3U;
constexpr uint32_t L1_NZ_ROW_PANEL_STRIDE_INDEX = 1U;

// ND-to-NZ copies fill the inner C0 lanes. LoadData also reads all 16 rows
// of the last fractal, including rows beyond the source matrix.
template <class T>
CATLASS_DEVICE void ClearL1FractalTail(const AscendC::LocalTensor<T>& dst, uint32_t rows, uint32_t cols,
                                       uint32_t panelStrideElements)
{
    constexpr uint32_t elementsPerC0 = Catlass::BYTE_PER_C0 / sizeof(T);
    const uint32_t tail = rows % Catlass::C0_NUM_PER_FRACTAL;
    if (tail != 0U) {
        const uint16_t panels = (cols + elementsPerC0 - 1U) / elementsPerC0;
        const uint16_t padding = Catlass::C0_NUM_PER_FRACTAL - tail;
        const uint16_t panelStride = panelStrideElements / elementsPerC0;
        AscendC::InitConstValueParams<uint16_t> fill(panels, padding, panelStride - padding, 0U);
        AscendC::InitConstValue(dst[rows * elementsPerC0].template ReinterpretCast<uint16_t>(), fill);
    }
}

template <class GmType>
struct HcGradCopyToL1 : Catlass::Gemm::Tile::CopyGmToL1<Catlass::Arch::AtlasA2, GmType> {
    using Base = Catlass::Gemm::Tile::CopyGmToL1<Catlass::Arch::AtlasA2, GmType>;
    using Element = typename GmType::Element;
    using Layout = typename GmType::Layout;

    CATLASS_DEVICE void operator()(const AscendC::LocalTensor<Element>& dst, const AscendC::GlobalTensor<Element>& src,
                                   const typename Base::LayoutDst& l1Layout, const Layout& gmLayout)
    {
        Base::operator()(dst, src, l1Layout, gmLayout);
        constexpr bool rowMajor = std::is_same_v<Layout, Catlass::layout::RowMajor>;
        if constexpr (rowMajor || std::is_same_v<Layout, Catlass::layout::ColumnMajor>) {
            const uint32_t rows = gmLayout.shape(rowMajor ? 0 : 1);
            const uint32_t cols = gmLayout.shape(rowMajor ? 1 : 0);
            constexpr uint32_t panelStrideIndex =
                rowMajor ? L1_ZN_COLUMN_PANEL_STRIDE_INDEX : L1_NZ_ROW_PANEL_STRIDE_INDEX;
            ClearL1FractalTail(dst, rows, cols, l1Layout.stride(panelStrideIndex));
        }
    }
};

template <class A, class B, class C>
struct HcGradA2TileCopy : Catlass::Gemm::Tile::TileCopy<Catlass::Arch::AtlasA2, A, B, C> {
    using CopyGmToL1A = HcGradCopyToL1<A>;
    using CopyGmToL1B = HcGradCopyToL1<B>;
};

} // namespace TextGatedResidualGrad
#endif
