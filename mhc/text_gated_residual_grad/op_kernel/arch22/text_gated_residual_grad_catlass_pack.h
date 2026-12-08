/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef TEXT_GATED_RESIDUAL_GRAD_CATLASS_PACK_H
#define TEXT_GATED_RESIDUAL_GRAD_CATLASS_PACK_H

#include "catlass/epilogue/tile/copy_gm_to_ub.hpp"
#include "catlass/epilogue/tile/copy_ub_to_gm.hpp"

namespace TextGatedResidualGrad {
// [rows, columns] -> [ceil(columns / 16), rows, 16]. A single packed
// activation is the nZ left operand of dW and the zN left operand of dX.
template <class Element>
CATLASS_DEVICE void PackProjectionRows(GM_ADDR dst, GM_ADDR src, uint32_t rows, uint32_t cols, uint32_t stride,
                                       const AscendC::LocalTensor<Element>& scratch, uint32_t lane, uint32_t lanes)
{
    using namespace Catlass;
    using Row = layout::RowMajor;
    using Tensor = Gemm::GemmType<Element, Row>;
    constexpr uint32_t stripRows = 32U;
    constexpr uint32_t block = 16U;
    const uint32_t pitch = (cols + block - 1U) / block * block;
    AscendC::GlobalTensor<Element> input, packed;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(src));
    packed.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(dst));
    Epilogue::Tile::CopyGm2Ub<Arch::AtlasA2, Tensor> load;
    Epilogue::Tile::CopyUb2Gm<Arch::AtlasA2, Tensor> store;
    for (uint32_t start = lane * stripRows; start < rows; start += lanes * stripRows) {
        const uint32_t n = AscendC::Std::min(stripRows, rows - start);
        // Both hot inputs have a padded physical row in GM, including the unused gate columns.
        load(scratch, input[static_cast<uint64_t>(start) * stride], Row(n, pitch, pitch), Row(n, pitch, stride));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
        for (uint32_t col = 0; col < pitch; col += block) {
            const uint64_t offset = static_cast<uint64_t>(col) * rows + start * block;
            store(packed[offset], scratch[col], Row(n, block, block), Row(n, block, pitch));
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
    }
}
} // namespace TextGatedResidualGrad
#endif
