/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef EPILOGUE_TILE_COPY_HPP
#define EPILOGUE_TILE_COPY_HPP

#include "../../../attn_infra/gbsa_base_defs.hpp"
#include "../../../attn_infra/arch/gbsa_arch.hpp"
#include "../../../attn_infra/detail/gbsa_tag_to_layout.hpp"
#include "../../../attn_infra/epilogue/tile_common/gbsa_epilogue_copy_gm_to_ub.hpp"
#include "../../../attn_infra/epilogue/tile_common/gbsa_epilogue_copy_ub_to_gm.hpp"
#include "../../../attn_infra/epilogue/tile_common/gbsa_epilogue_copy_gm_to_ub_tla.hpp"
#include "../../../attn_infra/epilogue/tile_common/gbsa_epilogue_copy_ub_to_gm_tla.hpp"
#include "../../../tla/gbsa_tla_tensor.hpp"

namespace NpuArch::Epilogue::Tile {

template <
    /// Tag indicating architecture
    class ArchTag, class... Args>
struct TileCopy {
    static_assert(DEPENDENT_FALSE<ArchTag>, "Unsupported tile_common copy, can not find the specialization.");
};

template <class ArchTag,
          /// GemmType for C matrix operand
          class CType,
          /// GemmType for X matrix operand
          class XType,
          /// GemmType for D matrix operand
          class DType>
struct TileCopy<ArchTag, CType, XType, DType> {
    using ElementC = typename CType::Element;
    using ElementX = typename XType::Element;
    using ElementD = typename DType::Element;

    using CopyGmToUbC = CopyGm2Ub<ArchTag, CType>;
    using CopyGmToUbX = CopyGm2Ub<ArchTag, XType>;
    using CopyUbToGmD = CopyUb2Gm<ArchTag, DType>;
};

template <class ArchTag, class CType, class XType, class YType, class DType>
struct TileCopy<ArchTag, CType, XType, YType, DType> {
    using ElementC = typename CType::Element;
    using ElementX = typename XType::Element;
    using ElementY = typename YType::Element;
    using ElementD = typename DType::Element;

    using CopyGmToUbC = CopyGm2Ub<ArchTag, CType>;
    using CopyGmToUbX = CopyGm2Ub<ArchTag, XType>;
    using CopyGmToUbY = CopyGm2Ub<ArchTag, YType>;
    using CopyUbToGmD = CopyUb2Gm<ArchTag, DType>;
};

template <class ArchTag, class CType, class XType, class YType, class DType>
struct TileCopyBf16 {
    using ElementC = typename CType::Element;
    using ElementX = bfloat16_t;
    using ElementY = bfloat16_t;
    using ElementD = bfloat16_t;

    using CopyGmToUbC = CopyGm2Ub<ArchTag, CType>;
    using CopyGmToUbX = CopyGm2Ub<ArchTag, Gemm::GemmType<bfloat16_t, typename XType::Layout>>;
    using CopyGmToUbY = CopyGm2Ub<ArchTag, Gemm::GemmType<bfloat16_t, typename YType::Layout>>;
    using CopyUbToGmD = CopyUb2Gm<ArchTag, Gemm::GemmType<bfloat16_t, typename DType::Layout>>;
};

template <class ArchTag, class CType, class ScaleType, class PerTokenScaleType, class DType>
struct TileCopyPerTokenDequant {
    using ElementC = typename CType::Element;
    using ElementScale = typename ScaleType::Element;
    using ElementPerTokenScale = typename PerTokenScaleType::Element;
    using ElementD = typename DType::Element;

    using CopyGmToUbC = CopyGm2Ub<ArchTag, CType>;
    using CopyGmToUbScale = CopyGm2Ub<ArchTag, ScaleType>;
    using CopyGmToUbPerTokenScale = CopyPerTokenScale2Ub<ArchTag, PerTokenScaleType>;
    using CopyUbToGmD = CopyUb2Gm<ArchTag, DType>;
};

template <class ArchTag, class ElementO_, class LayoutTagO_, class LayoutTagOTmp_>
struct TileCopyRescaleO {
    using ElementO = ElementO_;
    using LayoutTagO = LayoutTagO_;
    using LayoutTagOTmp = LayoutTagOTmp_;
    using LayoutO = detail::TagToLayout_t<ElementO, LayoutTagO>;

    using TensorUbO =
        tla::Tensor<AscendC::LocalTensor<ElementO>, LayoutO, tla::Coord<tla::_0, tla::_0>, AscendC::TPosition::VECCALC>;
    using TensorGmO =
        tla::Tensor<AscendC::GlobalTensor<ElementO>, LayoutO, tla::Coord<tla::_0, tla::_0>, AscendC::TPosition::GM>;

    using CopyUbToGmO = Tile::CopyUb2GmTla<ArchTag, TensorUbO, TensorGmO>;
};
// Writes Union O/LSE rows straight from UB to any Q layout. Rows are ordered
// by token, with groupSize heads per token. Strides are in elements.
template <class Base>
struct TileCopyUnionRescaleO : Base {
    struct CopyUbToGmO : Base::CopyUbToGmO {
        uint32_t groupSize = 0U;
        uint64_t tokenStride = 0U;
        uint64_t headStride = 0U;
        uint32_t lseTokenStride = 0U;
        uint32_t lseHeadStride = 0U;

        template <class TensorDst, class TensorSrc>
        __aicore__ inline void operator()(const TensorDst& dst, const TensorSrc& src)
        {
            if (groupSize == 0U) {
                Base::CopyUbToGmO::operator()(dst, src);
                return;
            }
            using ElementO = typename Base::ElementO;
            const uint32_t cols = tla::get<1>(src.shape());
            const uint32_t srcStride = tla::get<0>(src.stride());
            const uint32_t firstRow = tla::get<0>(dst.coord());
            const uint32_t rows = tla::get<0>(src.shape());
            const auto srcOffset = src.layout()(src.coord());
            const uint32_t rowBytes = cols * sizeof(ElementO);
            const bool packedHeads = headStride == cols && srcStride == cols;
            if (packedHeads) {
                auto store = [&](uint32_t offset, uint32_t rowsPerBlock, uint32_t count, uint64_t gap) __aicore__ {
                    const uint32_t row = firstRow + offset;
                    const uint64_t dstOffset = (row / groupSize) * tokenStride + (row % groupSize) * headStride;
                    AscendC::DataCopyPad(
                        dst.data()[dstOffset], src.data()[srcOffset + offset * cols],
                        AscendC::DataCopyExtParams(static_cast<uint16_t>(count), rowsPerBlock * rowBytes, 0U, gap, 0U));
                };
                // SPLIT32 can put the two halves of one token on different AIVs.
                const uint32_t head = firstRow % groupSize;
                const uint32_t first = head == 0U ? 0U : min(rows, groupSize - head);
                if (first != 0U) {
                    store(0U, first, 1U, 0U);
                }
                const uint32_t fullTokens = (rows - first) / groupSize;
                if (fullTokens != 0U) {
                    store(first, groupSize, fullTokens, (tokenStride - groupSize * cols) * sizeof(ElementO));
                }
                const uint32_t written = first + fullTokens * groupSize;
                if (written < rows) {
                    store(written, rows - written, 1U, 0U);
                }
                return;
            }
            const uint32_t srcGap = (srcStride - cols) / Base::CopyUbToGmO::ELE_NUM_PER_C0;
            const uint64_t dstGap = (headStride - cols) * sizeof(ElementO);
            for (uint32_t done = 0U; done < rows;) {
                const uint32_t row = firstRow + done;
                const uint32_t token = row / groupSize;
                const uint32_t head = row % groupSize;
                const uint32_t count = min(rows - done, groupSize - head);
                const uint64_t dstOffset = token * tokenStride + head * headStride;
                AscendC::DataCopyPad(
                    dst.data()[dstOffset], src.data()[srcOffset + done * srcStride],
                    AscendC::DataCopyExtParams(static_cast<uint16_t>(count), rowBytes, srcGap, dstGap, 0U));
                done += count;
            }
        }

        // Each LSE value occupies its own 32-byte UB block.
        template <class TensorDst>
        __aicore__ inline void StoreLse(const TensorDst& dst, const AscendC::LocalTensor<float>& src)
        {
            const uint32_t firstRow = tla::get<0>(dst.coord());
            const uint32_t rows = tla::get<0>(dst.shape());
            const uint32_t dstGap = (lseHeadStride - 1U) * sizeof(float);
            for (uint32_t done = 0U; done < rows;) {
                const uint32_t row = firstRow + done;
                const uint32_t token = row / groupSize;
                const uint32_t head = row % groupSize;
                const uint32_t count = min(rows - done, groupSize - head);
                const uint64_t dstOffset =
                    static_cast<uint64_t>(token) * lseTokenStride + static_cast<uint64_t>(head) * lseHeadStride;
                AscendC::DataCopyPad(
                    dst.data()[dstOffset], src[done * 8U],
                    AscendC::DataCopyExtParams(static_cast<uint16_t>(count), sizeof(float), 0U, dstGap, 0U));
                done += count;
            }
        }
    };
};

// Output-copy policy for the ordinary E4M3 Union epilogue.
struct Fp8UnionRescaleTag {};
template <class Copy>
struct Fp8UnionOutputCopy : Copy, Fp8UnionRescaleTag {};
} // namespace NpuArch::Epilogue::Tile

#endif // EPILOGUE_TILE_TILE_COPY_HPP
