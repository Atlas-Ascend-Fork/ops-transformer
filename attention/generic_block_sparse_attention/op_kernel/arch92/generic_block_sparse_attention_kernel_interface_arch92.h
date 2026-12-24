/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_INTERFACE_ARCH92_H
#define GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_INTERFACE_ARCH92_H

#include "kernel_tiling/kernel_tiling.h"
#include "generic_block_sparse_attention_tilingkey_arch92.h"

// OPC first enumerates the registered keys without selecting a specialization.
#if defined(TILING_KEY_VAR) && TILING_KEY_VAR >= GBSA_OP_ARCH92_BASE && TILING_KEY_VAR < GBSA_OP_ARCH92_UNION_END
#include <type_traits>
#include "generic_block_sparse_attention_kernel_arch92.h"
#include "generic_block_sparse_attention_kernel_arch92_union.h"
#include "../attn_infra/epilogue/block/arch92/gbsa_arch92_online_softmax.hpp"
#include "../attn_infra/epilogue/block/arch92/gbsa_arch92_union_softmax.hpp"
#include "../attn_infra/epilogue/block/arch92/gbsa_arch92_prepare_kv_offsets.hpp"
#include "../attn_infra/epilogue/block/arch92/gbsa_arch92_rescale_o.hpp"

namespace GbsaKernelArch92 {

namespace detail {

constexpr uint64_t MASK_FIELD = 1000ULL;
constexpr uint64_t RESIDUAL_FIELD = 1000000000ULL;

template <class Element, class Output, uint64_t features, bool isCausal, bool hasResidual, bool IsUnion = false>
__aicore__ inline void RunKernelImpl(const RegularKernelParams& params)
{
    constexpr uint64_t PAGED_FIELD = 1000000ULL;
    constexpr uint64_t KV_LAYOUT_FIELD = 10000000ULL;
    constexpr uint64_t LSE_FIELD = 100000000ULL;
    constexpr uint64_t qLayout = features % 10ULL;
    constexpr uint64_t kvLayout = (features / KV_LAYOUT_FIELD) % 10ULL;
    constexpr bool isPaged = (features / PAGED_FIELD) % 10ULL == 1ULL;
    constexpr bool outputLse = (features / LSE_FIELD) % 10ULL == 1ULL;

    static_assert(!IsUnion || (!isCausal && !hasResidual));
    static_assert(qLayout >= 2ULL && qLayout <= 4ULL, "Unsupported arch92 query layout");
    static_assert(isPaged ? (kvLayout == 7ULL || kvLayout == 8ULL) :
                            ((qLayout == 2ULL && kvLayout == 3ULL) || (qLayout == 3ULL && kvLayout == 1ULL) ||
                             (qLayout == 4ULL && kvLayout == 2ULL)),
                  "Unsupported arch92 KV layout");
    static_assert(features == qLayout + kvLayout * KV_LAYOUT_FIELD + isCausal * MASK_FIELD + isPaged * PAGED_FIELD +
                                  outputLse * LSE_FIELD + hasResidual * RESIDUAL_FIELD,
                  "Unsupported arch92 tiling-key feature");

    constexpr auto qFormat = qLayout == 2ULL ? Format::TND : (qLayout == 3ULL ? Format::BNSD : Format::BSND);
    constexpr auto kvFormat =
        kvLayout == 3ULL ? Format::TND : (kvLayout == 1ULL || kvLayout == 8ULL ? Format::BNSD : Format::BSND);
    constexpr auto lseMode = outputLse ? Epilogue::LseMode::OUT_ONLY : Epilogue::LseMode::NONE;
    using TileShape = tla::Shape<tla::Int<128>, tla::Int<128>, tla::Int<128>>;
    using TileCopyQK = Gemm::Tile::PackedTileCopyArch92<Element, layout::RowMajor, Element, layout::ColumnMajor, float>;
    using LayoutP = std::conditional_t<IsUnion, layout::nZ, layout::zN>;
    using TileCopyPV = Gemm::Tile::PackedTileCopyArch92<Element, LayoutP, Element, layout::RowMajor, float>;
    using TileCopyO = Epilogue::Tile::TileCopyRescaleO<Arch::Ascend960DT, Output, layout::RowMajor, layout::RowMajor>;
    using QK = BlockMmadQK<TileShape, TileCopyQK, isPaged, IsUnion>;
    using PV = BlockMmadPV<TileShape, TileCopyPV, isPaged>;
    using PrepareKv = Epilogue::Block::GbsaArch92PrepareKvOffsets<isPaged, hasResidual, sizeof(Element), IsUnion>;
    using Softmax = std::conditional_t<IsUnion, Epilogue::Block::GbsaArch92UnionSoftmax<Element>,
                                       Epilogue::Block::GbsaArch92OnlineSoftmax<Element, LayoutP>>;
    using RescaleO = Epilogue::Block::GbsaArch92RescaleO<lseMode, Epilogue::LseFormat::TN1, Output, TileCopyO,
                                                         std::is_same_v<Element, fp8_e4m3fn_t>>;
    if constexpr (IsUnion) {
        GbsaUnionKernelArch92<PrepareKv, QK, Softmax, PV, RescaleO, qFormat, kvFormat, isPaged> kernel;
        kernel(params);
    } else {
        GbsaRegularKernelArch92<PrepareKv, QK, Softmax, PV, RescaleO, qFormat, kvFormat, isPaged, hasResidual, isCausal>
            kernel;
        kernel(params);
    }
}

} // namespace detail

template <uint64_t Key, bool IsUnion = false>
class RegularNonQuantInterface {
public:
    __aicore__ static inline void Run(const RegularKernelParams& params)
    {
        constexpr uint64_t BF16_OFFSET = 22220ULL;
        constexpr uint64_t dtype = GBSA_ARCH92_DTYPE_CODE(Key);
        static_assert(dtype == 0ULL || dtype == 22ULL, "Expected an FP16/BF16 non-quantized key");
        constexpr bool isBf16 = dtype == 22ULL;
        constexpr uint64_t features = Key - GBSA_OP_ARCH92_BASE - (isBf16 ? BF16_OFFSET : 0ULL);
        constexpr bool isCausal = (features / detail::MASK_FIELD) % 10ULL == 1ULL;
        constexpr bool hasResidual = (features / detail::RESIDUAL_FIELD) % 10ULL == 1ULL;
        using Element = std::conditional_t<isBf16, bfloat16_t, half>;
        detail::RunKernelImpl<Element, Element, features, isCausal, hasResidual, IsUnion>(params);
    }
};

template <uint64_t Key, bool IsUnion = false>
class Fp8Interface {
public:
    __aicore__ static inline void Run(const RegularKernelParams& params)
    {
        constexpr uint64_t dtype = GBSA_ARCH92_DTYPE_CODE(Key);
        static_assert(dtype == 1ULL || dtype == 2ULL, "Expected an E4M3FN key with FP16/BF16 output");
        constexpr uint64_t features = Key - GBSA_OP_ARCH92_BASE - dtype * 10ULL;
        using Output = std::conditional_t<dtype == 1ULL, half, bfloat16_t>;
        detail::RunKernelImpl<fp8_e4m3fn_t, Output, features, !IsUnion, false, IsUnion>(params);
    }
};

template <uint64_t Key>
__aicore__ inline void RunUnion(const RegularKernelParams& params)
{
    static_assert(Key >= GBSA_OP_ARCH92_UNION_BASE && Key < GBSA_OP_ARCH92_UNION_END);
    constexpr uint64_t UNION_OFFSET = GBSA_OP_ARCH92_UNION_BASE - GBSA_OP_ARCH92_BASE;
    constexpr uint64_t dtype = GBSA_ARCH92_DTYPE_CODE(Key);
    if constexpr (dtype == 1ULL || dtype == 2ULL) {
        Fp8Interface<Key - UNION_OFFSET, true>::Run(params);
    } else {
        RegularNonQuantInterface<Key - UNION_OFFSET, true>::Run(params);
    }
}

} // namespace GbsaKernelArch92
#endif

#endif // GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_INTERFACE_ARCH92_H
