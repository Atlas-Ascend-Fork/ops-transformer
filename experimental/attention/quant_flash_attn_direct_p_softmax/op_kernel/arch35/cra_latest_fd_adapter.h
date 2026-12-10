/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Source-built current metadata/FlashDecode backend. No installed operator call.
#pragma once
#include "kernel_operator.h"
#include <type_traits>
#include <cstdint>
namespace CraLatestFdBackend {
namespace CraLatestAttentionCommon {}
namespace CraLatestFdTiling {}
#include "../latest_fd/common/op_kernel/const_def.h"
#include "../latest_fd/arch35/quant_flash_attn_tiling_data.h"
#include "../latest_fd/arch35/quant_flash_attn_kernel_dn.h"
#include "../latest_fd/arch35/quant_flash_attn_block_cube_dn.h"
#include "../latest_fd/arch35/quant_flash_attn_block_vector_dn.h"
} // namespace CraLatestFdBackend
namespace CraLatestFdKernel = CraLatestFdBackend::CraLatestFdKernel;
namespace CraLatestFdTiling = CraLatestFdBackend::CraLatestFdTiling;

namespace QFA_DIRECT_P_SOFTMAX_KERNEL {
using namespace optiling;
using namespace AttentionCommon;

struct CraLatestFdArguments {
    __gm__ uint8_t *q, *k, *v, *qs, *ks, *vs, *blocks, *cq, *ck, *uq, *uk;
    __gm__ uint8_t *mask, *sinks, *lse, *out, *workspace, *metadata;
    const optiling::FlashAttnTilingData* tiling;
};

template <typename QFAT>
__aicore__ inline bool CraUseLatestFd(__gm__ uint8_t* metadata, const optiling::FlashAttnTilingData* tiling,
                                      __gm__ uint8_t* sink)
{
    const auto* header = reinterpret_cast<__gm__ uint32_t*>(metadata);
    const bool latest = header[1] <= 1U && header[2] == 128U && header[3] == 256U;
    if (CraSmallFdEligible < !QFAT::hasMask && !QFAT::pageAttention &&
        QFAT::qLayout == QFA_DIRECT_P_SOFTMAX_LAYOUT::BNSD && QFAT::kvLayout == QFA_DIRECT_P_SOFTMAX_LAYOUT::BNSD &&
        QFAT::outLayout == QFA_DIRECT_P_SOFTMAX_LAYOUT::BNSD > (metadata, *tiling, sink))
        return false;
    return CRA_LATEST_FD_ENABLE && latest &&
           (header[1] == 1U || (CRA_LATEST_MULTICORE_FALLBACK_ENABLE && tiling->flashAttnBaseParams.coreNum > 1U));
}

template <QFA_DIRECT_P_SOFTMAX_LAYOUT layout>
__aicore__ inline constexpr CraLatestFdBackend::QFA_LAYOUT CraNamedLatestLayout()
{
    if constexpr (layout == QFA_DIRECT_P_SOFTMAX_LAYOUT::BSND)
        return CraLatestFdBackend::QFA_LAYOUT::BSND;
    else if constexpr (layout == QFA_DIRECT_P_SOFTMAX_LAYOUT::BNSD)
        return CraLatestFdBackend::QFA_LAYOUT::BNSD;
    else
        return CraLatestFdBackend::QFA_LAYOUT::TND;
}

template <typename QFAT>
__aicore__ __attribute__((noinline)) void RunCraLatestFd(const CraLatestFdArguments& a)
{
    using FDType =
        CraLatestFdBackend::QFAType<typename QFAT::quantType, typename QFAT::scaleType, typename QFAT::outputType,
                                    QFAT::pageAttention, CraNamedLatestLayout<QFAT::qLayout>(),
                                    (QFAT::pageAttention && QFAT::kvLayout == QFA_DIRECT_P_SOFTMAX_LAYOUT::BSND ?
                                         CraLatestFdBackend::QFA_LAYOUT::BBND :
                                         CraNamedLatestLayout<QFAT::kvLayout>()),
                                    CraNamedLatestLayout<QFAT::outLayout>(), QFAT::hasMask>;
    using Cube = CraLatestFdKernel::QuantFlashAttnBlockCubeDn<FDType>;
    using Vector = CraLatestFdKernel::QuantFlashAttnBlockVectorDn<FDType>;
    CraLatestFdTiling::FlashAttnTilingData fdTiling;
    static_assert(sizeof(fdTiling) == sizeof(*a.tiling), "paired tiling ABI");
    const auto* src = reinterpret_cast<const uint32_t*>(a.tiling);
    auto* dst = reinterpret_cast<uint32_t*>(&fdTiling);
    for (uint32_t i = 0; i < sizeof(fdTiling) / sizeof(uint32_t); ++i)
        dst[i] = src[i];
    CraLatestFdKernel::QuantFlashAttnKernelDn<FDType, Cube, Vector> kernel;
    kernel.Init(a.q, a.k, a.v, a.qs, a.ks, a.vs, a.blocks, a.cq, a.ck, a.uq, a.uk, a.mask, a.sinks, a.lse, a.out,
                a.workspace, a.metadata, &fdTiling);
    kernel.Process();
}
} // namespace QFA_DIRECT_P_SOFTMAX_KERNEL
