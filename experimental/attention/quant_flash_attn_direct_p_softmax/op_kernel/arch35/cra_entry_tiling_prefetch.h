/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */
#ifndef QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_CRA_ENTRY_TILING_PREFETCH_H_
#define QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_CRA_ENTRY_TILING_PREFETCH_H_

#include "cra_config.h"

#if CRA_ENTRY_TILING_PREFETCH_ENABLE
#include <cstddef>
#include <cstdint>
#include "quant_flash_attn_direct_p_softmax_tiling_data.h"
#include "c_api/cache_ctrl/cache_ctrl.h"

namespace QFA_DIRECT_P_SOFTMAX_KERNEL {

__aicore__ inline void PrefetchEntryBaseTiling(__gm__ uint8_t* base)
{
    constexpr uint64_t cacheLineBytes = 64U;
    static_assert(sizeof(optiling::FlashAttnTilingData) >= 2U * cacheLineBytes,
                  "Base tiling must contain two complete cache lines");
    static_assert(offsetof(optiling::QuantFlashAttnDirectPSoftmaxTilingData, baseTiling) == 0U,
                  "Production base tiling must begin at the entry pointer");
    static_assert(sizeof(((optiling::QuantFlashAttnDirectPSoftmaxTilingData*)nullptr)->baseTiling) ==
                      sizeof(optiling::FlashAttnTilingData),
                  "Both entries must use the same base tiling region");
    static_assert(sizeof(optiling::QuantFlashAttnDirectPSoftmaxTilingData) >= sizeof(optiling::FlashAttnTilingData),
                  "Production tiling must contain the complete common base");
    if ((reinterpret_cast<uint64_t>(base) & (cacheLineBytes - 1U)) != 0U) {
        return;
    }
    // The base struct also contains workspace/empty-output fields after
    // its first 128 bytes. Both entry wrappers read the complete base.
#pragma unroll
    for (uint32_t offset = 0U; offset < sizeof(optiling::FlashAttnTilingData); offset += cacheLineBytes) {
        asc_datacache_preload(reinterpret_cast<__gm__ uint64_t*>(base), int64_t(offset));
    }
}

} // namespace QFA_DIRECT_P_SOFTMAX_KERNEL
#endif

#endif
