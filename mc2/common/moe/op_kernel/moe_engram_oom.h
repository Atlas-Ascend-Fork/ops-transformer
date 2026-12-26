/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ENGRAM_OOM_H
#define ENGRAM_OOM_H

#if defined(ASCENDC_OOM) && ASCENDC_OOM == 1
#if ASC_DEVKIT_MAJOR >= 9
#include "basic_api/kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

namespace Mc2Kernel {

__aicore__ inline void RegisterEngramRange(uint64_t base, uint64_t bytes)
{
    if (base != 0U && bytes != 0U) {
        AscendC::OOMCheckAddrRange<uint8_t>(reinterpret_cast<GM_ADDR>(base), bytes);
    }
}

template <bool HasSf>
__aicore__ inline void RegisterEngramTrainingTables(uint64_t table, uint64_t sfTable, uint64_t rows,
                                                    uint64_t hiddenBytes, uint64_t sfBytes)
{
    RegisterEngramRange(table, rows * hiddenBytes);
    if constexpr (HasSf) {
        RegisterEngramRange(sfTable, rows * sfBytes);
    }
}

// 按 rank 索引的窗口表和平铺分轨节点表均为每个对端保存一个基址。
__aicore__ inline void RegisterEngramWindows(__gm__ const uint64_t* bases, uint32_t localRankIndex, uint32_t peerCount,
                                             uint64_t windowBytesPerPeer)
{
    RegisterEngramRange(bases[localRankIndex], windowBytesPerPeer);
    for (uint32_t peer = 0; peer < peerCount; ++peer) {
        if (peer != localRankIndex) {
            RegisterEngramRange(bases[peer], windowBytesPerPeer);
        }
    }
}
} // namespace Mc2Kernel
#endif
#endif
