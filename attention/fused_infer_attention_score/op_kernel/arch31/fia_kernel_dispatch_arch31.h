/* *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fia_kernel_dispatch_arch31.h
 * \brief arch31 tiling key -> kernel 模板分发（唯一入口，不再维护 TILING_KEY_IS 列表）
 */
#ifndef FIA_KERNEL_DISPATCH_ARCH31_H
#define FIA_KERNEL_DISPATCH_ARCH31_H

#include "fia_tiling_key_arch31.h"
#include "fia_kernel_legacy_arch31.h"
#include "fia_kernel_hp_prefill_arch31.h"
#include "fia_kernel_hp_decode_arch31.h"

namespace AttentionCommonArch31 {

struct FiaArch31Args {
    __gm__ uint8_t* query;
    __gm__ uint8_t* key;
    __gm__ uint8_t* value;
    __gm__ uint8_t* attenMask;
    __gm__ uint8_t* attentionOut;
    __gm__ uint8_t* workspace;
    __gm__ uint8_t* tiling;
};

template <FIA_LAYOUT_ARCH31 L>
__aicore__ inline void RunLegacyKernelArch31(const FiaArch31Args& args)
{
    using FIAT = FIATypeArch31<half, half, half, L>;
    FiaKernelLegacyArch31<FIAT> op;
    TPipe tPipe;
    op.Init(args.query, args.key, args.value, args.attenMask, args.attentionOut, args.workspace, args.tiling, &tPipe);
    op.Process();
}

// HP 路径头维为运行期（D <= 512 且 16 对齐），不需要按 D 做模板实例化。
__aicore__ inline void RunHpPrefillKernelArch31(const FiaArch31Args& args)
{
    using FIAT = FIATypeArch31<half, half, half, FIA_LAYOUT_ARCH31::BNSD, 0U, true, true>;
    FiaKernelHpPrefillArch31<FIAT> op;
    TPipe tPipe;
    op.Init(args.query, args.key, args.value, args.attenMask, args.attentionOut, args.workspace, args.tiling, &tPipe);
    op.Process();
}

__aicore__ inline void RunHpDecodeKernelArch31(const FiaArch31Args& args)
{
    using FIAT = FIATypeArch31<half, half, half, FIA_LAYOUT_ARCH31::BNSD, 0U, true, false>;
    FiaKernelHpDecodeArch31<FIAT> op;
    TPipe tPipe;
    op.Init(args.query, args.key, args.value, args.attenMask, args.attentionOut, args.workspace, args.tiling, &tPipe);
    op.Process();
}

__aicore__ inline void DispatchArch31(uint64_t tilingKey, const FiaArch31Args& args)
{
    // 编码规则见 fia_tiling_key_arch31.h；此处直接位运算，避免 __host__ constexpr 函数
    // 在 kernel 侧不可用。
    const uint32_t layout = static_cast<uint32_t>(tilingKey & 0xFULL);
    const uint32_t path = static_cast<uint32_t>((tilingKey >> 4) & 0xFULL);
    if (path == ARCH31_PATH_HP_PREFILL) {
        RunHpPrefillKernelArch31(args);
        return;
    }
    if (path == ARCH31_PATH_HP_DECODE) {
        RunHpDecodeKernelArch31(args);
        return;
    }

    switch (layout) {
        case static_cast<uint32_t>(FIA_LAYOUT_ARCH31::BSH):
            RunLegacyKernelArch31<FIA_LAYOUT_ARCH31::BSH>(args);
            break;
        case static_cast<uint32_t>(FIA_LAYOUT_ARCH31::BSND):
            RunLegacyKernelArch31<FIA_LAYOUT_ARCH31::BSND>(args);
            break;
        case static_cast<uint32_t>(FIA_LAYOUT_ARCH31::BNSD):
        default:
            RunLegacyKernelArch31<FIA_LAYOUT_ARCH31::BNSD>(args);
            break;
    }
}

} // namespace AttentionCommonArch31

#endif // FIA_KERNEL_DISPATCH_ARCH31_H
