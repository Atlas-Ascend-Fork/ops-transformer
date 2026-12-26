/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ENGRAM_FETCH_GRAD_UTILS_H
#define ENGRAM_FETCH_GRAD_UTILS_H

#if ASC_DEVKIT_MAJOR >= 9
#include "basic_api/kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

#include "engram_fetch_grad_tiling_data.h"

#include "../../common/moe/op_kernel/moe_engram_checks.h"
#include "../../common/moe/op_kernel/moe_engram_oom.h"
#include "../../common/moe/op_kernel/moe_engram_window.h"

namespace Mc2Kernel {
// 共享布局常量已收敛至 engram_fetch_grad_tiling_data.h（单一权威定义），此处仅保留 Kernel 侧私有常量
constexpr int32_t BITS_PER_BYTE = 8;
constexpr uint32_t ALIGNED_LEN_256 = 256U;

constexpr uint32_t NUM_SLOTS = EngramWindow::GRAD_SLOTS;

constexpr int32_t ENGRAM_DT_BFLOAT16 = 27;
constexpr int32_t ENGRAM_DT_FLOAT16 = 1;
constexpr int32_t ENGRAM_DT_FLOAT = 0;

constexpr uint32_t GRAD_SUB_BATCH = 8U;
constexpr uint32_t SENDCOUNT_STRIDE_RATIO = 8U;
constexpr uint32_t COMPANION_DENSE_FLAG = 0x80000000U;
constexpr uint32_t COMPANION_OFFSET_MASK = 0x7FFFFFFFU;

constexpr uint32_t MAX_BLOCK_BYTES = MAX_BLOCK_LEN_BYTES; // DataCopy blockLen(uint16) 安全上限，与 host tiling 同源

struct EngramCommContext {
    uint32_t rankId;
    uint32_t rankSize;
    uint64_t commBuffer[MAX_QP_SIZE];
    uint64_t hcommHandle[MAX_QP_SIZE];
    uint32_t channelsPerRank;
};

} // namespace Mc2Kernel

#endif
