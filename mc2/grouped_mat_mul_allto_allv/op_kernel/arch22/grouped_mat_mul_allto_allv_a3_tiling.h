/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MC2_GROUPED_MAT_MUL_ALLTO_ALLV_A3_TILING_H
#define MC2_GROUPED_MAT_MUL_ALLTO_ALLV_A3_TILING_H

#include "../../../quant_grouped_mat_mul_allto_allv/op_kernel/quant_grouped_mat_mul_allto_allv_tiling.h"

namespace MC2KernelTemplate {
constexpr uint32_t GMMA2AV_A3_SHORT_COUNTS_CAPACITY = 256U;
// Three one-bit flags and two communication-mode bits precede this flag on arch22.
constexpr uint64_t GMMA2AV_A3_SHORT_COUNTS_KEY_FLAG = 1ULL << 5;
} // namespace MC2KernelTemplate

using QuantGmmA2avShortTilingData = QuantGmmA2avTilingDataImpl<
    MC2KernelTemplate::TaskTilingInfoImpl<MC2KernelTemplate::GMMA2AV_A3_SHORT_COUNTS_CAPACITY>>;

#endif // MC2_GROUPED_MAT_MUL_ALLTO_ALLV_A3_TILING_H
