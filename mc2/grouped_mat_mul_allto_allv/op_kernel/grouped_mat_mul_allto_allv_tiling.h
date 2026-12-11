/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file grouped_mat_mul_allto_allv_tiling.h
 */
#ifndef GROUPED_MAT_MUL_ALLTO_ALLV_TILING_H_ARCH22__
#define GROUPED_MAT_MUL_ALLTO_ALLV_TILING_H_ARCH22__

#include "../../quant_grouped_mat_mul_allto_allv/op_kernel/quant_grouped_mat_mul_allto_allv_tiling.h"

#include <cstddef>
#include "../../common/op_kernel/apace/tiling/grouped_matmul_tiling/gmm_tiling_data.h"

#pragma once

namespace Apace {
constexpr uint64_t GMM_A2AV_ROUTED_GROUP_TABLE_COUNT = 3U; // groupList, cGroupOffsetTable, bGroupOffsetTable
constexpr uint64_t GMM_A2AV_SHARED_GROUP_LIST_ENTRIES = 1U;

struct alignas(8) GroupedMatmulAlltoAllvTilingData {
    QuantGmmA2avTilingData legacyTiling;
    GroupedTilingData apaceGmmTiling;
    GroupedTilingData apaceSharedGmmTiling;
};

static_assert(offsetof(GroupedMatmulAlltoAllvTilingData, legacyTiling) == 0U, "Legacy tiling must remain the prefix");
static_assert(sizeof(GroupedMatmulAlltoAllvTilingData) % 8U == 0U, "Tiling data must be 8-byte aligned");
} // namespace Apace

#endif
