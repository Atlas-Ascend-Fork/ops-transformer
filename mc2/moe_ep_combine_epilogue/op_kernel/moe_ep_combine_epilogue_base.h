/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MOE_EP_COMBINE_EPILOGUE_BASE_H
#define MOE_EP_COMBINE_EPILOGUE_BASE_H

#include <cstdint>

namespace MoeEpPartialLayout {
constexpr uint32_t MAX_TOP_K = 32U;
constexpr uint32_t ROUTE_TILE_TOKENS = 32U;
constexpr uint32_t PACKET_BUFFERS = 2U;
constexpr uint32_t MAX_PACKETS_PER_BATCH = 2U;
constexpr uint64_t LOCAL_REDUCE_UB_LIMIT = 248ULL * 1024U;
constexpr uint32_t REGISTER_BYTES = 256U;
} // namespace MoeEpPartialLayout

#endif // MOE_EP_COMBINE_EPILOGUE_BASE_H
