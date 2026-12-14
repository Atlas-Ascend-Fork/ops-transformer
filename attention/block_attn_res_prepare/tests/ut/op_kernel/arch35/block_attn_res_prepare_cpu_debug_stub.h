/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BLOCK_ATTN_RES_PREPARE_CPU_DEBUG_STUB_H
#define BLOCK_ATTN_RES_PREPARE_CPU_DEBUG_STUB_H

#include <cassert>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "tikicpulib.h"
#include "blaze_kernel_stub.h"
#include "kernel_operator.h"
#include "tensor_api/tensor.h"

// Both operator stubs can be included in one translation unit.
#ifndef BLOCK_ATTN_RES_UT_UB_PTR_OVERLOADS
#define BLOCK_ATTN_RES_UT_UB_PTR_OVERLOADS
namespace asc::te {

// Device code addresses UB by byte offset. CPU debug needs a pointer into the current core's UB.
// Limit these overloads to UB so GM pointers and other memory spaces keep SDK semantics.
template <typename Location, typename T, std::enable_if_t<std::is_same_v<Location, location::ub>, int> = 0>
__aicore__ inline auto make_mem_ptr(uint64_t byteOffset)
{
    assert(byteOffset < AscendC::TOTAL_UB_SIZE);
    AscendC::LocalTensor<uint8_t> ub(AscendC::TPosition::VECCALC, 0, AscendC::TOTAL_UB_SIZE);
    return make_mem_ptr<Location>(reinterpret_cast<__ubuf__ T*>(ub.GetPhyAddr(static_cast<uint32_t>(byteOffset))));
}

// A literal 0 otherwise selects the SDK's generic integer overload.
template <typename Location, typename T, std::enable_if_t<std::is_same_v<Location, location::ub>, int> = 0>
__aicore__ inline auto make_mem_ptr(int byteOffset)
{
    return make_mem_ptr<Location, T>(static_cast<uint64_t>(byteOffset));
}

} // namespace asc::te
#endif // BLOCK_ATTN_RES_UT_UB_PTR_OVERLOADS

#ifndef __tiling_data_ptr__
#define __tiling_data_ptr__
#endif

#ifndef GET_TILING_DATA_WITH_STRUCT
#define GET_TILING_DATA_WITH_STRUCT(tilingStruct, tilingData, tilingArg) \
    tilingStruct tilingData; \
    std::memcpy(&tilingData, tilingArg, sizeof(tilingStruct))
#endif

// The pointer must refer to an aligned object that lives for the duration of the kernel call.
#ifndef GET_TILING_DATA_PTR_WITH_STRUCT
#define GET_TILING_DATA_PTR_WITH_STRUCT(tilingStruct, tilingData, tilingArg) \
    GET_TILING_DATA_WITH_STRUCT(tilingStruct, tilingData##Storage, tilingArg); \
    auto* tilingData = &tilingData##Storage
#endif

#endif // BLOCK_ATTN_RES_PREPARE_CPU_DEBUG_STUB_H
