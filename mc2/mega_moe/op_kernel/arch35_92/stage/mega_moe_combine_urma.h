/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MEGA_MOE_COMBINE_URMA_H
#define MEGA_MOE_COMBINE_URMA_H

#include "../common/mega_moe_hcomm_version.h"

#if defined(MEGA_MOE_ARCH35_DEVICE) && defined(ENABLE_MEGA_MOE_LAYERED_KERNEL)
#include "adv_api/hcomm/hcomm.h"
#include "../common/mega_moe_constants.h"
#include "../common/mega_moe_sync.h"
#include "../../../../common/op_kernel/mc2_kernel_context.h"

namespace MegaMoeImpl::GmmKernel {

using namespace AscendC;

constexpr uint32_t COMBINE_URMA_SCRATCH_ADDR = 224U * 1024U;
constexpr uint32_t COMBINE_URMA_SCRATCH_BYTES = 512U;
constexpr uint32_t COMBINE_URMA_BATCH_ADDR = 225U * 1024U;
constexpr uint32_t COMBINE_URMA_BATCH_BYTES = L1_TILE_M_256 * HCOMM_BATCH_WQE_BYTES;
constexpr uint32_t COMBINE_URMA_MAX_PENDING_GROUPS = 8U;
static constexpr UrmaWqeEntry COMBINE_URMA_WRITE = {.odr = 5, .fence = 1, .se = 0, .cqe = 0, .inlineEn = 0};
static constexpr UrmaWqeEntry COMBINE_URMA_TAIL = {.odr = 5, .fence = 1, .se = 0, .cqe = 1, .inlineEn = 0};

struct CombineUrmaQueue {
    ChannelHandle channel = 0U;
    uint32_t rows = 0U;
    uint32_t submissions = 0U;
};

struct ClosUrmaCombinePending {
    const __gm__ Mc2Aclnn::UrmaContext* context = nullptr;
    __gm__ int32_t* consumed[COMBINE_URMA_MAX_PENDING_GROUPS]{};
    CombineUrmaQueue queue{};
    uint32_t batches = 0U;
};

__aicore__ inline bool TryDrainCombineUrmaQueue(Hcomm<COMM_PROTOCOL_UB_CTP>& comm, CombineUrmaQueue& queue)
{
    const int32_t status = comm.Drain(queue.channel);
    if (status != HCOMM_SUCCESS) {
        ascendc_assert(false, "URMA Combine completion failed: %d", status);
        return false;
    }
    queue.channel = 0U;
    queue.rows = 0U;
    queue.submissions = 0U;
    return true;
}

__aicore__ inline bool TryRetireClosUrmaCombine(ClosUrmaCombinePending& pending)
{
    if (pending.batches == 0U) {
        return true;
    }
    Hcomm<COMM_PROTOCOL_UB_CTP> comm;
    comm.Init(LocalTensor<uint8_t>(TPosition::VECCALC, COMBINE_URMA_SCRATCH_ADDR, COMBINE_URMA_SCRATCH_BYTES),
              COMBINE_URMA_SCRATCH_BYTES);
    if (pending.queue.channel != 0U && !TryDrainCombineUrmaQueue(comm, pending.queue)) {
        return false;
    }
    for (uint32_t batch = 0; batch < pending.batches; ++batch) {
        if (pending.consumed[batch] != nullptr) {
            atomicAdd(pending.consumed[batch], int32_t(1));
        }
    }
    GmDataBarrier();
    pending.batches = 0U;
    return true;
}

} // namespace MegaMoeImpl::GmmKernel
#endif

#endif
