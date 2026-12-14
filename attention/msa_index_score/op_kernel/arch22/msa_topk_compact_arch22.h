/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MSA_TOPK_COMPACT_ARCH22_H
#define MSA_TOPK_COMPACT_ARCH22_H

#include "kernel_operator.h"
#include "../msa_index_score_common.h"

namespace MsaIndexScoreNs {

template <AscendC::HardEvent Event, typename EventId>
__aicore__ inline void MsaTopkFence(EventId id)
{
    AscendC::SetFlag<Event>(id);
    AscendC::WaitFlag<Event>(id);
}

__aicore__ inline void MsaTopkSort(AscendC::LocalTensor<float>& sorted, const AscendC::LocalTensor<float>& keys,
                                   const AscendC::LocalTensor<uint32_t>& ids, AscendC::LocalTensor<float>& scratch,
                                   uint32_t aligned)
{
    AscendC::Sort<float, true>(sorted, keys, ids, scratch, static_cast<int32_t>(aligned / MSA_TOPK_SORT32_LEN));
}

template <typename T>
__aicore__ inline uint32_t MsaTopkCompact(const AscendC::LocalTensor<T>& dst, const AscendC::LocalTensor<T>& payload,
                                          const AscendC::LocalTensor<float>& keys,
                                          const AscendC::LocalTensor<uint8_t>& mask, uint32_t aligned, float threshold,
                                          AscendC::CMPMODE predicate)
{
    AscendC::CompareScalar(mask, keys, threshold, predicate, aligned);
    AscendC::PipeBarrier<PIPE_V>();
    uint64_t reserved = 0U;
    AscendC::GatherMask(dst, payload, mask.template ReinterpretCast<uint32_t>(), true, aligned, {1, 1, 8, 1}, reserved);
    MsaTopkFence<AscendC::HardEvent::V_S>(EVENT_ID1);
    return static_cast<uint32_t>(AscendC::AscendCUtils::GetRsvdCnt());
}

} // namespace MsaIndexScoreNs

#endif // MSA_TOPK_COMPACT_ARCH22_H
