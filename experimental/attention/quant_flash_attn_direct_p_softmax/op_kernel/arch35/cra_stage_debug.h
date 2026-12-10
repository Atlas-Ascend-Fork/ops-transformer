/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CRA_STAGE_DEBUG_H
#define CRA_STAGE_DEBUG_H
#include "cra_stage_debug_capture_layout.h"

// Enable only in a diagnostic build. No runtime environment variable can enable
// code that was compiled out. Filter head is LOCAL to one operator invocation.
#ifndef CRA_STAGE_DEBUG_ENABLE
#define CRA_STAGE_DEBUG_ENABLE 0
#endif
#ifndef CRA_STAGE_DEBUG_HEAD
#define CRA_STAGE_DEBUG_HEAD -1
#endif
#ifndef CRA_STAGE_DEBUG_QUERY_TOKEN
#define CRA_STAGE_DEBUG_QUERY_TOKEN -1
#endif
#if CRA_STAGE_DEBUG_ENABLE && (!CRA_QROW64_V20_ENABLE || !CRA_QROW64_HYBRID_ENABLE || \
                               !CRA_QROW64_STATE_QUEUE_ENABLE || CRA_QROW64_CUBE_RESCALE_ENABLE)
#error Stage debug supports the perf2 V20 hybrid state-queue executor only
#endif
#if CRA_STAGE_DEBUG_CAPTURE && !CRA_STAGE_DEBUG_ENABLE
#error Binary diagnostic capture requires stage debug
#endif

#if CRA_STAGE_DEBUG_ENABLE
#include "cra_hybrid_layout.h"
namespace CraStageDebug {
// Private AIV scratch, beyond the persistent FP32 history. The debugger
// serializes tiles so QK export, P snapshot, PV export and normalize snapshot
// have disjoint lifetimes. Keep the SDK's final reserved UB area untouched.
constexpr uint32_t Base = CraHybrid::HistoryEnd;
constexpr uint32_t SnapshotBytes = 129U * 64U * sizeof(float);
constexpr uint32_t Reciprocal = Base + 128U * 64U * sizeof(float);
// Q64's only unused cross-core slot is 0 (12..15 belong to SS fallback).
// A stop-and-wait round trip uses this slot in alternating directions, like
// the original bidirectional P credits. There is never a seed or double Set.
constexpr uint32_t Ready = 0U;
constexpr uint32_t Ack = 0U;
static_assert(Base % 32U == 0U && Base + SnapshotBytes <= 253952U, "Stage debug UB extent");

enum Stage : uint32_t {
    QkFp32 = 1,
    QkFp16 = 2,
    GroupExponent = 3,
    PMappingFp16 = 4,
    Reference = 5,
    PScale = 6,
    PvNumerator = 7,
    PvDenominator = 8,
    HistoryMerge = 9,
    FinalNumerator = 10,
    FinalDenominator = 11,
    ReciprocalFp32 = 12,
    NormalizeFp32 = 13,
    OutputBf16 = 14
};
enum Format : uint32_t {
    Fp16 = 16,
    Bf16 = 17,
    Fp32 = 32,
    E8m0 = 8
};
enum Issue : uint32_t {
    Nonfinite = 1,
    ZeroDenominator = 2,
    NanScale = 3
};

__aicore__ inline bool Selected(uint32_t head, uint64_t query, uint32_t validRows)
{
    return validRows != 0U && (CRA_STAGE_DEBUG_HEAD < 0 || head == CRA_STAGE_DEBUG_HEAD) &&
           (CRA_STAGE_DEBUG_QUERY_TOKEN < 0 || (uint64_t(CRA_STAGE_DEBUG_QUERY_TOKEN) >= query &&
                                                uint64_t(CRA_STAGE_DEBUG_QUERY_TOKEN) < query + validRows));
}
} // namespace CraStageDebug

// Both full and tail VF bodies save the ACTUAL FP16 residual registers before
// int4 conversion. This is not a recomputation of the mapping in Python.
#define CRA_STAGE_SAVE_MAPPING(OFFSET, C0, C1, C2, C3, MASK) \
    do { \
        __ubuf__ half* debugMapping = (__ubuf__ half*)(uint64_t)CraStageDebug::Base; \
        StoreAlign(debugMapping + (OFFSET), C0, MASK); \
        StoreAlign(debugMapping + (OFFSET) + 128U, C1, MASK); \
        StoreAlign(debugMapping + (OFFSET) + 256U, C2, MASK); \
        StoreAlign(debugMapping + (OFFSET) + 384U, C3, MASK); \
    } while (false)
#else
#define CRA_STAGE_SAVE_MAPPING(OFFSET, C0, C1, C2, C3, MASK) \
    do { \
    } while (false)
#endif
#endif
