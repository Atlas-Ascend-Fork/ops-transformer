/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef ALL_REDUCE_MHC_NORM_DEF_H
#define ALL_REDUCE_MHC_NORM_DEF_H

#include <cstddef>
#include <cstdint>
#include "kernel_operator.h"
#include "all_reduce_mhc_norm_comm.h"

constexpr int32_t SUCCESS = 0;
constexpr int32_t FAIL = -1;
constexpr uint32_t MAX_RANKS = all_reduce_mhc_norm_comm::kMaxRanks;
// Resource capacity is fixed; each launch processes 6 or 8 active tokens.
constexpr uint32_t MHC_MAX_TOKENS = all_reduce_mhc_norm_comm::kMaxTokens;
constexpr uint32_t MHC_N = 4U;
constexpr uint32_t MHC_D = all_reduce_mhc_norm_comm::kHiddenSize;
constexpr uint32_t DATA_ELEMS = MHC_MAX_TOKENS * MHC_D;
constexpr uint32_t DATA_BYTES = DATA_ELEMS * sizeof(uint16_t);
constexpr uint32_t ACC_BYTES = DATA_ELEMS * sizeof(float);
constexpr uint32_t FUSED_SEGMENT_BYTES = 256U;
constexpr uint32_t FUSED_UB_WORKSPACE_BYTES = 53248U;
constexpr uint32_t WORKSPACE_ALIGN_BYTES = 128U;
constexpr uint32_t AlignWorkspace128(uint32_t bytes)
{
    return (bytes + WORKSPACE_ALIGN_BYTES - 1U) / WORKSPACE_ALIGN_BYTES * WORKSPACE_ALIGN_BYTES;
}
constexpr uint32_t ACC_OFFSET = 0U;
constexpr uint32_t PARTIAL_OFFSET = AlignWorkspace128(ACC_OFFSET + ACC_BYTES);
constexpr uint32_t SQUARE_OFFSET = PARTIAL_OFFSET + AlignWorkspace128(16U * 27U * 64U * sizeof(float));
constexpr uint32_t WORKSPACE_BYTES = AlignWorkspace128(SQUARE_OFFSET + 27U * 8U * sizeof(float));
inline bool ValidateCoreLayout26(uint32_t aivNum, uint32_t groupNum)
{
    // The supported DAV_3510 specialization always launches at least 28 MIX
    // blocks. Its fixed-shape AR carve therefore fits the UB pool; only the
    // single-peer communication group assignment remains a runtime layout check.
    return groupNum != 0U && groupNum < aivNum;
}

constexpr uint64_t NOTIFY_READY_BASE = 0x5A5A5A5AU;
constexpr uint64_t NOTIFY_SLOT_BYTES = all_reduce_mhc_norm_comm::kNotifySlotBytes;
constexpr uint64_t RECV_PHASE_BYTES = all_reduce_mhc_norm_comm::kRecvPhaseBytes;
constexpr uint64_t NOTIFY_AREA_BYTES = all_reduce_mhc_norm_comm::kNotifyAreaBytes;
constexpr uint64_t NOTIFY_BASE_OFFSET = all_reduce_mhc_norm_comm::kNotifyBaseOffset;
constexpr uint64_t COMM_MEM_BYTES = all_reduce_mhc_norm_comm::kCommMemBytes;
constexpr uint64_t PHASE_OFFSET = all_reduce_mhc_norm_comm::kPhaseOffset;

using CommContext = all_reduce_mhc_norm_comm::CommContext;

// Compute-side attributes are independent of the communication topology and
// resource handles, but remain in an independent tiling image.
struct ComputeParams26 {
    uint32_t worldSize;
    float normEps;
    float hcEps;
    uint32_t hcMult;
    uint32_t sinkhornIters;
    uint32_t tokenCount;
    uint32_t aivNum;
};

struct CommTiling26 {
    ComputeParams26 compute;
};
static_assert(sizeof(CommContext) == all_reduce_mhc_norm_comm::kCommContextBytes,
              "unexpected communication context layout");
static_assert(sizeof(ComputeParams26) == 28U, "unexpected compute parameter layout");
static_assert(sizeof(CommTiling26) == 28U, "unexpected communication tiling layout");
static_assert(offsetof(ComputeParams26, worldSize) == 0U, "unexpected world size offset");
static_assert(offsetof(ComputeParams26, normEps) == 4U, "unexpected norm epsilon offset");
static_assert(offsetof(ComputeParams26, hcEps) == 8U, "unexpected hc epsilon offset");
static_assert(offsetof(ComputeParams26, hcMult) == 12U, "unexpected hc mult offset");
static_assert(offsetof(ComputeParams26, sinkhornIters) == 16U, "unexpected sinkhorn iterations offset");
static_assert(offsetof(ComputeParams26, tokenCount) == 20U, "unexpected token count offset");
static_assert(ACC_OFFSET % WORKSPACE_ALIGN_BYTES == 0U, "acc workspace offset must be 128B aligned");
static_assert(PARTIAL_OFFSET % WORKSPACE_ALIGN_BYTES == 0U, "partial workspace offset must be 128B aligned");
static_assert(SQUARE_OFFSET % WORKSPACE_ALIGN_BYTES == 0U, "square workspace offset must be 128B aligned");
static_assert(WORKSPACE_BYTES % WORKSPACE_ALIGN_BYTES == 0U, "workspace size must be 128B aligned");

extern "C" __global__ __aicore__ void all_reduce_mhc_norm(GM_ADDR commContext, GM_ADDR hOut, GM_ADDR residual,
                                                          GM_ADDR comb, GM_ADDR post, GM_ADDR fn, GM_ADDR scale,
                                                          GM_ADDR base, GM_ADDR pre, GM_ADDR weight, GM_ADDR reduced,
                                                          GM_ADDR z, GM_ADDR y, GM_ADDR newPost, GM_ADDR newComb,
                                                          GM_ADDR newPre, GM_ADDR norm, GM_ADDR workspace,
                                                          GM_ADDR tiling);

#endif // ALL_REDUCE_MHC_NORM_DEF_H
