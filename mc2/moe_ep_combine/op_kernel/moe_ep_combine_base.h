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
 * \file moe_ep_combine_base.h
 * \brief Compile-time buffer layouts shared by Combine tiling and kernels.
 */

#ifndef MOE_EP_COMBINE_BASE_H
#define MOE_EP_COMBINE_BASE_H

#include <cstdint>
#include "../../common/op_kernel/mc2_kernel_context.h"

namespace MoeEpCombineLayout {

// Each received token has four int32 fields: srcRank, srcToken, srcTopk, recvXIdx.
constexpr uint32_t RECV_META_FIELDS = 4U;
constexpr uint32_t META_TOKEN_IDX_OFFSET = 1U;
constexpr uint32_t META_TOPK_IDX_OFFSET = 2U;
constexpr uint32_t META_RECV_X_IDX_OFFSET = 3U;

// Metadata batches are measured in tokens, independently of Hcomm's WQEBB capacity.
constexpr uint32_t METADATA_BATCH_TOKENS = 256U;
constexpr uint32_t METADATA_BATCH_ELEMS = METADATA_BATCH_TOKENS * RECV_META_FIELDS;

// One address buffer contains SoA regions of uint64 byte offsets, each padded to 256 tokens.
// The weight region is allocated and used only when HasTopkWeight == 1.
constexpr uint32_t X_OFFSET_REGION = METADATA_BATCH_TOKENS;
constexpr uint32_t WEIGHT_OFFSET_REGION = METADATA_BATCH_TOKENS * 2U;

constexpr uint32_t HCOMM_INIT_BYTES = 512U;
constexpr uint32_t HCOMM_BATCH_BYTES = 256U * 64U;

} // namespace MoeEpCombineLayout

namespace MoeEpLocalReduceLayout {
constexpr uint32_t VECTOR_BYTES = 256U;
constexpr uint32_t VECTOR_WORDS = VECTOR_BYTES / sizeof(uint32_t);
constexpr uint32_t UB_BLOCK_WORDS = 32U / sizeof(uint32_t);
constexpr uint32_t MAX_BATCH_GROUPS = 16U;
constexpr uint32_t BANK_COUNT = 3U;
// DMA word: [direct:1, run:7, gapBytesHi:8, element offset:48]. The third word holds gapBytesLo.
// A signed 32-bit row index times H <= 8192 fits in 44 bits.
constexpr uint64_t DMA_OFFSET_MASK = (1ULL << 48U) - 1U;
constexpr uint32_t DMA_GAP_HI_SHIFT = 16U;
constexpr uint32_t DMA_RUN_SHIFT = 24U;
constexpr uint32_t DMA_RUN_MASK = 0x7fU;
// The high bit tags a direct single-member group in the UB row, group end and output descriptor.
constexpr uint32_t DIRECT_X_FLAG = 1U << 31U;
// Only relative group ends carry this flag. GM row indices and address descriptors keep their full range.
constexpr uint32_t REVERSED_PAIR_FLAG = 1U << 30U;
constexpr uint32_t MEMBER_END_MASK = ~(DIRECT_X_FLAG | REVERSED_PAIR_FLAG);
// Keep the original direct-X eligibility independent of the new DMA encoding.
constexpr uint32_t DIRECT_X_ROW_LIMIT = 1U << 25U;
constexpr uint64_t INPUT_DMA_GAP_LIMIT = 1ULL << 40;
static_assert(VECTOR_WORDS <= DMA_RUN_MASK);
constexpr uint32_t MAX_PLAN_GROUPS = 256U;
constexpr uint32_t MIN_PLAN_GROUPS = VECTOR_WORDS;
constexpr uint64_t LOCAL_REDUCE_UB_LIMIT = 248ULL * 1024U;
constexpr bool ROTATE_SERIAL_PEERS = true;
constexpr uint64_t MIXED_UB_LIMIT = 216ULL * 1024U; // 256 KiB minus system (8) and SIMT cache (32).
constexpr uint32_t GROUPS_PER_COMMIT = 64U;
// Plan columns use capacity, even for a partial plan. Only the ends column needs prefix space.
constexpr uint32_t PLAN_PREFIX_WORDS = UB_BLOCK_WORDS;
constexpr uint32_t PLAN_GROUP_COLUMNS = 2U;  // Ends and token IDs.
constexpr uint32_t PLAN_MEMBER_COLUMNS = 2U; // Rows and top-k IDs when both are present.
static_assert(MAX_PLAN_GROUPS % UB_BLOCK_WORDS == 0U && MIN_PLAN_GROUPS % UB_BLOCK_WORDS == 0U);

// Bank header: one vector of relative member ends, then one vector of destination descriptors.
// One aligned word in the unused tail of the member-end vector. No extra bank storage.
constexpr uint32_t DIRECT_MASK_WORD = VECTOR_WORDS / 2U;
static_assert(MAX_BATCH_GROUPS <= DIRECT_MASK_WORD && MAX_BATCH_GROUPS < 32U);
constexpr uint32_t GROUP_DESC_OFFSET = VECTOR_WORDS;
constexpr uint32_t GROUP_HEADER_WORDS = GROUP_DESC_OFFSET + VECTOR_WORDS;
constexpr uint32_t WORDS_PER_U64 = sizeof(uint64_t) / sizeof(uint32_t);
constexpr uint32_t GROUP_DESC_WORDS = 4U;
constexpr uint32_t GROUP_CONTROL_WORD = WORDS_PER_U64; // After the destination offset.
constexpr uint32_t GROUP_DESC_STRIDE_U64 = GROUP_DESC_WORDS / WORDS_PER_U64;
static_assert(GROUP_DESC_WORDS * MAX_BATCH_GROUPS <= VECTOR_WORDS);
static_assert(GROUP_DESC_WORDS % WORDS_PER_U64 == 0U);

// Bank member columns: one row index, one low gap word and one 64-bit DMA command per member.
constexpr uint32_t BANK_ROW_WORDS = 1U;
constexpr uint32_t BANK_GAP_WORDS = 1U;
constexpr uint32_t BANK_MEMBER_WORDS = BANK_ROW_WORDS + BANK_GAP_WORDS + WORDS_PER_U64;
} // namespace MoeEpLocalReduceLayout

#endif // MOE_EP_COMBINE_BASE_H
