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
 * \file moe_ep_combine_local_reduce_plan.h
 * \brief Packet and input DMA descriptors for Local Reduce.
 */
#ifndef MOE_EP_COMBINE_LOCAL_REDUCE_PLAN_H
#define MOE_EP_COMBINE_LOCAL_REDUCE_PLAN_H

#include "moe_ep_combine_base.h"

#if defined(ENABLE_MOE_EP_COMBINE_KERNEL)
#include "basic_api/kernel_basic_intf.h"
#include "basic_api/reg_compute/kernel_reg_compute_datacopy_intf.h"
#include "basic_api/reg_compute/kernel_reg_compute_vec_binary_intf.h"
#include "basic_api/reg_compute/kernel_reg_compute_vec_binary_scalar_intf.h"
#include "basic_api/reg_compute/kernel_reg_compute_vec_duplicate_intf.h"
#include "basic_api/reg_compute/kernel_reg_compute_vec_cmpsel_intf.h"
#include "basic_api/reg_compute/kernel_reg_compute_vec_data_reorder_intf.h"
#include "basic_api/reg_compute/kernel_reg_compute_gather_mask_intf.h"
#include "basic_api/reg_compute/kernel_reg_compute_maskreg_intf.h"

namespace MoeEpLocalReduceVf {

using namespace AscendC;
using namespace MoeEpLocalReduceLayout;

// Stop the suffix minimum once it covers the longest span the consumer can use.
// Packet runs end at batch boundaries. CopyGroupInputs clips input runs to the remaining chunk.
template <uint32_t MaxLanes>
__simd_callee__ inline void ComputeRunLengths(Reg::RegTensor<uint32_t>& ends, Reg::RegTensor<uint32_t>& lane,
                                              uint32_t limit, Reg::MaskReg& all, Reg::MaskReg& active)
{
    Reg::RegTensor<uint32_t> index;
    Reg::RegTensor<uint32_t> next;
#pragma unroll
    for (uint32_t step = 1U; step < MaxLanes; step *= 2U) {
        if (step < limit) {
            Reg::Adds(index, lane, step, all);
            Reg::Mins(index, index, VECTOR_WORDS - 1U, all);
            Reg::Gather<uint32_t, uint32_t>(next, ends, index);
            Reg::Min(ends, ends, next, all);
        }
    }
    Reg::Sub(ends, ends, lane, active);
}

// The bank keeps its original four words per member. MTE2 takes a byte gap, but x_ is element indexed.
// A nonpositive step, a tag transition or a gap outside the 40-bit DMA range ends this run.
__simd_callee__ inline void BuildMemberAddrs(__ubuf__ uint32_t* rowsBase, uint32_t memberPitch, uint32_t memberCount,
                                             uint32_t hidden, uint32_t chunkRows, bool directX,
                                             Reg::RegTensor<uint32_t>& lane, Reg::MaskReg& all)
{
    auto gapLo = rowsBase + BANK_ROW_WORDS * memberPitch;
    auto command = gapLo + BANK_GAP_WORDS * memberPitch;
    Reg::RegTensor<uint32_t> gatherIndex;
    Reg::RegTensor<uint32_t> rows;
    Reg::RegTensor<uint32_t> nextRows;
    Reg::RegTensor<uint32_t> gaps;
    Reg::RegTensor<uint32_t> nextGaps;
    Reg::RegTensor<uint32_t> boundary;
    Reg::RegTensor<uint32_t> tileEnd;
    Reg::RegTensor<uint32_t> runEnds;
    Reg::RegTensor<uint32_t> scale;
    Reg::RegTensor<uint32_t> low;
    Reg::RegTensor<uint32_t> high;
    Reg::RegTensor<uint32_t> gapHigh;
    Reg::RegTensor<uint32_t> tag;
    Reg::MaskReg changed;
    Reg::MaskReg split;
    for (uint32_t begin = 0U; begin < memberCount; begin += VECTOR_WORDS) {
        uint32_t count = memberCount - begin < VECTOR_WORDS ? memberCount - begin : VECTOR_WORDS;
        const uint32_t tileCount = count;
        Reg::MaskReg active = Reg::UpdateMask<uint32_t>(count);
        Reg::LoadAlign(rows, rowsBase + begin);
        Reg::Adds(gatherIndex, lane, 1U, all);
        Reg::Mins(gatherIndex, gatherIndex, tileCount - 1U, all);
        Reg::Gather<uint32_t, uint32_t>(nextRows, rows, gatherIndex);
        Reg::Sub(gaps, nextRows, rows, all);
        Reg::Gather<uint32_t, uint32_t>(nextGaps, gaps, gatherIndex);
        Reg::Duplicate(tileEnd, tileCount, all);
        Reg::Adds(boundary, lane, 2U, all);
        Reg::Compare<uint32_t, CMPMODE::NE>(changed, gaps, nextGaps, all);
        Reg::Select(runEnds, boundary, tileEnd, changed);

        // Unsigned (step - 1) also rejects consecutive references to the same row.
        Reg::Adds(gaps, gaps, static_cast<uint32_t>(-1), all);
        Reg::Adds(boundary, lane, 1U, all);
        const uint32_t maxStep = directX ? DIRECT_X_ROW_LIMIT : DIRECT_X_FLAG;
        Reg::Compares<uint32_t, CMPMODE::GT>(split, gaps, maxStep - 1U, all);
        Reg::Select(runEnds, boundary, runEnds, split);
        Reg::Duplicate(scale, hidden * static_cast<uint32_t>(sizeof(uint16_t)), all);
        Reg::Mull(low, gapHigh, gaps, scale, all);
        Reg::Compares<uint32_t, CMPMODE::GT>(split, gapHigh, 0xffU, all);
        Reg::Select(runEnds, boundary, runEnds, split);
        Reg::Min(runEnds, runEnds, tileEnd, all);
        ComputeRunLengths<VECTOR_WORDS>(runEnds, lane, chunkRows, all, active);
        Reg::StoreAlign(gapLo + begin, low, active);

        Reg::Duplicate(scale, DIRECT_X_FLAG, active);
        Reg::And(tag, rows, scale, active);
        Reg::Sub(rows, rows, tag, active);
        Reg::Duplicate(scale, hidden, active);
        Reg::Mull(low, high, rows, scale, active);
        // Only a multi-row command consumes the byte gap. Drop overflow bits on singletons.
        Reg::Duplicate(scale, 0xffU, active);
        Reg::And(gapHigh, gapHigh, scale, active);
        Reg::ShiftLefts(gapHigh, gapHigh, static_cast<int16_t>(DMA_GAP_HI_SHIFT), active);
        Reg::ShiftLefts(runEnds, runEnds, static_cast<int16_t>(DMA_RUN_SHIFT), active);
        Reg::Or(high, high, gapHigh, active);
        Reg::Or(high, high, runEnds, active);
        Reg::Or(high, high, tag, active);
        Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_INTLV_B32>(command + WORDS_PER_U64 * begin, low, high, active);
    }
}

// Round down a batch lane or chunk-relative row. Power-of-two widths need no vector division.
__simd_callee__ inline void RoundDownToBlock(Reg::RegTensor<uint32_t>& base, Reg::RegTensor<uint32_t>& index,
                                             uint32_t width, Reg::MaskReg& all)
{
    if ((width & (width - 1U)) == 0U) {
        Reg::RegTensor<uint32_t> mask;
        Reg::Duplicate(mask, 0U - width, all);
        Reg::And(base, index, mask, all);
    } else {
        Reg::RegTensor<int32_t> divisor;
        Reg::RegTensor<int32_t> quotient;
        Reg::Duplicate(divisor, static_cast<int32_t>(width), all);
        Reg::Div(quotient, reinterpret_cast<Reg::RegTensor<int32_t>&>(index), divisor, all);
        Reg::Muls(base, reinterpret_cast<Reg::RegTensor<uint32_t>&>(quotient), width, all);
    }
}

// A two-row group crosses a DMA chunk iff its last member starts a chunk in its own X batch.
__simd_callee__ inline void ExcludeSplitPairs(Reg::MaskReg& pairs, Reg::RegTensor<uint32_t>& last,
                                              Reg::RegTensor<uint32_t>& starts, Reg::RegTensor<uint32_t>& batchStart,
                                              uint32_t chunkRows, Reg::MaskReg& all, Reg::MaskReg& groups)
{
    Reg::RegTensor<uint32_t> offset;
    Reg::RegTensor<uint32_t> chunkStart;
    Reg::RegTensor<uint32_t> base;
    Reg::Gather<uint32_t, uint32_t>(base, starts, batchStart);
    Reg::Sub(offset, last, base, groups);
    RoundDownToBlock(chunkStart, offset, chunkRows, all);
    Reg::MaskReg sameChunk;
    Reg::Compare<uint32_t, CMPMODE::NE>(sameChunk, offset, chunkStart, groups);
    Reg::And(pairs, pairs, sameChunk, groups);
}

__simd_callee__ inline void PrepareInputRows(__ubuf__ uint32_t* bank, Reg::RegTensor<uint32_t>& memberEnds,
                                             Reg::RegTensor<uint32_t>& runs, Reg::RegTensor<uint32_t>& lane,
                                             uint32_t memberCount, bool checkPairs, bool directX,
                                             Reg::RegTensor<uint32_t>& batchStart, uint32_t chunkRows,
                                             Reg::MaskReg& all, Reg::MaskReg& groups)
{
    auto recvRows = bank + GROUP_HEADER_WORDS;
    Reg::RegTensor<uint32_t> prev;
    Reg::RegTensor<uint32_t> starts;
    Reg::RegTensor<uint32_t> zero;
    Reg::RegTensor<uint32_t> last;
    Reg::RegTensor<uint32_t> lastRow;
    Reg::RegTensor<uint32_t> tagged;
    Reg::MaskReg first;
    Reg::Maxs(prev, lane, 1U, all);
    Reg::Adds(prev, prev, static_cast<uint32_t>(-1), all);
    Reg::Gather<uint32_t, uint32_t>(starts, memberEnds, prev);
    Reg::Duplicate(zero, 0U, all);
    Reg::Compares<uint32_t, CMPMODE::EQ>(first, lane, 0U, groups);
    Reg::Select(starts, zero, starts, first);
    Reg::Adds(last, memberEnds, static_cast<uint32_t>(-1), groups);
    Reg::Mins(last, last, memberCount - 1U, all);
    Reg::Gather<uint32_t, uint32_t, uint32_t>(lastRow, recvRows, last, groups);

    // Swap only the private DMA row list. Top-k indices, representative slots and GM metadata stay in logical order.
    Reg::MaskReg reverse;
    Reg::RegTensor<uint32_t> firstRow;
    if (checkPairs) {
        Reg::RegTensor<uint32_t> second;
        Reg::MaskReg pair;
        Reg::MaskReg descending;
        Reg::Adds(second, starts, 1U, groups);
        Reg::Compare<uint32_t, CMPMODE::EQ>(pair, second, last, groups);
        if (memberCount > chunkRows) {
            ExcludeSplitPairs(pair, last, starts, batchStart, chunkRows, all, groups);
        }
        Reg::Gather<uint32_t, uint32_t, uint32_t>(firstRow, recvRows, starts, pair);
        Reg::Compare<uint32_t, CMPMODE::GT>(descending, firstRow, lastRow, groups);
        Reg::And(reverse, pair, descending, groups);
        Reg::Adds(tagged, memberEnds, REVERSED_PAIR_FLAG, groups);
        Reg::Select(memberEnds, tagged, memberEnds, reverse);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_LOAD, Reg::MemType::VEC_STORE>();
    if (checkPairs) {
        Reg::Scatter<uint32_t, uint32_t>(recvRows, lastRow, starts, reverse);
        Reg::Scatter<uint32_t, uint32_t>(recvRows, firstRow, last, reverse);
    }
    if (directX) {
        Reg::MaskReg direct;
        Reg::Compare<uint32_t, CMPMODE::EQ>(direct, last, starts, groups);
        Reg::Adds(tagged, lastRow, DIRECT_X_FLAG, groups);
        Reg::Select(runs, tagged, runs, direct);
        Reg::Scatter<uint32_t, uint32_t>(recvRows, tagged, last, direct);
        Reg::Adds(tagged, memberEnds, DIRECT_X_FLAG, groups);
        Reg::Select(memberEnds, tagged, memberEnds, direct);

        // Each direct lane contributes a distinct bit. Scalar reads one word per tile after V_S.
        Reg::RegTensor<uint32_t> one;
        Reg::RegTensor<uint32_t> bits;
        Reg::RegTensor<uint32_t> bitmap;
        Reg::Duplicate(one, 1U, all);
        Reg::ShiftLeft(bits, one, reinterpret_cast<Reg::RegTensor<int32_t>&>(lane), groups);
        Reg::Select(bits, bits, zero, direct);
        Reg::Reduce<Reg::ReduceType::SUM>(bitmap, bits, all);
        Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(bank + DIRECT_MASK_WORD, bitmap, all);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_callee__ inline void StorePacketDescriptors(__ubuf__ uint32_t* bank, Reg::RegTensor<uint32_t>& token,
                                                   Reg::RegTensor<uint32_t>& slots, Reg::RegTensor<uint32_t>& lane,
                                                   uint32_t groupCount, uint32_t maxTokens, uint32_t recvStride,
                                                   Reg::MaskReg& all, Reg::MaskReg& groups,
                                                   Reg::RegTensor<uint32_t>& memberEnds, uint32_t memberCount,
                                                   bool directX, uint32_t batchGroups, uint32_t chunkRows)
{
    __ubuf__ uint32_t* descriptors = bank + GROUP_DESC_OFFSET;
    Reg::RegTensor<uint32_t> zero;
    Reg::RegTensor<uint32_t> scale;
    Reg::RegTensor<uint32_t> low;
    Reg::RegTensor<uint32_t> high;
    Reg::RegTensor<uint32_t> packedLow;
    Reg::RegTensor<uint32_t> packedHigh;
    Reg::MaskReg carry;
    Reg::MaskReg carryHigh;
    Reg::Duplicate(zero, 0U, all);
    // Preserve both words of (slot * maxTokens + token) * recvStride.
    Reg::Duplicate(scale, maxTokens, groups);
    Reg::Mull(low, high, slots, scale, groups);
    Reg::Add(carry, low, low, token, groups);
    Reg::AddC(carryHigh, high, high, zero, carry, groups);
    Reg::Duplicate(scale, recvStride, groups);
    Reg::Mull(packedLow, packedHigh, low, scale, groups);
    Reg::Muls(high, high, recvStride, groups);
    Reg::Add(packedHigh, packedHigh, high, groups);

    // Merge consecutive destination packets only within the same output batch.
    Reg::RegTensor<uint32_t> gatherIndex;
    Reg::RegTensor<uint32_t> nextLow;
    Reg::RegTensor<uint32_t> nextHigh;
    Reg::RegTensor<uint32_t> runEnds;
    Reg::RegTensor<uint32_t> boundary;
    Reg::MaskReg contiguous;
    Reg::MaskReg sameHigh;
    Reg::Adds(gatherIndex, lane, 1U, all);
    Reg::Mins(gatherIndex, gatherIndex, groupCount - 1U, all);
    Reg::Gather<uint32_t, uint32_t>(nextLow, packedLow, gatherIndex);
    Reg::Gather<uint32_t, uint32_t>(nextHigh, packedHigh, gatherIndex);
    Reg::Add(carry, low, packedLow, scale, groups);
    Reg::AddC(carryHigh, high, packedHigh, zero, carry, groups);
    Reg::Compare<uint32_t, CMPMODE::EQ>(contiguous, low, nextLow, groups);
    Reg::Compare<uint32_t, CMPMODE::EQ>(sameHigh, high, nextHigh, groups);
    Reg::And(contiguous, contiguous, sameHigh, groups);
    if (directX) {
        // A singleton reads X directly. Stop the preceding staged run before its unwritten slot.
        Reg::RegTensor<uint32_t> nextMembers;
        Reg::MaskReg nextStaged;
        Reg::Gather<uint32_t, uint32_t>(nextMembers, memberEnds, gatherIndex);
        Reg::Sub(nextMembers, nextMembers, memberEnds, groups);
        Reg::Compares<uint32_t, CMPMODE::GT>(nextStaged, nextMembers, 1U, groups);
        Reg::And(contiguous, contiguous, nextStaged, groups);
    }
    Reg::Adds(boundary, lane, 1U, all);
    Reg::Mins(boundary, boundary, groupCount, all);
    Reg::Duplicate(runEnds, groupCount, all);
    Reg::Select(runEnds, runEnds, boundary, contiguous);
    Reg::RegTensor<uint32_t> batchStart;
    // Cap each suffix at its own packet buffer. Reuse the lane base for split-pair detection.
    RoundDownToBlock(batchStart, lane, batchGroups, all);
    Reg::RegTensor<uint32_t> batchEnd;
    Reg::Adds(batchEnd, batchStart, batchGroups, all);
    Reg::Min(runEnds, runEnds, batchEnd, all);
    ComputeRunLengths<MAX_BATCH_GROUPS>(runEnds, lane, batchGroups, all, groups);
    // Mark direct rows and reversed pairs in the private bank before publishing descriptors.
    const bool checkPairs = memberCount > groupCount && chunkRows > 1U;
    if (directX || checkPairs) {
        PrepareInputRows(bank, memberEnds, runEnds, lane, memberCount, checkPairs, directX, batchStart, chunkRows, all,
                         groups);
    }
    Reg::StoreAlign(bank, memberEnds, groups);
    Reg::Mins(gatherIndex, lane, groupCount - 1U, all);
    Reg::Muls(gatherIndex, gatherIndex, GROUP_DESC_WORDS, all);
    // Each 16-byte descriptor holds the uint64 offset, a run length or tagged X row, and an unused word.
    Reg::Scatter<uint32_t, uint32_t>(descriptors, packedLow, gatherIndex, groups);
    Reg::Adds(gatherIndex, gatherIndex, 1U, all);
    Reg::Scatter<uint32_t, uint32_t>(descriptors, packedHigh, gatherIndex, groups);
    Reg::Adds(gatherIndex, gatherIndex, 1U, all);
    Reg::Scatter<uint32_t, uint32_t>(descriptors, runEnds, gatherIndex, groups);
}

// Gather unaligned batch slices from aligned plan columns. Only the private bank may be tagged for direct X.
__simd_callee__ inline void LoadBatchMembers(__ubuf__ uint32_t* recvRows, __ubuf__ uint32_t* planRows,
                                             uint32_t memberOffset, uint32_t memberCount,
                                             Reg::RegTensor<uint32_t>& lane)
{
    Reg::RegTensor<uint32_t> index;
    Reg::RegTensor<uint32_t> rows;
    for (uint32_t begin = 0U; begin < memberCount; begin += VECTOR_WORDS) {
        uint32_t count = memberCount - begin;
        Reg::MaskReg active = Reg::UpdateMask<uint32_t>(count);
        Reg::Adds(index, lane, memberOffset + begin, active);
        Reg::Gather<uint32_t, uint32_t, uint32_t>(rows, planRows, index, active);
        Reg::StoreAlign(recvRows + begin, rows, active);
    }
}

template <bool UseRankSlot>
__simd_vf__ __aicore__ inline void BuildGroupAddrs(__ubuf__ uint32_t* bank, __ubuf__ uint32_t* planEnds,
                                                   uint32_t planGroups, uint32_t first, uint32_t planOffset,
                                                   uint32_t memberOffset, uint32_t memberPitch, uint32_t memberBase,
                                                   uint32_t memberCount, uint32_t groupCount, uint32_t hidden,
                                                   uint32_t topK, uint32_t rankId, uint32_t maxTokens,
                                                   uint32_t recvStride, uint32_t directX, uint32_t batchGroups,
                                                   uint32_t chunkRows)
{
    __ubuf__ uint32_t* recvRows = bank + GROUP_HEADER_WORDS;
    Reg::RegTensor<int32_t> signedLane;
    Reg::Arange(signedLane, 0);
    auto& lane = reinterpret_cast<Reg::RegTensor<uint32_t>&>(signedLane);
    Reg::MaskReg all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();

    uint32_t count = groupCount;
    Reg::MaskReg groups = Reg::UpdateMask<uint32_t>(count);
    Reg::RegTensor<uint32_t> gatherIndex;
    Reg::RegTensor<uint32_t> memberEnds;
    auto tokens = planEnds + planGroups + PLAN_PREFIX_WORDS;
    auto rows = tokens + planGroups;
    LoadBatchMembers(recvRows, rows, memberOffset, memberCount, lane);
    Reg::RegTensor<uint32_t> token;
    Reg::Adds(gatherIndex, lane, first, groups);
    Reg::Gather<uint32_t, uint32_t, uint32_t>(token, tokens, gatherIndex, groups);
    Reg::Mins(gatherIndex, lane, groupCount - 1U, all);
    Reg::Adds(gatherIndex, gatherIndex, planOffset, all);
    Reg::Gather<uint32_t, uint32_t, uint32_t>(memberEnds, planEnds, gatherIndex, groups);
    Reg::Adds(memberEnds, memberEnds, 0U - memberBase, groups);

    Reg::RegTensor<uint32_t> slots;
    if constexpr (UseRankSlot) {
        Reg::Duplicate(slots, rankId, groups);
    } else {
        // Dispatch preserves top-k order within a group. Its last member selects the packet slot.
        auto topkIds = rows + planGroups * topK;
        Reg::Adds(gatherIndex, memberEnds, memberOffset - 1U, groups);
        Reg::Mins(gatherIndex, gatherIndex, memberOffset + memberCount - 1U, all);
        Reg::Gather<uint32_t, uint32_t, uint32_t>(slots, topkIds, gatherIndex, groups);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    StorePacketDescriptors(bank, token, slots, lane, groupCount, maxTokens, recvStride, all, groups, memberEnds,
                           memberCount, directX, batchGroups, chunkRows);
    BuildMemberAddrs(recvRows, memberPitch, memberCount, hidden, chunkRows, directX, lane, all);
}

} // namespace MoeEpLocalReduceVf
#endif
#endif // MOE_EP_COMBINE_LOCAL_REDUCE_VF_H
