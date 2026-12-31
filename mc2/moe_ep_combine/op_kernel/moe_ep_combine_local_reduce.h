/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MOE_EP_COMBINE_LOCAL_REDUCE_H
#define MOE_EP_COMBINE_LOCAL_REDUCE_H

#include <type_traits>
#include "moe_ep_combine_base.h"
#include "moe_ep_combine_tiling.h"
#include "moe_ep_combine_transport.h"
#include "moe_ep_combine_local_reduce_plan.h"
#include "moe_ep_combine_local_reduce_vf.h"
#include "moe_ep_combine_local_reduce_simt.h"
#include "../../common/moe/op_kernel/moe_combine_math.h"

#if defined(ENABLE_MOE_EP_COMBINE_KERNEL)
namespace MoeEpCombineImpl {
using namespace MoeEpLocalReduceLayout;

template <typename XType, bool HasTopkWeight>
class MoeEpCombineLocalReduce {
public:
    __aicore__ inline void Init(GM_ADDR context, GM_ADDR x, GM_ADDR metadata, GM_ADDR numRecvPerRank, GM_ADDR weights,
                                GM_ADDR tilingGM, TPipe* pipe, const MoeEpCombineInfo* tiling);
    __aicore__ inline void Process();

private:
    // Use a power-of-two ring for batch metadata, independent of the three UB descriptor banks.
    static constexpr uint32_t BATCH_SLOTS = 4U;

    struct Plan {
        // Fixed after LoadPlan. Member indices refer to the original dispatch order.
        uint64_t firstGroup;
        uint32_t groups;
        uint32_t firstMember;

        // PrepareTile advances nextMember. PrefetchBatch advances nextGroup as tasks consume the tile.
        uint32_t nextMember;
        uint32_t nextGroup{0U};

        // Current tile. Each batch keeps its own bank and writeback mask after selection.
        uint32_t remainingStageMask{0U};
        uint32_t tileGroups{0U};
        uint32_t tileOffset{0U};
        uint32_t nextBank{0U}; // Bank to fill on the next PrepareTile call.
        __ubuf__ uint32_t* currentBankBase{nullptr};
    };

    struct Batch {
        // Non-owning view into bankBuf_. The batch keeps its bank even after the plan rotates.
        __ubuf__ uint32_t* bank;
        uint64_t firstGroup;
        uint32_t groups;
        uint32_t members;
        uint32_t groupOffset{0U};
        uint32_t skip{0U}; // Leading direct groups belong to the sender only.
        uint32_t memberOffset{0U};
        uint32_t chunkSpan{0U}; // Logical members per input tensor, including direct holes.
        uint32_t stageMask{0U}; // Bit g selects a Stage row. Zero owns neither X queue.
    };

    // One Auto channel owns the SQ budget across plans. Compute tasks do not define submission boundaries.
    struct WriteWindow {
        GM_ADDR remote;
        uint64_t end;
        uint32_t sqBudget{HCOMM_SQ_MAX_PENDING};
        uint32_t untilCommit{GROUPS_PER_COMMIT};
    };

    template <typename T>
    __aicore__ inline void CopyColumn(const LocalTensor<T>& dst, const GlobalTensor<T>& src, uint32_t count);
    __aicore__ inline void LoadPlan(Plan& plan);
    __aicore__ inline uint32_t SelectTileEnd(Plan& plan, uint32_t offset);
    __aicore__ inline void StagePlanWeights(const Plan& plan);
    __aicore__ inline void PrepareTile(Plan& plan);
    __aicore__ inline uint32_t SelectTask(Batch& batch, const Plan& plan);
    template <bool UseRankSlot>
    __aicore__ inline void BuildTileDescriptors(const Plan& plan, uint32_t offset, uint32_t tileEnd);
    __aicore__ inline bool CopyGroupInputs(const Batch& batch, uint32_t first);
    __aicore__ inline bool PrefetchBatch(Batch& batch, Plan& plan);
    __aicore__ inline void ReduceBatch(const Batch& batch, Batch& next, Plan& plan, bool hasNext,
                                       bool& prefetchedNeedsVf);
    __aicore__ inline void StoreX(const LocalTensor<uint8_t>& packets, GM_ADDR dst, uint32_t first, uint32_t count);
    template <auto const& config>
    __aicore__ inline void WritePartial(GM_ADDR dst, GM_ADDR stage, uint32_t run, uint32_t descriptor);
    __aicore__ inline void StagePending(Batch& batch);
    __aicore__ inline void PrepareWrites(Batch& batch, WriteWindow& writes);
    __aicore__ inline void SendRange(uint32_t rank, uint64_t begin, uint64_t end, uint32_t channel);

    __aicore__ inline uint32_t Min(uint32_t a, uint32_t b) const
    {
        return a < b ? a : b;
    }

    __aicore__ inline GM_ADDR StageAddr(uint64_t group)
    {
        return stageBase_ + group * perSlotBytes_;
    }

    // A staged group must remain at or after start. Skip complete direct-only widths.
    static __aicore__ inline uint32_t NextStagedWidth(uint32_t mask, uint32_t start, uint32_t width, uint32_t widthMask)
    {
        while (((mask >> start) & widthMask) == 0U) {
            start += width;
        }
        return start;
    }

    MoeEpCombineDirectTransport transport_;
    MoeEpExceptionDump::MoeEpCoreDiagWriter diagWriter_;
    uint32_t epWorldSize_{0};
    uint32_t topK_{0};
    uint32_t axisH_{0};
    uint32_t perSlotBytes_{0};
    GM_ADDR stageBase_{nullptr};
    bool directX_{false};
    bool splitWeights_{false};
    uint32_t descriptorGroups_{0U};
    TBuf<> rankOffsetsBuf_;
    LocalTensor<int32_t> rankOffsetsTensor_;
    const MoeEpCombineInfo* tilingData_{nullptr};
    const MoeEpLocalReduceTiling* cfg_{nullptr};
    GlobalTensor<int32_t> metadata_;
    GlobalTensor<XType> x_;
    GlobalTensor<uint32_t> weights_;
    GlobalTensor<uint32_t> slotEnds_;
    GlobalTensor<uint32_t> slotRecvXIds_;
    GlobalTensor<uint32_t> slotTopkIds_;
    GlobalTensor<uint32_t> slotTokenIds_;
    TBuf<> planBuf_;
    TBuf<> bankBuf_;
    TQue<QuePosition::VECIN, 2> input_;
    TQue<QuePosition::VECOUT, 2> output_;
};

template <typename XType, bool HasTopkWeight>
__aicore__ inline void MoeEpCombineLocalReduce<XType, HasTopkWeight>::Init(GM_ADDR context, GM_ADDR x, GM_ADDR metadata,
                                                                           GM_ADDR numRecvPerRank, GM_ADDR weights,
                                                                           GM_ADDR tilingGM, TPipe* pipe,
                                                                           const MoeEpCombineInfo* tiling)
{
    transport_.Init(context, tilingGM, pipe, tiling);
    diagWriter_.Init(context, MOE_EP_CORE_DIAG_COMBINE, pipe);
    epWorldSize_ = tiling->cfg.epWorldSize;
    topK_ = tiling->cfg.topK;
    axisH_ = tiling->cfg.hidden;
    perSlotBytes_ = tiling->cfg.perSlotBytes;
    stageBase_ = transport_.GetWindowAddr(transport_.GetEpRankId(), tiling->stageWinOffset);
    const uint32_t rankBytes = Ceil((epWorldSize_ + 1U) * sizeof(int32_t), UB_ALIGN) * UB_ALIGN;
    pipe->InitBuffer(rankOffsetsBuf_, rankBytes);
    rankOffsetsTensor_ = rankOffsetsBuf_.Get<int32_t>();
    tilingData_ = tiling;
    cfg_ = &tiling->localReduce;
    metadata_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(metadata));
    const uint64_t first = cfg_->slotEndsOffset;
    const uint64_t stride = cfg_->slotColumnBytes;
    slotEnds_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(metadata + first));
    slotRecvXIds_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(metadata + first + stride));
    slotTopkIds_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(metadata + first + 2U * stride));
    slotTokenIds_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(metadata + first + 3U * stride));
    x_.SetGlobalBuffer(reinterpret_cast<__gm__ XType*>(x));
    if constexpr (HasTopkWeight) {
        weights_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(weights));
    }
    GlobalTensor<int32_t> counts;
    counts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(numRecvPerRank));
    CopyColumn(rankOffsetsTensor_, counts, epWorldSize_);
    SyncFunc<HardEvent::MTE2_S>();
    // Dispatch supplies nonnegative slot counts with sum <= recvCapacity (INT32_MAX).
    int32_t prefix = 0;
    for (uint32_t rank = 0; rank < epWorldSize_; ++rank) {
        const int32_t count = rankOffsetsTensor_.GetValue(rank);
        rankOffsetsTensor_.SetValue(rank, prefix);
        prefix += count;
    }
    rankOffsetsTensor_.SetValue(epWorldSize_, prefix);
    pipe->InitBuffer(planBuf_, cfg_->planBytes);
    pipe->InitBuffer(bankBuf_, BANK_COUNT * cfg_->bankBytes);
    pipe->InitBuffer(input_, 2, cfg_->chunkRows * cfg_->rowBytes);
    pipe->InitBuffer(output_, 2, cfg_->packetBytes);
    diagWriter_.RunPosRecord(MOE_EP_COMBINE_RUN_POS_INIT_DONE);
}

template <typename XType, bool HasTopkWeight>
template <typename T>
__aicore__ inline void MoeEpCombineLocalReduce<XType, HasTopkWeight>::CopyColumn(const LocalTensor<T>& dst,
                                                                                 const GlobalTensor<T>& src,
                                                                                 uint32_t count)
{
    static_assert(std::is_same_v<T, int32_t> || std::is_same_v<T, uint32_t>);
    DataCopyExtParams copy{1U, count * static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U};
    DataCopyPad(dst, src, copy, DataCopyPadExtParams<T>{false, 0U, 0U, 0U});
}

template <typename XType, bool HasTopkWeight>
__aicore__ inline void MoeEpCombineLocalReduce<XType, HasTopkWeight>::LoadPlan(Plan& plan)
{
    auto ends = planBuf_.Get<uint32_t>();
    const uint32_t prefix = plan.firstGroup != 0U;
    CopyColumn(ends, slotEnds_[plan.firstGroup - prefix], plan.groups + prefix);
    SyncFunc<HardEvent::MTE2_S>();
    plan.firstMember = prefix == 0U ? 0U : ends.GetValue(0U);
    plan.nextMember = plan.firstMember;
    const uint32_t members = ends.GetValue(plan.groups + prefix - 1U) - plan.firstMember;

    // The optional preceding end shifts only the ends column, never tokens or members.
    // Keep the columns read-only until all descriptor VFs have consumed the plan.
    auto tokens = ends[cfg_->planGroups + PLAN_PREFIX_WORDS];
    auto rows = tokens[cfg_->planGroups];
    CopyColumn(tokens, slotTokenIds_[plan.firstGroup], plan.groups);
    CopyColumn(rows, slotRecvXIds_[plan.firstMember], members);
    if (HasTopkWeight || epWorldSize_ >= topK_) {
        CopyColumn(rows[cfg_->planGroups * topK_], slotTopkIds_[plan.firstMember], members);
    }
    SyncFunc<HardEvent::MTE2_V>();
}

template <typename XType, bool HasTopkWeight>
__aicore__ inline void MoeEpCombineLocalReduce<XType, HasTopkWeight>::StagePlanWeights(const Plan& plan)
{
    using namespace MoeEpLocalReduceSimt;
    auto storage = planBuf_.Get<uint32_t>();
    auto ends = reinterpret_cast<__ubuf__ uint32_t*>(storage.GetPhyAddr());
    const uint32_t prefix = plan.firstGroup != 0U;
    const uint32_t groups = cfg_->planGroups;
    const uint32_t capacity = groups * topK_;
    const uint32_t rowsOffset = PLAN_PREFIX_WORDS + PLAN_GROUP_COLUMNS * groups;
    auto rows = ends + rowsOffset;
    auto packed = storage[rowsOffset + PLAN_MEMBER_COLUMNS * capacity];
    const uint32_t pitch = Ceil(topK_, UB_BLOCK_WORDS) * UB_BLOCK_WORDS;
    asc_vf_call<PackPlanWeights>(dim3(WEIGHT_THREADS), reinterpret_cast<__gm__ uint32_t*>(weights_.GetPhyAddr(0)),
                                 ends + prefix, rows, rows + capacity,
                                 reinterpret_cast<__ubuf__ uint32_t*>(packed.GetPhyAddr()), plan.firstMember,
                                 plan.groups, pitch);
    SyncFunc<HardEvent::V_MTE3>();
    // Stage before the first DB. Direct X and reduced X both reference this same weight plane.
    GlobalTensor<uint32_t> dst;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(StageAddr(plan.firstGroup) + tilingData_->weightOffset));
    const uint32_t bytes = pitch * sizeof(uint32_t);
    DataCopyExtParams copy{static_cast<uint16_t>(plan.groups), bytes, 0U, perSlotBytes_ - bytes, 0U};
    DataCopyPad(dst, packed, copy);
}

template <typename XType, bool HasTopkWeight>
__aicore__ inline uint32_t MoeEpCombineLocalReduce<XType, HasTopkWeight>::SelectTileEnd(Plan& plan, uint32_t offset)
{
    auto ends = planBuf_.Get<uint32_t>();
    plan.tileGroups = Min(descriptorGroups_, plan.groups - plan.nextGroup);
    const uint32_t tileEnd = ends.GetValue(offset + plan.tileGroups - 1U);
    // The prefix sum gives the actual occupancy of all member columns in this bank.
    if (tileEnd - plan.nextMember <= cfg_->memberPitch) {
        return tileEnd;
    }

    // Only a dense tile needs a search. Tiling reserves at least one full X batch.
    // Split at batch boundaries so that runs and chunk-relative offsets stay local.
    const uint32_t width = cfg_->batchGroups;
    uint32_t lo = 1U;
    uint32_t hi = (plan.tileGroups - 1U) / width;
    while (lo < hi) {
        const uint32_t mid = (lo + hi + 1U) / 2U;
        const uint32_t end = ends.GetValue(offset + mid * width - 1U);
        if (end - plan.nextMember <= cfg_->memberPitch) {
            lo = mid;
        } else {
            hi = mid - 1U;
        }
    }
    plan.tileGroups = lo * width;
    return ends.GetValue(offset + plan.tileGroups - 1U);
}

template <typename XType, bool HasTopkWeight>
__aicore__ inline void MoeEpCombineLocalReduce<XType, HasTopkWeight>::PrepareTile(Plan& plan)
{
    const uint32_t offset = plan.nextGroup + (plan.firstGroup != 0U);
    const uint32_t tileEnd = SelectTileEnd(plan, offset);
    auto banks = bankBuf_.Get<uint32_t>();
    plan.currentBankBase =
        reinterpret_cast<__ubuf__ uint32_t*>(banks.GetPhyAddr()) + plan.nextBank * (cfg_->bankBytes / sizeof(uint32_t));
    if (epWorldSize_ < topK_) {
        BuildTileDescriptors<true>(plan, offset, tileEnd);
    } else {
        BuildTileDescriptors<false>(plan, offset, tileEnd);
    }
    plan.nextMember = tileEnd;
    plan.nextBank = (plan.nextBank + 1U) % BANK_COUNT;
}

template <typename XType, bool HasTopkWeight>
template <bool UseRankSlot>
__aicore__ inline void MoeEpCombineLocalReduce<XType, HasTopkWeight>::BuildTileDescriptors(const Plan& plan,
                                                                                           uint32_t offset,
                                                                                           uint32_t tileEnd)
{
    auto ends = planBuf_.Get<uint32_t>();
    asc_vf_call<MoeEpLocalReduceVf::BuildGroupAddrs<UseRankSlot>>(
        plan.currentBankBase, reinterpret_cast<__ubuf__ uint32_t*>(ends.GetPhyAddr()), cfg_->planGroups, plan.nextGroup,
        offset, plan.nextMember - plan.firstMember, cfg_->memberPitch, plan.nextMember, tileEnd - plan.nextMember,
        plan.tileGroups, axisH_, topK_, transport_.GetEpRankId(), tilingData_->cfg.numMaxTokensPerRank, perSlotBytes_,
        static_cast<uint32_t>(directX_), cfg_->batchGroups, cfg_->chunkRows);
}

template <typename XType, bool HasTopkWeight>
__aicore__ inline bool MoeEpCombineLocalReduce<XType, HasTopkWeight>::CopyGroupInputs(const Batch& batch,
                                                                                      uint32_t first)
{
    const uint32_t count = Min(batch.chunkSpan, batch.members - first);
    const uint32_t pitch = cfg_->memberPitch;
    auto gapLo = batch.bank + GROUP_HEADER_WORDS + BANK_ROW_WORDS * pitch;
    auto commands = reinterpret_cast<__ubuf__ uint64_t*>(gapLo + BANK_GAP_WORDS * pitch);
    LocalTensor<XType> input = input_.template AllocTensor<XType>();
    const uint32_t bytes = axisH_ * sizeof(XType);
    const uint32_t dstStride = (cfg_->rowBytes - tilingData_->weightOffset) / UB_ALIGN;
    uint32_t packedRow = 0U;
    for (uint32_t row = 0; row < count;) {
        const uint32_t member = batch.memberOffset + first + row;
        const uint64_t command = commands[member];
        const uint32_t control = static_cast<uint32_t>(command >> 32U);
        // The VF suffix scan covers at most chunkRows. A packed task can span more logical rows.
        const uint32_t run = Min((control >> DMA_RUN_SHIFT) & DMA_RUN_MASK, Min(count - row, cfg_->chunkRows));
        if ((control & DIRECT_X_FLAG) == 0U) {
            const uint64_t src = command & DMA_OFFSET_MASK;
            const uint64_t gap =
                run == 1U ? 0U : (static_cast<uint64_t>((control >> DMA_GAP_HI_SHIFT) & 0xffU) << 32U) | gapLo[member];
            DataCopyExtParams copy{static_cast<uint16_t>(run), bytes, static_cast<int64_t>(gap), dstStride, 0U};
            DataCopyPad(input[packedRow * (cfg_->rowBytes / sizeof(XType))], x_[src], copy,
                        DataCopyPadExtParams<XType>{false, 0U, 0U, XType{}});
            packedRow += run;
        }
        row += run;
    }
    input_.EnQue(input);
    return packedRow != 0U;
}

template <typename XType, bool HasTopkWeight>
__aicore__ inline bool MoeEpCombineLocalReduce<XType, HasTopkWeight>::PrefetchBatch(Batch& batch, Plan& plan)
{
    if (plan.tileOffset == 0U) {
        SyncFunc<HardEvent::V_S>();
        const uint32_t all = (1U << plan.tileGroups) - 1U;
        plan.remainingStageMask = directX_ ? all ^ plan.currentBankBase[DIRECT_MASK_WORD] : all;
    }
    batch.bank = plan.currentBankBase;
    batch.firstGroup = plan.firstGroup + plan.nextGroup;
    batch.groupOffset = plan.tileOffset;
    plan.remainingStageMask = SelectTask(batch, plan);
    plan.nextGroup += batch.groups;
    plan.tileOffset += batch.groups;
    if (plan.tileOffset == plan.tileGroups) {
        plan.tileOffset = 0U;
    }
    return batch.stageMask != 0U && CopyGroupInputs(batch, 0U);
}

template <typename XType, bool HasTopkWeight>
__aicore__ inline uint32_t MoeEpCombineLocalReduce<XType, HasTopkWeight>::SelectTask(Batch& batch, const Plan& plan)
{
    // Keep the original WQE runs intact. Only the X view skips empty widths.
    const uint32_t remaining = plan.tileGroups - plan.tileOffset;
    const uint32_t width = cfg_->batchGroups;
    const uint32_t mask = plan.remainingStageMask;
    if (mask == 0U) {
        batch.groups = remaining;
        batch.stageMask = 0U;
        return 0U;
    }
    const uint32_t widthMask = (1U << width) - 1U;
    const uint32_t skip = NextStagedWidth(mask, 0U, width, widthMask);
    const auto ends = batch.bank + batch.groupOffset;
    const uint32_t first = batch.groupOffset + skip;
    const uint32_t begin = first == 0U ? 0U : (batch.bank[first - 1U] & MEMBER_END_MASK);
    uint32_t span = Min(skip + width, remaining);
    uint32_t members = (ends[span - 1U] & MEMBER_END_MASK) - begin;
    uint32_t active = mask & ((1U << span) - 1U);
    bool packed = false;
    if (directX_ && (active >> skip) != widthMask) {
        // Only pack whole widths that fit one input and one output tensor. Long reductions
        // retain the original chunk origin so a reversed pair can never straddle two DMAs.
        const uint32_t count = static_cast<uint32_t>(ScalarGetCountOfValue<1>(static_cast<uint64_t>(active)));
        packed = members - (span - skip - count) <= cfg_->chunkRows;
        while (packed && (mask >> span) != 0U) {
            const uint32_t next = NextStagedWidth(mask, span, width, widthMask);
            const uint32_t end = Min(next + width, remaining);
            const uint32_t merged = mask & ((1U << end) - 1U);
            const uint32_t outputs = static_cast<uint32_t>(ScalarGetCountOfValue<1>(static_cast<uint64_t>(merged)));
            const uint32_t rows = (ends[end - 1U] & MEMBER_END_MASK) - begin;
            if (outputs > width || rows - (end - skip - outputs) > cfg_->chunkRows) {
                break;
            }
            members = rows;
            span = end;
            active = merged;
            if (outputs == width) {
                break;
            }
        }
    }
    batch.skip = skip;
    batch.memberOffset = begin;
    batch.members = members;
    batch.chunkSpan = packed ? members : cfg_->chunkRows;
    batch.stageMask = active;
    // Absorb trailing direct groups only when no staged group remains.
    const uint32_t tailMask = mask >> span;
    batch.groups = tailMask == 0U ? remaining : span;
    return tailMask;
}

template <typename XType, bool HasTopkWeight>
__aicore__ inline void MoeEpCombineLocalReduce<XType, HasTopkWeight>::ReduceBatch(const Batch& batch, Batch& next,
                                                                                  Plan& plan, bool hasNext,
                                                                                  bool& prefetchedNeedsVf)
{
    if (batch.stageMask == 0U) {
        // Keep the next prefetch even when this batch owns neither queue entry.
        if (hasNext) {
            prefetchedNeedsVf = PrefetchBatch(next, plan);
        }
        return;
    }
    auto packets = output_.template AllocTensor<uint8_t>();
    for (uint32_t first = 0U; first < batch.members; first += batch.chunkSpan) {
        const uint32_t end = Min(first + batch.chunkSpan, batch.members);
        // Queue the next DMA in the second slot before waiting on the current FIFO head.
        const bool needsVf = prefetchedNeedsVf;
        if (end < batch.members) {
            prefetchedNeedsVf = CopyGroupInputs(batch, end);
        } else if (hasNext) {
            prefetchedNeedsVf = PrefetchBatch(next, plan);
        }
        auto ready = input_.template DeQue<XType>();
        if (needsVf) {
            asc_vf_call<MoeEpLocalReduceVf::ReduceGroupChunkBatch<XType>>(
                reinterpret_cast<__ubuf__ XType*>(ready.GetPhyAddr()),
                reinterpret_cast<__ubuf__ XType*>(packets.GetPhyAddr()), batch.bank, batch.groups - batch.skip, axisH_,
                cfg_->rowBytes / sizeof(XType), batch.memberOffset + first, batch.memberOffset + end,
                batch.groupOffset + batch.skip, batch.memberOffset);
        }
        input_.FreeTensor(ready);
    }
    output_.EnQue(packets);
}

template <typename XType, bool HasTopkWeight>
__aicore__ inline void MoeEpCombineLocalReduce<XType, HasTopkWeight>::StoreX(const LocalTensor<uint8_t>& packets,
                                                                             GM_ADDR dst, uint32_t first,
                                                                             uint32_t count)
{
    const uint32_t xBytes = tilingData_->weightOffset;
    GlobalTensor<uint8_t> target;
    target.SetGlobalBuffer(dst);
    DataCopyExtParams copy{static_cast<uint16_t>(count), xBytes,
                           static_cast<uint32_t>((cfg_->rowBytes - xBytes) / UB_ALIGN), perSlotBytes_ - xBytes, 0U};
    DataCopyPad(target, packets[first * cfg_->rowBytes], copy);
}

template <typename XType, bool HasTopkWeight>
template <auto const& config>
__aicore__ inline void MoeEpCombineLocalReduce<XType, HasTopkWeight>::WritePartial(GM_ADDR dst, GM_ADDR stage,
                                                                                   uint32_t run, uint32_t descriptor)
{
    const uint32_t xBytes = axisH_ * sizeof(XType);
    const uint32_t weightBytes = topK_ * sizeof(float);
    const bool direct = (descriptor & DIRECT_X_FLAG) != 0U;
    if (direct || splitWeights_) {
        GM_ADDR x = stage;
        if (direct) {
            const uint64_t row = descriptor & ~DIRECT_X_FLAG;
            x = reinterpret_cast<GM_ADDR>(x_.GetPhyAddr(0)) + row * xBytes;
        }
        if constexpr (HasTopkWeight) {
            // The second SGE always carries the full sparse K-vector immediately after X.
            AscendC::BufDesc src[2] = {{x, xBytes}, {stage + tilingData_->weightOffset, weightBytes}};
            transport_.WriteNbi<config>(dst, src, 2U);
        } else {
            transport_.WriteNbi<config>(dst, x, xBytes);
        }
    } else {
        const uint64_t length = static_cast<uint64_t>(run - 1U) * perSlotBytes_ +
                                (HasTopkWeight ? tilingData_->weightOffset + weightBytes : xBytes);
        transport_.WriteNbi<config>(dst, stage, length);
    }
}

template <typename XType, bool HasTopkWeight>
__aicore__ inline void MoeEpCombineLocalReduce<XType, HasTopkWeight>::StagePending(Batch& batch)
{
    uint32_t mask = batch.stageMask;
    if (mask == 0U) {
        return;
    }
    // A commit or SQ drain may take the head early. Consume each output exactly once.
    batch.stageMask = 0U;
    GM_ADDR stage = StageAddr(batch.firstGroup);
    auto packets = output_.template DeQue<uint8_t>();
    if (mask == (1U << batch.groups) - 1U) {
        StoreX(packets, stage, 0U, batch.groups);
    } else {
        uint32_t g = 0U;
        uint32_t packet = 0U;
        while (mask != 0U) {
            while ((mask & 1U) == 0U) {
                ++g;
                mask >>= 1U;
            }
            const uint32_t begin = g;
            do {
                ++g;
                mask >>= 1U;
            } while ((mask & 1U) != 0U);
            StoreX(packets, stage + static_cast<uint64_t>(begin) * perSlotBytes_, packet, g - begin);
            packet += g - begin;
        }
    }
    // The output queue guards MTE3 -> V reuse. WQEs reference GM, never this UB buffer.
    output_.FreeTensor(packets);
}

template <typename XType, bool HasTopkWeight>
__aicore__ inline void MoeEpCombineLocalReduce<XType, HasTopkWeight>::PrepareWrites(Batch& batch, WriteWindow& writes)
{
    // The UB batch fits two WQEBBs per group and one final channel flag.
    static_assert(GROUPS_PER_COMMIT * 2U + 1U <= HCOMM_BATCH_CAPACITY);
    GM_ADDR batchStage = StageAddr(batch.firstGroup);
    auto descriptors = batch.bank + GROUP_DESC_OFFSET;
    auto offsets = reinterpret_cast<__ubuf__ uint64_t*>(descriptors);
    for (uint32_t g = 0; g < batch.groups;) {
        const uint32_t groupIndex = batch.groupOffset + g;
        const uint32_t descriptor = descriptors[GROUP_DESC_WORDS * groupIndex + GROUP_CONTROL_WORD];
        GM_ADDR dst = writes.remote + offsets[GROUP_DESC_STRIDE_U64 * groupIndex];
        const bool direct = (descriptor & DIRECT_X_FLAG) != 0U;
        // Split writes carry exactly one X and one sparse weight vector, even for consecutive staged slots.
        const uint32_t run = (direct || splitWeights_) ? 1U : Min(descriptor, writes.untilCommit);
        const uint64_t group = batch.firstGroup + g;
        const uint32_t wqebbs = HasTopkWeight && (direct || splitWeights_) ? 2U : 1U;
        // In a mixed stream leave room for the next two-block write or drain on this one.
        const bool drain = writes.sqBudget <= wqebbs + (HasTopkWeight && (directX_ || splitWeights_) ? 1U : 0U);
        const bool last = group + run == writes.end;
        writes.untilCommit -= run;
        const bool commit = writes.untilCommit == 0U && !last;

        GM_ADDR stage = batchStage + static_cast<uint64_t>(g) * perSlotBytes_;
        if (drain || last) {
            WritePartial<DEFAULT_CQE_WQE_CONFIG>(dst, stage, run, descriptor);
        } else {
            WritePartial<DEFAULT_WQE_CONFIG>(dst, stage, run, descriptor);
        }
        transport_.AccountWrites(wqebbs);
        writes.sqBudget -= wqebbs;
        if (drain || commit) {
            // WriteNbi only builds UB descriptors. BatchCommit publishes the entire handle,
            // so issue this task's stores before the first boundary, even in the middle of a run.
            StagePending(batch);
            SyncFunc<HardEvent::MTE3_S>();
            if (drain) {
                transport_.DrainPreparedWrites();
                writes.sqBudget = HCOMM_SQ_MAX_PENDING;
            } else {
                transport_.FlushPreparedWrites(true);
            }
            if (commit) {
                writes.untilCommit = GROUPS_PER_COMMIT;
            }
        }
        g += run;
    }
}

template <typename XType, bool HasTopkWeight>
__aicore__ inline void MoeEpCombineLocalReduce<XType, HasTopkWeight>::SendRange(uint32_t rank, uint64_t begin,
                                                                                uint64_t end, uint32_t channel)
{
    transport_.BeginPreparedWrites(rank, channel);
    WriteWindow writes{transport_.GetWindowAddr(rank, tilingData_->combineDataWinOffset), end};
    Batch batches[BATCH_SLOTS]{};
    const uint32_t width = cfg_->batchGroups;
    descriptorGroups_ = (MAX_BATCH_GROUPS / width) * width;
    for (uint64_t start = begin; start < end; start += cfg_->planGroups) {
        const uint32_t groups = Min(cfg_->planGroups, static_cast<uint32_t>(end - start));
        Plan plan{start, groups, 0U, 0U};
        LoadPlan(plan);
        PrepareTile(plan);
        // Start the first X DMA before SIMT reads the original, unpermuted plan columns.
        bool prefetchedNeedsVf = PrefetchBatch(batches[0], plan);
        if constexpr (HasTopkWeight) {
            StagePlanWeights(plan);
        }
        for (uint32_t i = 0U;; ++i) {
            // The preceding prefetch may have consumed the last task of its tile.
            const bool hasNext = plan.nextGroup < groups;
            if (hasNext && plan.tileOffset == 0U) {
                PrepareTile(plan);
            }
            Batch& current = batches[i % BATCH_SLOTS];
            Batch& next = batches[(i + 1U) % BATCH_SLOTS];
            ReduceBatch(current, next, plan, hasNext, prefetchedNeedsVf);
            // MTE3 takes i-1 while the scalar pipe builds WQEs for i, independently of VF(i).
            if (i > 0U) {
                StagePending(batches[(i - 1U) % BATCH_SLOTS]);
            }
            PrepareWrites(current, writes);
            if (!hasNext) {
                StagePending(current);
                break;
            }
        }
        if (start + groups < end) {
            if constexpr (HasTopkWeight) {
                // MTE2 only refills the metadata prefix. The next SIMT VF reuses the MTE3 source plane.
                SyncFunc<HardEvent::MTE3_V>();
            }
            SyncFunc<HardEvent::V_MTE2>(); // Refill plan and bank storage after all vector readers have finished.
        }
    }
    // Publish the data tail before NotifyCompletion waits for other cores. Flags stay after SyncAll.
    SyncFunc<HardEvent::MTE3_S>();
    transport_.FlushPreparedWrites(true);
}

template <typename XType, bool HasTopkWeight>
__aicore__ inline void MoeEpCombineLocalReduce<XType, HasTopkWeight>::Process()
{
    const auto assignment = transport_.GetRankAssignment();
    if (assignment.rankStride == 0U) {
        return;
    }
    const uint32_t xBytes = axisH_ * sizeof(XType);
    const uint64_t capacity = tilingData_->recvCapacity;
    if constexpr (HasTopkWeight) {
        splitWeights_ = Mc2Combine::UseSplitWeights(tilingData_->cfg, xBytes, tilingData_->weightOffset);
    }
    directX_ = capacity <= DIRECT_X_ROW_LIMIT && capacity * xBytes <= INPUT_DMA_GAP_LIMIT && epWorldSize_ >= topK_;
    for (uint32_t index = assignment.firstRank; index < epWorldSize_; index += assignment.rankStride) {
        const uint32_t dst = transport_.ResolveRank(index, ROTATE_SERIAL_PEERS);
        // Epilogue reads self rows from X by localRecvIndex. Keep all channels in NotifyCompletion below.
        if (dst == transport_.GetEpRankId()) {
            continue;
        }
        uint64_t begin = 0U;
        uint64_t end = 0U;
        SplitCombineRange(rankOffsetsTensor_.GetValue(dst), rankOffsetsTensor_.GetValue(dst + 1U), assignment.cores,
                          assignment.channel, begin, end);
        if (begin < end) {
            SendRange(dst, begin, end, assignment.channel);
        }
    }
    transport_.NotifyCompletion(assignment, ROTATE_SERIAL_PEERS);
    DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(metadata_);
    diagWriter_.RunPosRecord(MOE_EP_COMBINE_RUN_POS_URMA_REQUESTS_ISSUE_DONE);
}

} // namespace MoeEpCombineImpl
#endif
#endif // MOE_EP_COMBINE_LOCAL_REDUCE_H
