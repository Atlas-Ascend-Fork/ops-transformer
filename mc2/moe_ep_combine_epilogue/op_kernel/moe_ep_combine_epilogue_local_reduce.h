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
 * \file moe_ep_combine_epilogue_local_reduce.h
 * \brief Collect one partial per contributing expert rank and reduce it on the source rank.
 */
#ifndef MOE_EP_COMBINE_EPILOGUE_LOCAL_REDUCE_H
#define MOE_EP_COMBINE_EPILOGUE_LOCAL_REDUCE_H

#include "moe_ep_combine_epilogue_base.h"
#include "moe_ep_combine_epilogue_common.h"
#include "../../common/moe/op_kernel/moe_combine_math.h"

#if defined(ENABLE_MOE_EP_COMBINE_EPILOGUE_KERNEL)
#include "basic_api/reg_compute/kernel_reg_compute_datacopy_intf.h"
#include "basic_api/reg_compute/kernel_reg_compute_maskreg_intf.h"
#include "basic_api/reg_compute/kernel_reg_compute_vec_duplicate_intf.h"
#include "basic_api/reg_compute/kernel_reg_compute_pack_intf.h"
#include "basic_api/reg_compute/kernel_reg_compute_vec_binary_intf.h"
#include "basic_api/reg_compute/kernel_reg_compute_vec_vconv_intf.h"

namespace MoeEpCombineEpilogueImpl {

// A local row carries just one weight. The local owner has exclusive use of this k position.
__simd_callee__ inline void StoreLocalWeight(__ubuf__ uint32_t* weights, __ubuf__ uint8_t* source, uint32_t k)
{
    uint32_t one = 1U;
    Reg::MaskReg single = Reg::UpdateMask<uint32_t>(one);
    Reg::RegTensor<uint32_t> src, index;
    Reg::LoadAlign(src, reinterpret_cast<__ubuf__ uint32_t*>(source));
    Reg::Duplicate(index, k, single);
    Reg::Scatter<uint32_t, uint32_t>(weights, src, index, single);
}

// Independent hidden slices share the packet loop, preserving the addition order in every lane.
template <typename T, uint16_t Registers>
__simd_callee__ inline void AccumulateHidden(__ubuf__ float* accumulator, __ubuf__ uint8_t* packets,
                                             uint32_t packetStride, uint16_t packetCount, uint32_t offset,
                                             Reg::MaskReg& active, Reg::MaskReg& inputMask)
{
    constexpr uint32_t elements = MoeEpPartialLayout::REGISTER_BYTES / sizeof(float);
    static constexpr Reg::CastTrait castTrait = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                 Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    Reg::RegTensor<float> sums[Registers];
#pragma unroll
    for (uint16_t lane = 0; lane < Registers; ++lane) {
        Reg::LoadAlign(sums[lane], accumulator + offset + lane * elements);
    }
    for (uint16_t p = 0; p < packetCount; ++p) {
        auto input = reinterpret_cast<__ubuf__ T*>(packets + p * packetStride) + offset;
        Reg::RegTensor<T> packed[Registers];
#pragma unroll
        for (uint16_t lane = 0; lane < Registers; ++lane) {
            Reg::LoadAlign<T, Reg::DataCopyMode::DATA_BLOCK_COPY>(packed[lane], input + lane * elements, 1U, inputMask);
        }
#pragma unroll
        for (uint16_t lane = 0; lane < Registers; ++lane) {
            Reg::RegTensor<uint32_t> unpacked;
            Reg::RegTensor<float> value;
            Reg::UnPack(unpacked, reinterpret_cast<Reg::RegTensor<uint16_t>&>(packed[lane]));
            Reg::Cast<float, T, castTrait>(value, reinterpret_cast<Reg::RegTensor<T>&>(unpacked), active);
            Reg::Add(sums[lane], sums[lane], value, active);
        }
    }
#pragma unroll
    for (uint16_t lane = 0; lane < Registers; ++lane) {
        Reg::StoreAlign(accumulator + offset + lane * elements, sums[lane], active);
    }
}

template <typename T, bool HasTopkWeight, bool WithSingleton>
__simd_vf__ __aicore__ inline void AccumulatePartials(__ubuf__ float* accumulator, __ubuf__ uint8_t* packets,
                                                      __ubuf__ uint32_t* weights, uint32_t packetStride,
                                                      uint16_t packetCount, uint32_t weightOffset, uint32_t topK,
                                                      uint32_t hidden, uint32_t singleton, uint32_t localK)
{
    constexpr uint32_t elements = MoeEpPartialLayout::REGISTER_BYTES / sizeof(float);
    constexpr uint16_t registersPerRound = 2U;
    constexpr uint32_t width = registersPerRound * elements;
    const uint16_t rounds = static_cast<uint16_t>(hidden / width);
    Reg::MaskReg full = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    uint32_t halfCount = elements;
    Reg::MaskReg halfInput = Reg::UpdateMask<uint16_t>(halfCount);
    for (uint16_t round = 0; round < rounds; ++round) {
        AccumulateHidden<T, registersPerRound>(accumulator, packets, packetStride, packetCount, round * width, full,
                                               halfInput);
    }
    // The last incomplete pair can contain one full register and one masked register.
    const uint32_t tail = rounds * width;
    uint32_t remaining = hidden - tail;
    const uint16_t repeats = static_cast<uint16_t>((remaining + elements - 1U) / elements);
    for (uint16_t repeat = 0; repeat < repeats; ++repeat) {
        uint32_t inputCount = remaining;
        Reg::MaskReg active = Reg::UpdateMask<float>(remaining);
        inputCount -= remaining;
        Reg::MaskReg inputMask = Reg::UpdateMask<uint16_t>(inputCount);
        AccumulateHidden<T, 1U>(accumulator, packets, packetStride, packetCount, tail + repeat * elements, active,
                                inputMask);
    }
    if constexpr (HasTopkWeight) {
        Reg::MaskReg active = Reg::UpdateMask<uint32_t>(topK);
        Reg::RegTensor<uint32_t> bits;
        Reg::LoadAlign(bits, weights);
        // A mixed pair has at most one remote K-vector. Its X keeps its original accumulation position.
        const uint16_t remoteCount = packetCount - static_cast<uint16_t>(WithSingleton);
        for (uint16_t p = 0; p < remoteCount; ++p) {
            Reg::RegTensor<uint32_t> src;
            const uint32_t index = WithSingleton ? 1U - singleton : p;
            auto partial = reinterpret_cast<__ubuf__ uint32_t*>(packets + index * packetStride + weightOffset);
            Reg::LoadAlign(src, partial);
            Reg::Or(bits, bits, src, active);
        }
        Reg::StoreAlign(weights, bits, active);
        if constexpr (WithSingleton) {
            Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_STORE>();
            StoreLocalWeight(weights, packets + singleton * packetStride + weightOffset, localK);
        }
    }
}

// Local members occupy one position in the FP32 reduction, even if they span several input batches.
// Before the final Cast the X portion of resultQue_ is free to hold the FP16/BF16 partial.
template <typename T, bool HasTopkWeight, bool Finish>
__simd_vf__ __aicore__ inline void ReduceLocalRows(__ubuf__ float* accumulator, __ubuf__ T* partial, __ubuf__ T* seed,
                                                   __ubuf__ uint8_t* packets, __ubuf__ uint32_t* weights,
                                                   uint32_t packetStride, uint16_t firstAdd, uint16_t count,
                                                   uint32_t weightOffset, uint32_t positions, uint32_t hidden)
{
    constexpr uint32_t elementsPerRegister = MoeEpPartialLayout::REGISTER_BYTES / sizeof(float);
    static constexpr Reg::CastTrait castTrait = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                 Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    const uint16_t repeats = static_cast<uint16_t>((hidden + elementsPerRegister - 1U) / elementsPerRegister);
    uint32_t remaining = hidden;
    for (uint16_t repeat = 0; repeat < repeats; ++repeat) {
        const uint32_t offset = repeat * elementsPerRegister;
        uint32_t n = remaining;
        Reg::MaskReg active = Reg::UpdateMask<float>(remaining);
        n -= remaining;
        Reg::MaskReg lanes = Reg::UpdateMask<uint16_t>(n);
        Reg::RegTensor<T> sum;
        Reg::LoadAlign<T, Reg::DataCopyMode::DATA_BLOCK_COPY>(sum, seed + offset, 1U, lanes);
        for (uint16_t p = firstAdd; p < count; ++p) {
            auto input = reinterpret_cast<__ubuf__ T*>(packets + p * packetStride);
            Reg::RegTensor<T> value;
            Reg::LoadAlign<T, Reg::DataCopyMode::DATA_BLOCK_COPY>(value, input + offset, 1U, lanes);
            Reg::Add<T, Reg::MaskMergeMode::ZEROING>(sum, sum, value, lanes);
        }
        if constexpr (Finish) {
            Reg::RegTensor<uint32_t> unpacked;
            Reg::RegTensor<float> value, acc;
            Reg::LoadAlign(acc, accumulator + offset);
            Reg::UnPack(unpacked, reinterpret_cast<Reg::RegTensor<uint16_t>&>(sum));
            Reg::Cast<float, T, castTrait>(value, reinterpret_cast<Reg::RegTensor<T>&>(unpacked), active);
            Reg::Add(acc, acc, value, active);
            Reg::StoreAlign(accumulator + offset, acc, active);
        } else {
            Reg::StoreAlign(partial + offset, sum, lanes);
        }
    }
    if constexpr (HasTopkWeight) {
        for (uint16_t p = 0; p < count; ++p) {
            StoreLocalWeight(weights, packets + p * packetStride + weightOffset, (positions >> (p * 8U)) & 0xffU);
        }
    }
}

template <typename XType, bool HasTopkWeight>
class MoeEpCombineLocalReduceEpilogue {
public:
    __aicore__ inline void Init(GM_ADDR context, GM_ADDR x, GM_ADDR topkIdx, GM_ADDR recvSrcMetadata,
                                GM_ADDR topkWeights, GM_ADDR combinedX, GM_ADDR combinedTopkWeights, GM_ADDR tilingGM,
                                TPipe* pipe, const MoeEpCombineEpilogueInfo* info);
    __aicore__ inline void Process();

private:
    static constexpr uint32_t LOCAL_SLOT = MoeEpPartialLayout::MAX_TOP_K;
    struct LocalMember {
        uint32_t row;
        uint32_t k;
    };
    struct Route {
        uint32_t slots[MoeEpPartialLayout::MAX_TOP_K];
        LocalMember local[MoeEpPartialLayout::MAX_TOP_K];
        uint32_t remaining;
        uint32_t localRemaining;
        uint32_t localCount;
    };
    struct Batch {
        uint16_t count{0U};
        uint16_t singleton{MoeEpPartialLayout::MAX_PACKETS_PER_BATCH};
        bool reduceLocal{false};
        bool first{false};
        bool last{false};
        uint32_t positions{0U}; // One byte per local k, in DMA order.
    };
    // A local singleton can be paired with one remote packet in either order.
    static_assert(MoeEpPartialLayout::MAX_PACKETS_PER_BATCH <= 2U);
    static_assert(MoeEpPartialLayout::MAX_TOP_K <= 256U);
    __aicore__ inline void ReduceTokens();
    __aicore__ inline void CollectSlots(Route& route, LocalTensor<int32_t> ids, LocalTensor<int32_t> indices);
    __aicore__ inline void LoadLocalRow(LocalTensor<uint8_t> dst, const LocalMember& member);
    __aicore__ inline uint16_t LoadRemote(LocalTensor<uint8_t> dst, uint32_t token, const Route& route,
                                          uint32_t available);
    __aicore__ inline Batch LoadPackets(uint32_t token, Route& route);
    template <bool WithSingleton>
    __aicore__ inline void AccumulateBatch(const Batch& batch, LocalTensor<uint8_t> packets,
                                           LocalTensor<uint32_t> weights);
    template <bool Finish>
    __aicore__ inline void AccumulateLocal(const Batch& batch, LocalTensor<uint8_t> packets,
                                           LocalTensor<uint8_t> result, LocalTensor<uint32_t> weights);
    __aicore__ inline void Accumulate(const Batch& batch, LocalTensor<uint8_t> result, LocalTensor<uint32_t> weights);
    __aicore__ inline void ReduceTile(uint32_t first, uint32_t rows, LocalTensor<int32_t> ids,
                                      LocalTensor<int32_t> indices);
    __aicore__ inline void StoreResult(uint32_t token);

    MoeEpCombineCompletion completion_;
    uint32_t tStart_{0};
    uint32_t tEnd_{0};
    uint32_t tPerCore_{0};
    const MoeEpCombineEpilogueInfo* tilingData_{nullptr};
    TPipe* tpipe_{nullptr};
    uint32_t axisH_{0};
    uint32_t topK_{0};
    uint32_t tokenBytes_{0};
    uint32_t remoteBytes_{0}; // Bytes in the first DMA, excluding separately loaded weights.
    bool splitWeights_{false};
    uint64_t slotStride_{0};
    uint64_t packetGapBlocks_{0};
    GlobalTensor<int32_t> topkIdx_;
    GlobalTensor<int32_t> localIndices_;
    GlobalTensor<uint8_t> x_;
    GlobalTensor<uint8_t> topkWeights_;
    GlobalTensor<XType> combinedX_;
    GlobalTensor<uint32_t> combinedWeights_;
    GlobalTensor<uint8_t> packets_;
    TBuf<> idsBuf_;
    TBuf<> accBuf_;
    TQue<QuePosition::VECIN, MoeEpPartialLayout::PACKET_BUFFERS> packetQue_;
    TQue<QuePosition::VECOUT, 1> resultQue_;
};

template <typename XType, bool HasTopkWeight>
__aicore__ inline void MoeEpCombineLocalReduceEpilogue<XType, HasTopkWeight>::Init(
    GM_ADDR context, GM_ADDR x, GM_ADDR topkIdx, GM_ADDR recvSrcMetadata, GM_ADDR topkWeights, GM_ADDR combinedX,
    GM_ADDR combinedTopkWeights, GM_ADDR tilingGM, TPipe* pipe, const MoeEpCombineEpilogueInfo* info)
{
    tpipe_ = pipe;
    tilingData_ = info;
    Mc2Combine::SplitCoreRange(info->cfg.numTokens, info->aivNum, GetBlockIdx(), tPerCore_, tStart_, tEnd_);
    axisH_ = info->cfg.hidden;
    tokenBytes_ = axisH_ * sizeof(XType);
    topK_ = info->cfg.topK;
    if constexpr (HasTopkWeight) {
        splitWeights_ = Mc2Combine::UseSplitWeights(info->cfg, tokenBytes_, info->weightOffset);
    }
    remoteBytes_ = HasTopkWeight && !splitWeights_ ? info->weightOffset + topK_ * sizeof(uint32_t) : tokenBytes_;
    slotStride_ = static_cast<uint64_t>(info->cfg.numMaxTokensPerRank) * info->cfg.perSlotBytes;
    // The UB gap follows the 32-byte aligned payload, including DataCopyPad's right padding.
    const uint64_t padded = (remoteBytes_ + UB_ALIGN - 1U) / UB_ALIGN * UB_ALIGN;
    packetGapBlocks_ = (info->packetBufferBytes - padded) / UB_ALIGN;
    completion_.Init<Mc2Aclnn::MoeCommContext, false>(context, tilingGM, pipe, info);
    topkIdx_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topkIdx));
    localIndices_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(recvSrcMetadata + info->localRecvIndexOffset));
    x_.SetGlobalBuffer(x);
    combinedX_.SetGlobalBuffer(reinterpret_cast<__gm__ XType*>(combinedX));
    if constexpr (HasTopkWeight) {
        topkWeights_.SetGlobalBuffer(topkWeights);
        combinedWeights_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(combinedTopkWeights));
    }
    packets_.SetGlobalBuffer(completion_.GetDataWindowAddr());
}

template <typename XType, bool HasTopkWeight>
__aicore__ inline void MoeEpCombineLocalReduceEpilogue<XType, HasTopkWeight>::ReduceTokens()
{
    using namespace MoeEpPartialLayout;
    const uint32_t tileElements = ROUTE_TILE_TOKENS * topK_;
    tpipe_->InitBuffer(idsBuf_, 2U * tileElements * sizeof(int32_t));
    tpipe_->InitBuffer(accBuf_, tilingData_->accumulatorBytes);
    tpipe_->InitBuffer(packetQue_, PACKET_BUFFERS, tilingData_->packetBufferBytes * tilingData_->packetsPerBatch);
    tpipe_->InitBuffer(resultQue_, 1U, tilingData_->packetBufferBytes);
    auto ids = idsBuf_.Get<int32_t>();
    auto indices = ids[tileElements];
    for (uint32_t first = tStart_; first < tEnd_;) {
        const uint32_t rows = tEnd_ - first < ROUTE_TILE_TOKENS ? tEnd_ - first : ROUTE_TILE_TOKENS;
        DataCopyExtParams copy{1U, static_cast<uint32_t>(rows * topK_ * sizeof(int32_t)), 0U, 0U, 0U};
        const uint64_t start = static_cast<uint64_t>(first) * topK_;
        DataCopyPad(ids, topkIdx_[start], copy, DataCopyPadExtParams<int32_t>{});
        DataCopyPad(indices, localIndices_[start], copy, DataCopyPadExtParams<int32_t>{});
        SyncFunc<HardEvent::MTE2_S>();
        ReduceTile(first, rows, ids, indices);
        SyncFunc<HardEvent::S_MTE2>();
        first += rows;
    }
}

template <typename XType, bool HasTopkWeight>
__aicore__ inline void MoeEpCombineLocalReduceEpilogue<XType, HasTopkWeight>::CollectSlots(Route& route,
                                                                                           LocalTensor<int32_t> ids,
                                                                                           LocalTensor<int32_t> indices)
{
    constexpr uint32_t bits = sizeof(uint32_t) * 8U;
    uint32_t seen[(Mc2Aclnn::HCCL_MAX_RANK_SIZE + bits - 1U) / bits]{};
    route.remaining = 0U;
    route.localCount = 0U;
    // The last k for each owner selects its slot. Pop these slots in ascending representative-k order.
    for (uint32_t end = topK_; end > 0U; --end) {
        const uint32_t k = end - 1U;
        const uint32_t expert = static_cast<uint32_t>(ids.GetValue(k));
        if (expert >= tilingData_->cfg.numExperts) {
            continue;
        }
        const uint32_t owner = expert / tilingData_->cfg.numLocalExperts;
        if (owner == completion_.GetEpRankId()) {
            const uint32_t row = static_cast<uint32_t>(indices.GetValue(k));
            if (row < tilingData_->recvCapacity) {
                if (route.localCount == 0U) {
                    route.slots[route.remaining++] = LOCAL_SLOT;
                }
                route.local[route.localCount++] = {row, k};
            }
            continue;
        }
        const uint32_t bit = 1U << (owner % bits);
        if ((seen[owner / bits] & bit) == 0U) {
            seen[owner / bits] |= bit;
            route.slots[route.remaining++] = tilingData_->cfg.epWorldSize < topK_ ? owner : k;
        }
    }
    route.localRemaining = route.localCount;
}

template <typename XType, bool HasTopkWeight>
__aicore__ inline void MoeEpCombineLocalReduceEpilogue<XType, HasTopkWeight>::LoadLocalRow(LocalTensor<uint8_t> dst,
                                                                                           const LocalMember& member)
{
    DataCopyPad(dst, x_[static_cast<uint64_t>(member.row) * tokenBytes_],
                DataCopyExtParams{1U, tokenBytes_, 0U, 0U, 0U}, DataCopyPadExtParams<uint8_t>{});
    if constexpr (HasTopkWeight) {
        DataCopyPad(dst[tilingData_->weightOffset], topkWeights_[static_cast<uint64_t>(member.row) * sizeof(uint32_t)],
                    DataCopyExtParams{1U, sizeof(uint32_t), 0U, 0U, 0U}, DataCopyPadExtParams<uint8_t>{});
    }
}

template <typename XType, bool HasTopkWeight>
__aicore__ inline uint16_t MoeEpCombineLocalReduceEpilogue<XType, HasTopkWeight>::LoadRemote(LocalTensor<uint8_t> dst,
                                                                                             uint32_t token,
                                                                                             const Route& route,
                                                                                             uint32_t available)
{
    const uint32_t slot = route.slots[route.remaining - 1U];
    const uint64_t offset = slot * slotStride_ + static_cast<uint64_t>(token) * tilingData_->cfg.perSlotBytes;
    DataCopyExtParams copy{1U, remoteBytes_, 0U, 0U, 0U};
    uint64_t pairStep = 0U;
    if (available >= 2U && route.remaining >= 2U) {
        const uint32_t next = route.slots[route.remaining - 2U];
        // Rank slots may descend. Keep the original accumulation order in that case.
        if (next != LOCAL_SLOT && next > slot) {
            const uint64_t step = (next - slot) * slotStride_;
            // A split pair needs a representable source stride for both X and the shorter weight vector.
            if (step >= remoteBytes_ && step - remoteBytes_ < (1ULL << 40U) && packetGapBlocks_ <= 65535U &&
                (!splitWeights_ || step < (1ULL << 40U))) {
                pairStep = step;
                copy.blockCount = 2U;
                copy.srcStride = static_cast<int64_t>(step - remoteBytes_);
                copy.dstStride = static_cast<int64_t>(packetGapBlocks_);
            }
        }
    }
    DataCopyPad(dst, packets_[offset], copy, DataCopyPadExtParams<uint8_t>{});
    if constexpr (HasTopkWeight) {
        if (splitWeights_) {
            // Both DMAs use the same slots and UB rows. Only UB retains the alignment gap before weights.
            const uint32_t bytes = topK_ * sizeof(uint32_t);
            const uint32_t padded = (bytes + UB_ALIGN - 1U) / UB_ALIGN * UB_ALIGN;
            DataCopyExtParams weights{copy.blockCount, bytes, 0U, 0U, 0U};
            if (copy.blockCount == 2U) {
                weights.srcStride = static_cast<int64_t>(pairStep - bytes);
                weights.dstStride = (tilingData_->packetBufferBytes - padded) / UB_ALIGN;
            }
            DataCopyPad(dst[tilingData_->weightOffset], packets_[offset + tokenBytes_], weights,
                        DataCopyPadExtParams<uint8_t>{});
        }
    }
    return copy.blockCount;
}

template <typename XType, bool HasTopkWeight>
__aicore__ inline typename MoeEpCombineLocalReduceEpilogue<XType, HasTopkWeight>::Batch
MoeEpCombineLocalReduceEpilogue<XType, HasTopkWeight>::LoadPackets(uint32_t token, Route& route)
{
    Batch batch;
    if (route.remaining == 0U) {
        return batch;
    }
    const uint32_t stride = tilingData_->packetBufferBytes;
    const uint32_t capacity = tilingData_->packetsPerBatch;
    auto packets = packetQue_.AllocTensor<uint8_t>();
    batch.reduceLocal = route.localCount > 1U && route.slots[route.remaining - 1U] == LOCAL_SLOT;
    if (batch.reduceLocal) {
        // Pop local rows in ascending k. Do not advance the owner until its entire partial is ready.
        batch.first = route.localRemaining == route.localCount;
        while (route.localRemaining != 0U && batch.count < capacity) {
            const auto member = route.local[--route.localRemaining];
            LoadLocalRow(packets[batch.count * stride], member);
            if constexpr (HasTopkWeight) {
                batch.positions |= member.k << (batch.count * 8U);
            }
            ++batch.count;
        }
        batch.last = route.localRemaining == 0U;
        if (batch.last) {
            --route.remaining;
        }
    } else {
        while (route.remaining != 0U && batch.count < capacity) {
            const uint32_t slot = route.slots[route.remaining - 1U];
            if (slot == LOCAL_SLOT) {
                if (route.localCount > 1U) {
                    break; // Finish the preceding remote batch before starting a multi-row local partial.
                }
                LoadLocalRow(packets[batch.count * stride], route.local[0]);
                batch.singleton = batch.count;
                batch.positions = route.local[0].k;
            } else {
                const uint16_t count = LoadRemote(packets[batch.count * stride], token, route, capacity - batch.count);
                route.remaining -= count;
                batch.count += count;
                continue;
            }
            --route.remaining;
            ++batch.count;
        }
    }
    packetQue_.EnQue(packets);
    return batch;
}

template <typename XType, bool HasTopkWeight>
template <bool WithSingleton>
__aicore__ inline void MoeEpCombineLocalReduceEpilogue<XType, HasTopkWeight>::AccumulateBatch(
    const Batch& batch, LocalTensor<uint8_t> packets, LocalTensor<uint32_t> weights)
{
    asc_vf_call<AccumulatePartials<XType, HasTopkWeight, WithSingleton>>(
        reinterpret_cast<__ubuf__ float*>(accBuf_.Get<float>().GetPhyAddr()),
        reinterpret_cast<__ubuf__ uint8_t*>(packets.GetPhyAddr()),
        reinterpret_cast<__ubuf__ uint32_t*>(weights.GetPhyAddr()), tilingData_->packetBufferBytes, batch.count,
        tilingData_->weightOffset, topK_, axisH_, batch.singleton, batch.positions);
}

template <typename XType, bool HasTopkWeight>
template <bool Finish>
__aicore__ inline void MoeEpCombineLocalReduceEpilogue<XType, HasTopkWeight>::AccumulateLocal(
    const Batch& batch, LocalTensor<uint8_t> packets, LocalTensor<uint8_t> result, LocalTensor<uint32_t> weights)
{
    auto partial = reinterpret_cast<__ubuf__ XType*>(result.GetPhyAddr());
    auto input = reinterpret_cast<__ubuf__ uint8_t*>(packets.GetPhyAddr());
    auto seed = batch.first ? reinterpret_cast<__ubuf__ XType*>(input) : partial;
    asc_vf_call<ReduceLocalRows<XType, HasTopkWeight, Finish>>(
        reinterpret_cast<__ubuf__ float*>(accBuf_.Get<float>().GetPhyAddr()), partial, seed, input,
        reinterpret_cast<__ubuf__ uint32_t*>(weights.GetPhyAddr()), tilingData_->packetBufferBytes,
        static_cast<uint16_t>(batch.first), batch.count, tilingData_->weightOffset, batch.positions, axisH_);
}

template <typename XType, bool HasTopkWeight>
__aicore__ inline void MoeEpCombineLocalReduceEpilogue<XType, HasTopkWeight>::Accumulate(const Batch& batch,
                                                                                         LocalTensor<uint8_t> result,
                                                                                         LocalTensor<uint32_t> weights)
{
    auto packets = packetQue_.DeQue<uint8_t>();
    if (!batch.reduceLocal) {
        if (HasTopkWeight && batch.singleton < batch.count) {
            AccumulateBatch<true>(batch, packets, weights);
        } else {
            AccumulateBatch<false>(batch, packets, weights);
        }
    } else if (batch.last) {
        AccumulateLocal<true>(batch, packets, result, weights);
    } else {
        AccumulateLocal<false>(batch, packets, result, weights);
    }
    packetQue_.FreeTensor(packets);
}

template <typename XType, bool HasTopkWeight>
__aicore__ inline void MoeEpCombineLocalReduceEpilogue<XType, HasTopkWeight>::ReduceTile(uint32_t first, uint32_t rows,
                                                                                         LocalTensor<int32_t> ids,
                                                                                         LocalTensor<int32_t> indices)
{
    Route route;
    CollectSlots(route, ids, indices);
    Batch current = LoadPackets(first, route);
    auto acc = accBuf_.Get<float>();
    for (uint32_t row = 0U; row < rows; ++row) {
        const uint32_t token = first + row;
        auto result = resultQue_.AllocTensor<uint8_t>();
        Duplicate(acc, 0.0F, axisH_);
        auto weights = result.ReinterpretCast<uint32_t>();
        if constexpr (HasTopkWeight) {
            weights = weights[tilingData_->weightOffset / sizeof(uint32_t)];
            Duplicate(weights, 0U, topK_);
        }
        // Order Duplicate before the first VF, or before Cast when this token has no packets.
        PipeBarrier<PIPE_V>();
        while (route.remaining != 0U) {
            const Batch next = LoadPackets(token, route);
            Accumulate(current, result, weights);
            current = next;
        }
        // The final batch is self-contained. Reuse the route for the next token within this tile.
        Batch next;
        if (row + 1U < rows) {
            const uint32_t offset = (row + 1U) * topK_;
            CollectSlots(route, ids[offset], indices[offset]);
            next = LoadPackets(token + 1U, route);
        }
        // An empty token has no queue entry. Its successor may already be at the head.
        if (current.count != 0U) {
            Accumulate(current, result, weights);
        }
        Cast(result.ReinterpretCast<XType>(), acc, RoundMode::CAST_RINT, axisH_);
        resultQue_.EnQue(result);
        StoreResult(token);
        current = next;
    }
}

template <typename XType, bool HasTopkWeight>
__aicore__ inline void MoeEpCombineLocalReduceEpilogue<XType, HasTopkWeight>::StoreResult(uint32_t token)
{
    auto result = resultQue_.DeQue<uint8_t>();
    DataCopyPad(combinedX_[static_cast<uint64_t>(token) * axisH_], result.ReinterpretCast<XType>(),
                DataCopyExtParams{1U, tokenBytes_, 0U, 0U, 0U});
    if constexpr (HasTopkWeight) {
        auto weights = result.ReinterpretCast<uint32_t>()[tilingData_->weightOffset / sizeof(uint32_t)];
        DataCopyExtParams copy{1U, static_cast<uint32_t>(topK_ * sizeof(uint32_t)), 0U, 0U, 0U};
        DataCopyPad(combinedWeights_[static_cast<uint64_t>(token) * topK_], weights, copy);
    }
    resultQue_.FreeTensor(result);
}

template <typename XType, bool HasTopkWeight>
__aicore__ inline void MoeEpCombineLocalReduceEpilogue<XType, HasTopkWeight>::Process()
{
    completion_.WaitForCompletion<false>();
    if (tPerCore_ > 0U) {
        ReduceTokens();
        completion_.RecordOutputDone();
    }
    completion_.DrainChannels<Mc2Aclnn::MoeCommContext>();
}

} // namespace MoeEpCombineEpilogueImpl
#endif
#endif // MOE_EP_COMBINE_EPILOGUE_LOCAL_REDUCE_H
