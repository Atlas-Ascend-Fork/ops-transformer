/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MOE_DISTRIBUTE_DISPATCH_V2_A5_URMA_H
#define MOE_DISTRIBUTE_DISPATCH_V2_A5_URMA_H

#include "adv_api/hcomm/hcomm.h"
#include "adv_api/reduce/sum.h"
#include "kernel_tiling/kernel_tiling.h"
#include "utils/std/algorithm.h"
#include "../../../common/op_kernel/mc2_kernel_context.h"
#include "../moe_distribute_dispatch_v2_common.h"
#include "moe_distribute_dispatch_v2_a5_urma_route.h"
#include "../moe_distribute_dispatch_v2_quant.h"
#include "../moe_distribute_dispatch_v2_tiling.h"
#include "../moe_distribute_elastic.h"

#ifndef FLOAT_OVERFLOW_MODE_CTRL
#define FLOAT_OVERFLOW_MODE_CTRL 60
#endif

namespace MoeDistributeDispatchV2A5UrmaImpl {
using namespace Mc2Kernel;
using namespace AscendC;
using namespace MoeDistributeV2Base;

// 峰值留在向量流水内。先算量化倍率，再把它的倒数写入行尾。
template <typename T>
__simd_vf__ __aicore__ inline void QuantizeToken(__ubuf__ float* values, __ubuf__ float* peak, __ubuf__ T* output,
                                                 uint32_t h, float maxValue)
{
    static constexpr Reg::CastTrait round = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                             RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait toHalf = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                              RoundMode::CAST_ROUND};
    static constexpr Reg::CastTrait trunc = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                             RoundMode::CAST_TRUNC};
    constexpr static Reg::DivSpecificMode divMode = {Reg::MaskMergeMode::ZEROING, true};
    Reg::RegTensor<float> x, factor, limit, inverse;
    Reg::RegTensor<T> y;
    auto all = Reg::CreateMask<float>();
    Reg::LoadAlign(x, peak);
    Reg::Duplicate(x, x, all);
    Reg::Duplicate(limit, maxValue);
    Reg::Div<float, &divMode>(factor, limit, x, all);
    Reg::Duplicate(limit, 1.0f);
    Reg::Div<float, &divMode>(inverse, limit, factor, all);
    auto scale = reinterpret_cast<__ubuf__ float*>(output + (h + UB_ALIGN - 1) / UB_ALIGN * UB_ALIGN);
    Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(scale, inverse, all);
    constexpr uint32_t lanes = 64;
    uint32_t left = h;
    for (uint32_t i = 0; i < h; i += lanes) {
        auto valid = Reg::UpdateMask<float>(left);
        Reg::LoadAlign(x, values + i);
        Reg::Mul(x, x, factor, valid);
        if constexpr (Std::IsSame<T, int8_t>::value) {
            Reg::RegTensor<int16_t> rounded;
            Reg::RegTensor<half> tmp;
            Reg::Cast<int16_t, float, round>(rounded, x, valid);
            Reg::Cast<half, int16_t, toHalf>(tmp, rounded, valid);
            Reg::Cast<T, half, trunc>(y, tmp, valid);
            Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK4_B32>(output + i, y, valid);
        } else if constexpr (Std::IsSame<T, fp8_e4m3fn_t>::value || Std::IsSame<T, fp8_e5m2_t>::value) {
            // AOT also instantiates HiFloat8, which cannot use per-token CAST_RINT.
            Reg::Cast<T, float, round>(y, x, valid);
            Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK4_B32>(output + i, y, valid);
        }
    }
}

template <bool StrongOrder, bool Completion>
constexpr AscendC::UrmaWqeEntry DISPATCH_WQE_CFG = {
    .odr = StrongOrder ? 6U : 5U, .fence = 0, .se = 0, .cqe = Completion, .inlineEn = 0};
constexpr uint32_t ROUTE_TILE = 256;
constexpr uint32_t PREFIX_TILE = 256;
constexpr uint32_t CACHE_LINE_BYTES = 64;
constexpr uint64_t TRIPLET_BYTES = 3 * sizeof(int32_t);
// 首个 1 MiB 的状态区中，768 KiB + 24 存放操作计数，896 KiB 起为 Combine 轮次和握手，960 KiB 起为 Dispatch 序号。
constexpr uint32_t OP_CNT_OFFSET = 768 * 1024 + 24;
constexpr uint32_t NO_INDEX = 0xFFFFFFFFU;
constexpr uint32_t ROWS_UNKNOWN = 0xFFFFFFFFU;

constexpr uint32_t SEND_STATE_BYTES = UB_ALIGN;
constexpr uint32_t SEND_BATCH_ID = 0;
constexpr uint32_t PACKED_BATCH_MARK = 1;

// 每个 peer 占 40 B。批号和当前专家的行区间按 uint64_t 索引，后四项按 uint32_t 索引。
constexpr uint32_t COMM_READ_BATCH = 0;
constexpr uint32_t COMM_SEND_BATCH = 1;
constexpr uint32_t COMM_READ_RANGE = 2;
constexpr uint32_t COMM_LOCAL_EXPERT = 6;
constexpr uint32_t COMM_RECV_REMAINING = 7;
constexpr uint32_t COMM_SEND_REMAINING = 8;
constexpr uint32_t COMM_SQ_USED = 9;
constexpr uint32_t COMM_STATE_BYTES = 40;
constexpr uint32_t ROUTE_SCRATCH_BYTES = COUNT_LANES * sizeof(int32_t);
constexpr uint32_t ROUTE_BYTES = sizeof(int32_t) + sizeof(int8_t);
constexpr uint32_t PREP_METADATA_BYTES = 16 * 1024;
constexpr uint32_t FIXED_METADATA_BYTES = UB_ALIGN + 3 * ROUTE_TILE * sizeof(int32_t) + ROUTE_SCRATCH_BYTES +
                                          ROUTE_TILE * UB_ALIGN + EXPERT_HISTO_BIN_NUM * sizeof(uint16_t) + UB_ALIGN;
constexpr uint32_t TRIPLET_TILE = (PREP_METADATA_BYTES - FIXED_METADATA_BYTES) / (UB_ALIGN * COUNT_LANES) * COUNT_LANES;

constexpr uint32_t STATE_SCRATCH_BYTES = 4096;
constexpr uint32_t STATE_COMPACT_BYTES = 16;
constexpr uint32_t DATA_BATCH_BYTES = 4096;
constexpr uint32_t MAX_HCOMM_BYTES = 256U * 1024U * 1024U;
constexpr uint32_t BATCH_CAPACITY = DATA_BATCH_BYTES / 64;
constexpr uint32_t COUNT_WQEBB = 2;

using HcommBatchHandle = AscendC::BatchHandle<ChannelHandle>;

#define A5UrmaParams typename XType, typename ExpandXOutType, int32_t QuantMode, bool IsSmoothScaleExist
#define A5UrmaArgs XType, ExpandXOutType, QuantMode, IsSmoothScaleExist

template <typename T = int32_t, typename U>
__aicore__ inline __ubuf__ T* GetUbAddr(LocalTensor<U> tensor)
{
    return reinterpret_cast<__ubuf__ T*>(tensor.GetPhyAddr());
}

__aicore__ inline uint32_t GetPeerIndex(uint32_t peer, uint32_t owner)
{
    return peer - static_cast<uint32_t>(peer > owner);
}

template <typename T, bool Compact = false>
__aicore__ inline void LoadRows(LocalTensor<T> dst, GM_ADDR src, const DataCopyExtParams& params,
                                const DataCopyPadExtParams<T>& pad = {false, 0, 0, 0})
{
    GlobalTensor<T> global;
    global.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(src));
    constexpr auto mode = Compact ? PaddingMode::Compact : PaddingMode::Normal;
    DataCopyPad<T, mode>(dst, global, params, pad);
}

template <typename T>
__aicore__ inline void LoadBytes(LocalTensor<T> dst, GM_ADDR src, uint32_t bytes)
{
    LoadRows(dst, src, DataCopyExtParams{1, bytes, 0, 0, 0});
}

template <typename T>
__aicore__ inline void StoreRows(GM_ADDR dst, LocalTensor<T> src, const DataCopyExtParams& params)
{
    GlobalTensor<T> global;
    global.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dst));
    DataCopyPad(global, src, params);
}

template <typename T>
__aicore__ inline void StoreBytes(GM_ADDR dst, LocalTensor<T> src, uint32_t bytes)
{
    StoreRows(dst, src, DataCopyExtParams{1, bytes, 0, 0, 0});
}

__aicore__ inline uint32_t ReadCount(GM_ADDR addr)
{
    GlobalTensor<int32_t> count;
    count.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(addr));
    DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(count);
    return count.GetValue(0);
}

template <typename T, CMPMODE CompareMode>
__aicore__ inline uint32_t SelectRows(__ubuf__ T* input, uint32_t rows, T limit, LocalTensor<int32_t> selected)
{
    SelectEntries<T, CompareMode>(input, GetUbAddr(selected), rows, limit);
    SyncFunc<HardEvent::V_S>();
    return Reg::GetSpr<AscendC::SpecialPurposeReg::AR>() / sizeof(int32_t);
}

// 在寄存器里转为 FP32 并求峰值，量化写回仍使用带符号的值。
constexpr Reg::CastTrait DISPATCH_CAST_FP32 = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                               RoundMode::UNKNOWN};
template <bool Smooth, typename T>
__simd_vf__ __aicore__ inline void GetTokenMax(__ubuf__ T* input, __ubuf__ float* values, __ubuf__ float* scale,
                                               __ubuf__ float* result, uint32_t h)
{
    Reg::RegTensor<T> in;
    Reg::RegTensor<float> x, weight, peak;
    auto all = Reg::CreateMask<float>();
    Reg::Duplicate(peak, 0.0f, all);
    for (uint32_t i = 0; i < h; i += COUNT_LANES) {
        uint32_t left = h - i;
        auto valid = Reg::UpdateMask<float>(left);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(in, input + i);
        Reg::Cast<float, T, DISPATCH_CAST_FP32>(x, in, valid);
        if constexpr (Smooth) {
            Reg::LoadAlign(weight, scale + i);
            Reg::Mul(x, x, weight, valid);
        }
        Reg::StoreAlign(values + i, x, valid);
        Reg::Abs(x, x, valid);
        Reg::Max(peak, peak, x, all);
    }
    Reg::ReduceMax(x, peak, all);
    Reg::StoreAlign(result, x, all);
}

// 批号从 1 起算，尚未使用的 peer 在窗口中为 0。
template <bool Receive>
__simd_vf__ __aicore__ inline void InitBatchIds(__ubuf__ int32_t* ids, __ubuf__ int32_t* state, uint32_t peers,
                                                uint32_t stride, bool first)
{
    Reg::RegTensor<int32_t> lane, low, high, bits, one, unknown;
    Reg::MaskReg empty;
    auto all = Reg::CreateMask<int32_t>();
    Reg::Duplicate(one, 1, all);
    Reg::Duplicate(unknown, -1, all);
    uint32_t remaining = peers;
    for (uint32_t base = 0; base < peers; base += COUNT_LANES) {
        auto valid = Reg::UpdateMask<int32_t>(remaining);
        if (first) {
            Reg::Duplicate(low, 1, all);
            Reg::Duplicate(high, 0, all);
        } else {
            Reg::LoadAlign<int32_t, Reg::LoadDist::DIST_DINTLV_B32>(low, high, ids + 2 * base);
            Reg::Or(bits, low, high, valid);
            Reg::CompareScalar<int32_t, CMPMODE::EQ>(empty, bits, 0, valid);
            Reg::Select(low, one, low, empty);
        }
        Reg::Arange(lane, static_cast<int32_t>(base));
        auto& offsets = reinterpret_cast<Reg::RegTensor<uint32_t>&>(lane);
        Reg::Muls(offsets, offsets, stride, valid);
        Reg::Scatter(state, low, offsets, valid);
        Reg::Scatter(state + 1, high, offsets, valid);
        if constexpr (Receive) {
            Reg::Scatter(state + COMM_RECV_REMAINING, unknown, offsets, valid);
            Reg::Scatter(state + COMM_SEND_REMAINING, unknown, offsets, valid);
        }
    }
}

__simd_vf__ __aicore__ inline void CompareNotifies(__ubuf__ uint32_t* flags, __ubuf__ int32_t* result, uint32_t entries)
{
    Reg::RegTensor<int32_t> zero, one, matches, sum;
    Reg::RegTensor<uint32_t> offsets, notified;
    auto valid = Reg::UpdateMask<int32_t>(entries);
    auto all = Reg::CreateMask<int32_t>();
    Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(offsets), 0);
    Reg::Muls(offsets, offsets, UB_ALIGN / sizeof(int32_t), valid);
    Reg::Gather(notified, flags, offsets, valid);
    Reg::MaskReg match;
    Reg::CompareScalar<uint32_t, CMPMODE::EQ>(match, notified, 1U, valid);
    Reg::Duplicate(zero, 0, all);
    Reg::Duplicate(one, 1, all);
    Reg::Select(matches, one, zero, match);
    auto first = Reg::CreateMask<int32_t, Reg::MaskPattern::VL1>();
    Reg::Reduce<Reg::ReduceType::SUM>(sum, matches, valid);
    Reg::StoreAlign(result, sum, first);
    Reg::StoreAlign(result + UB_ALIGN / sizeof(int32_t), matches, valid);
}

template <A5UrmaParams>
class MoeDistributeDispatchV2A5Urma {
public:
    static constexpr bool PACKED_X = Std::IsSame<XType, fp4x2_e2m1_t>::value || Std::IsSame<XType, fp4x2_e1m2_t>::value;
    static constexpr bool PACKED_EXPAND =
        Std::IsSame<ExpandXOutType, fp4x2_e2m1_t>::value || Std::IsSame<ExpandXOutType, fp4x2_e1m2_t>::value;
    static constexpr bool ENCODE = QuantMode != UNQUANT || !Std::IsSame<XType, ExpandXOutType>::value;
    static constexpr bool GROUP_QUANT =
        QuantMode == PERGROUP_DYNAMIC_QUANT || QuantMode == MX_QUANT || QuantMode == MX_QUANT_CLIP;
    using XInType = typename std::conditional<PACKED_X, uint8_t, XType>::type;
    using XOutType = typename std::conditional<PACKED_EXPAND, uint8_t, ExpandXOutType>::type;

    __aicore__ inline void Init(GM_ADDR mc2Context, GM_ADDR x, GM_ADDR expertIds, GM_ADDR scales, GM_ADDR xActiveMask,
                                GM_ADDR expertScales, GM_ADDR elasticInfo, GM_ADDR performanceInfo, GM_ADDR expandXOut,
                                GM_ADDR dynamicScalesOut, GM_ADDR expandIdxOut, GM_ADDR expandScalesOut,
                                GM_ADDR expertTokenNumsOut, GM_ADDR sendCountsOut, GM_ADDR workspaceGM, TPipe* pipe,
                                const MoeDistributeDispatchV2TilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void InitElasticInfo(GM_ADDR elasticInfo);
    __aicore__ inline void InitCountState(bool isPackCore);
    __aicore__ inline void CalExpertCnt();
    __aicore__ inline void CalExpertCntPrefix();
    __aicore__ inline void LoadExpertTile(uint32_t begin, uint32_t rows, LocalTensor<uint8_t> ids,
                                          LocalTensor<uint8_t> mask);
    __aicore__ inline uint32_t CalValidSharedRows(uint32_t begin, uint32_t rows);
    __aicore__ inline void CalCumSum();
    __aicore__ inline void LoadCountTile(uint32_t expertBegin, uint32_t experts, uint32_t rankBegin, uint32_t ranks);
    __aicore__ inline void CopyRemoteCountRows(LocalTensor<int32_t> dst, uint32_t rank, uint32_t ranks,
                                               uint32_t expertBegin, uint32_t experts);
    template <bool Receive = false>
    __aicore__ inline void LoadBatchIds(uint32_t peers, bool isComm, uint32_t batchOffset);
    __aicore__ inline void InitCommState(uint32_t peers);
    __aicore__ inline void RunCommunication(uint32_t peers);
    __aicore__ inline void ProcessPeerBatches(uint32_t peers);
    __aicore__ inline void BindPeer(HcommBatchHandle& batch, uint32_t index, uint32_t& boundIndex,
                                    uint64_t nextReadBatch);
    __aicore__ inline bool TrySendExpertCnt(uint32_t rank);
    __aicore__ inline void WaitForCounts();
    __aicore__ inline void RecordRankCommDuration(uint32_t rank, uint64_t startCycle);
    __aicore__ inline bool TryPackSerialSlot(uint32_t peer);
    __aicore__ inline uint32_t CheckBatchFlags(uint32_t peer);
    __aicore__ inline uint32_t LoadRecvCntPrefix(uint32_t peer);
    __aicore__ inline void SendReady(HcommBatchHandle& batch, uint32_t peer);
    __aicore__ inline void ReadReadyBatches(HcommBatchHandle& batch, uint32_t peer, uint32_t checkCount);
    template <bool Tokens>
    __aicore__ inline void QueueSlotPayload(HcommBatchHandle& batch, uint32_t peer, uint32_t slotRows);
    template <bool Consumed = false>
    __aicore__ inline void WriteSignal(HcommBatchHandle& batch, GM_ADDR dst, GM_ADDR source);
    template <bool Control = false>
    __aicore__ inline void QueueRead(HcommBatchHandle& batch, GM_ADDR dst, GM_ADDR src, uint64_t bytes,
                                     bool submit = false);
    __aicore__ inline void CommitBatch(HcommBatchHandle& batch, uint32_t wqebb);
    __aicore__ inline bool NeedsSqDrain(uint32_t pending) const;
    __aicore__ inline void EnsureQueueRoom(HcommBatchHandle& batch);
    __aicore__ inline void InitSendState();
    __aicore__ inline uint32_t InitTokenBuffers();
    __aicore__ inline void InitEncodedPipe();
    __aicore__ inline void PrepareTokenSend();
    __aicore__ inline void PrepareRankTokens();
    __aicore__ inline bool TryFillSendSlots(uint32_t batchRow, uint64_t startRow, uint64_t endRow);
    __aicore__ inline void SetTokenDst(GM_ADDR slotData, uint64_t rowOffset);
    __aicore__ inline void CopyTokenRange(uint32_t rank, uint32_t first, uint32_t end, uint32_t batchStartRow);
    __aicore__ inline void CopyExpertTokens(uint32_t col, uint32_t expert, uint32_t first, uint32_t end);
    __aicore__ inline void CopyCoreTokens(uint32_t col, uint32_t begin, uint32_t stop, uint32_t skipRows, uint32_t end);
    __aicore__ inline uint32_t SelectExpertRows(uint32_t begin, uint32_t rows, uint32_t expertCol,
                                                LocalTensor<int32_t> selected);
    __aicore__ inline LocalTensor<uint8_t> LoadInputRow(uint32_t tokenIndex);
    __aicore__ inline void EncodeToken(LocalTensor<uint8_t> output, LocalTensor<uint8_t> input, uint32_t expert,
                                       uint32_t id);
    __aicore__ inline LocalTensor<uint8_t> PrepareToken(uint32_t tokenIndex, uint32_t expert);
    __aicore__ inline void CopyToken(uint64_t row, uint32_t tokenIndex, uint32_t topkId, uint32_t quantExpert);
    __aicore__ inline void CopyOutExpandIdx();
    __aicore__ inline uint64_t ReadStateValue(GM_ADDR addr);
    __aicore__ inline void WriteStateValue(GM_ADDR addr, uint64_t value);
    __aicore__ inline HcommBatchHandle MakeBatch(uint32_t peer);
    __aicore__ inline bool IsChannelDone() const;
    __aicore__ inline GM_ADDR GetSlotAddr(uint32_t peer, uint32_t owner, uint64_t batchId, bool data = false) const;
    __aicore__ inline GM_ADDR GetCountBufferAddr(GM_ADDR window, bool notify = false) const;
    __aicore__ inline uint64_t GetPeerRow(uint32_t peer) const;

    __aicore__ inline bool IsSerial() const
    {
        return info_->aivNum == 1 && info_->epWorldSize > 1;
    }

    __aicore__ inline LocalTensor<uint8_t> GetBatchScratch()
    {
        return IsSerial() ? serialBatchBuf_.Get<uint8_t>() : maskBuf_.Get<uint8_t>()[STATE_SCRATCH_BYTES];
    }

    __aicore__ inline LocalTensor<uint64_t> GetRecvPairs()
    {
        // 单核仍需使用发送侧专家前缀，接收前缀不能覆盖它。
        return rowBuf_.Get<uint64_t>()[IsSerial() ? layout_->countTableRowBytes / sizeof(uint64_t) : 0];
    }

    __aicore__ inline uint32_t GetCoreStartToken(uint32_t core) const
    {
        return Std::min<uint64_t>(static_cast<uint64_t>(core) * info_->bs / info_->aivNum, validBs_);
    }

    __aicore__ inline uint32_t GetTileRows(uint32_t begin, uint32_t end) const
    {
        const uint32_t limit = info_->isExpertMask ? COUNT_LANES : ROUTE_TILE;
        return Std::min(end - begin, Std::min(ROUTE_TILE / info_->k, limit));
    }

    __aicore__ inline uint32_t GetCommRankId(uint32_t index) const
    {
        const uint32_t offset = aivId_ + index * layout_->commAivNum;
        return offset + static_cast<uint32_t>(offset >= epRankId_);
    }

    __aicore__ inline LocalTensor<uint64_t> GetCommState(uint32_t index)
    {
        return stateBuf_.Get<uint64_t>()[index * COMM_STATE_BYTES / sizeof(uint64_t)];
    }

    __aicore__ inline LocalTensor<uint64_t> GetSendState(uint32_t rank)
    {
        return stateBuf_.Get<uint64_t>()[GetPeerIndex(rank, epRankId_) * SEND_STATE_BYTES / sizeof(uint64_t)];
    }

    __aicore__ inline uint32_t GetExpertCntPrefix(uint32_t column)
    {
        return rowBuf_.Get<uint32_t>().GetValue(2 * column + 1);
    }

    __aicore__ inline uint32_t GetRankTokenNum(uint32_t rank)
    {
        return GetExpertCntPrefix(GetExpertStartId(rank) + GetExpertNum(rank) - 1);
    }

    __aicore__ inline uint32_t GetRemoteBatchRows(uint32_t rank, uint64_t batchStartRow)
    {
        const uint32_t total = rank == epRankId_ ? 0 : GetRankTokenNum(rank);
        return total > batchStartRow ? Std::min<uint64_t>(total - batchStartRow, layout_->tokenNumPerSlot) : 0;
    }

    __aicore__ inline uint32_t GetPhysicalRankId(uint32_t logicalRank) const
    {
        const uint32_t offset = ELASTIC_INFO_OFFSET + info_->epWorldSize;
        return isScalingDownFlag_ ? elasticInfoTensor_.GetValue(offset + logicalRank) : logicalRank;
    }

    __aicore__ inline GM_ADDR GetWindAddrByRankId(uint32_t logicalRank) const
    {
        return reinterpret_cast<GM_ADDR>(context_->epHcclBuffer_[GetPhysicalRankId(logicalRank)]);
    }

    __aicore__ inline uint32_t GetExpertStartId(uint32_t rank) const
    {
        const uint32_t shared = sharedExpertRankNum_;
        return rank < shared ? rank : shared + (rank - shared) * moeExpertNumPerRank_;
    }

    __aicore__ inline uint32_t GetExpertNum(uint32_t rank) const
    {
        return rank < sharedExpertRankNum_ ? 1 : moeExpertNumPerRank_;
    }

    __aicore__ inline uint32_t GetSlotIndex(uint64_t batchId) const
    {
        return static_cast<uint32_t>((batchId - 1) % layout_->ringDepth);
    }

    __aicore__ inline GM_ADDR GetBatchIdAddr(uint32_t rank, bool receive) const
    {
        const uint32_t rankOffset = receive ? info_->epWorldSize - 1 : 0;
        const uint32_t peer = GetPeerIndex(GetPhysicalRankId(rank), info_->epRankId);
        return windowGM_ + layout_->sequenceOffset + (rankOffset + peer) * sizeof(uint64_t);
    }

    __aicore__ inline GM_ADDR GetCumSumFlagAddr() const
    {
        return info_->epWorldSize == 1 ? workspaceGM_ + layout_->pollOffset : windowGM_ + layout_->recvCountFlagOffset;
    }

    __aicore__ inline GM_ADDR GetCountAddr(uint32_t row, uint32_t column) const
    {
        return workspaceGM_ + row * layout_->countTableRowBytes + column * sizeof(uint64_t);
    }

    TPipe* tpipe_{nullptr};
    GM_ADDR xGM_{nullptr};
    GM_ADDR expertIdsGM_{nullptr};
    GM_ADDR scalesGM_{nullptr};
    GM_ADDR xActiveMaskGM_{nullptr};
    GM_ADDR expertScalesGM_{nullptr};
    GM_ADDR performanceInfoGM_{nullptr};
    GM_ADDR expandXOutGM_{nullptr};
    GM_ADDR dynamicScalesOutGM_{nullptr};
    GM_ADDR expandIdxOutGM_{nullptr};
    GM_ADDR expandScalesOutGM_{nullptr};
    GM_ADDR expertTokenNumsOutGM_{nullptr};
    GM_ADDR sendCountsOutGM_{nullptr};
    GM_ADDR workspaceGM_{nullptr};
    GM_ADDR windowGM_{nullptr};
    GM_ADDR dstXGM_{nullptr};
    GM_ADDR dstDynamicScalesGM_{nullptr};
    GM_ADDR dstIdxGM_{nullptr};
    GM_ADDR dstExpertScalesGM_{nullptr};

    LocalTensor<int32_t> elasticInfoTensor_;
    TBuf<> statusBuf_;
    TBuf<> expertIdsBuf_;
    TBuf<> routeBuf_;
    TBuf<> selectBuf_;
    TBuf<> zeroBuf_;
    // 通信核在这里存放轮询记录和 SDK 临时数据，准备核用它筛选路由。
    TBuf<> maskBuf_;
    TBuf<> serialBatchBuf_;
    TBuf<> histBuf_;
    TBuf<> rowBuf_;
    TBuf<> prefixBuf_;
    // 通信核按所管 peer 存进度，准备核按目标卡存填槽进度。
    TBuf<> stateBuf_;
    TBuf<> xBuf_;
    TBuf<> encodedBuf_;
    TBuf<> expertScalesBuf_;
    TBuf<> floatBuf_;
    TBuf<> smoothBuf_;
    TBuf<> absBuf_;

    TEventID encodedReady0_{};
    TEventID encodedReady1_{};
    TEventID encodedFree0_{};
    TEventID encodedFree1_{};
    TEventID reuseDone_{};
    TEventID rawReady0_{};
    TEventID rawReady1_{};

    uint64_t countBank_{1};
    uint64_t readBatchId_{0};
    uint64_t sendBatchId_{0};
    uint64_t readRange_{0};
    uint64_t expertGroupKey_{UINT64_MAX};
    uint64_t tokenKey0_{UINT64_MAX};
    uint64_t tokenKey1_{UINT64_MAX};

    uint32_t aivId_{0};
    uint32_t validBs_{0};
    uint32_t epRankId_{0};
    uint32_t epWorldSize_{0};
    uint32_t sharedExpertRankNum_{0};
    uint32_t moeExpertNum_{0};
    uint32_t moeExpertNumPerRank_{0};
    uint32_t rankNumPerSharedExpert_{0};
    uint32_t countOffset_{};
    uint32_t lookupRoutes_{};

    uint32_t pendingWqebb_{0};
    uint32_t sqUsed_{0};
    uint32_t localExpertIdx_{0};
    uint32_t recvRemainingRows_{0};
    uint32_t readFirstRows_{0};
    uint32_t sendRemainingRows_{0};

    uint32_t writeRow_{0};
    uint32_t tripletRows_{0};
    uint32_t xRowBytes_{0};
    uint32_t inputBufferBytes_{0};
    uint32_t outputBufferBytes_{0};
    uint32_t ubScaleOffset_{0};
    uint32_t nextTokenBuffer_{0};
    uint32_t inputTileRows_{0};
    uint32_t rawRow_{0};
    uint32_t encodedBufferId_{0};
    uint32_t reusedBufferMask_{0};

    bool firstUse_{true};
    bool isScalingDownFlag_{false};
    bool needEncode_{false};

    const MoeDistributeDispatchV2Info* info_{nullptr};
    const MoeDistributeA5UrmaTiling* layout_{nullptr};
    __gm__ Mc2Aclnn::Mc2MoeContext* context_{nullptr};
    MoeDistributeElastic elastic_;
    Hcomm<COMM_PROTOCOL_UB_CTP> hcomm_;
    MoeDistributeDispatchV2Quant<XInType, ExpandXOutType, XOutType, QuantMode, IsSmoothScaleExist> quantInst_;
};

template <A5UrmaParams>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::Init(
    GM_ADDR mc2Context, GM_ADDR x, GM_ADDR expertIds, GM_ADDR scales, GM_ADDR xActiveMask, GM_ADDR expertScales,
    GM_ADDR elasticInfo, GM_ADDR performanceInfo, GM_ADDR expandXOut, GM_ADDR dynamicScalesOut, GM_ADDR expandIdxOut,
    GM_ADDR expandScalesOut, GM_ADDR expertTokenNumsOut, GM_ADDR sendCountsOut, GM_ADDR workspaceGM, TPipe* pipe,
    const MoeDistributeDispatchV2TilingData* tilingData)
{
    AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
    tpipe_ = pipe;
    info_ = &tilingData->moeDistributeDispatchV2Info;
    layout_ = &info_->a5Urma;
    context_ = reinterpret_cast<__gm__ Mc2Aclnn::Mc2MoeContext*>(mc2Context);
    workspaceGM_ = GetUserWorkspace(workspaceGM);
    xGM_ = x;
    expertIdsGM_ = expertIds;
    scalesGM_ = scales;
    xActiveMaskGM_ = xActiveMask;
    expertScalesGM_ = expertScales;
    performanceInfoGM_ = performanceInfo;
    expandXOutGM_ = expandXOut;
    dynamicScalesOutGM_ = dynamicScalesOut;
    expandIdxOutGM_ = expandIdxOut;
    expandScalesOutGM_ = expandScalesOut;
    expertTokenNumsOutGM_ = expertTokenNumsOut;
    sendCountsOutGM_ = sendCountsOut;
    aivId_ = GetBlockIdx();
    epWorldSize_ = info_->epWorldSize;
    epRankId_ = info_->epRankId;
    sharedExpertRankNum_ = info_->sharedExpertRankNum;
    moeExpertNum_ = info_->moeExpertNum;
    windowGM_ = reinterpret_cast<GM_ADDR>(context_->epHcclBuffer_[info_->epRankId]);
    tpipe_->InitBuffer(statusBuf_, UB_ALIGN);
    InitElasticInfo(elasticInfo);
#if defined(ASCENDC_OOM) && ASCENDC_OOM == 1
    if (epRankId_ < epWorldSize_) {
        OOMCheckAddrRange<uint8_t>(windowGM_, info_->totalWinSizeEp);
    }
#endif
}

template <A5UrmaParams>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::InitElasticInfo(GM_ADDR elasticInfo)
{
    if (info_->hasElasticInfo) {
        GlobalTensor<int32_t> elasticInfoGm;
        elasticInfoGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(elasticInfo));
        elastic_.SetElasticInitParams(tpipe_, elasticInfoGm);
        elastic_.InitElasticInfoTensor(info_->epWorldSize, elasticInfoTensor_);
        if (elasticInfoTensor_.GetValue(0) != 0) {
            epWorldSize_ = elasticInfoTensor_.GetValue(EP_WORLD_SIZE_IDX);
            epRankId_ = elasticInfoTensor_.GetValue(ELASTIC_INFO_OFFSET + info_->epRankId);
            sharedExpertRankNum_ = elasticInfoTensor_.GetValue(SHARE_RANK_NUM_IDX);
            moeExpertNum_ = elasticInfoTensor_.GetValue(MOE_NUM_IDX);
            isScalingDownFlag_ = true;
        }
    }
    moeExpertNumPerRank_ = moeExpertNum_ / (epWorldSize_ - sharedExpertRankNum_);
    rankNumPerSharedExpert_ = sharedExpertRankNum_ == 0 ? 1 : sharedExpertRankNum_ / info_->sharedExpertNum;
}

template <A5UrmaParams>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::InitCountState(bool isPackCore)
{
    tpipe_->InitBuffer(expertIdsBuf_, ROUTE_TILE * sizeof(int32_t));
    tpipe_->InitBuffer(routeBuf_, ROUTE_SCRATCH_BYTES);
    tpipe_->InitBuffer(selectBuf_, ROUTE_TILE * sizeof(int32_t));
    tpipe_->InitBuffer(zeroBuf_, ROUTE_TILE * sizeof(int32_t));
    const uint32_t maskBytes = ROUTE_TILE * UB_ALIGN + (isPackCore ? InitTokenBuffers() : 0);
    countOffset_ = maskBytes - COUNT_LANES * UB_ALIGN;
    // maskBuf_ 前段依次放置一个向量的间隔、专家号和掩码，countOffset_ 起保留计数表。
    // 筛选下标从头部覆盖已读专家号，lookupRoutes_ 为尾部掩码读取留出对齐空间。
    constexpr uint32_t padding = ROUTE_SCRATCH_BYTES + COUNT_LANES * (sizeof(int32_t) - sizeof(int8_t));
    lookupRoutes_ = (countOffset_ - padding) / (ROUTE_BYTES * COUNT_LANES) * COUNT_LANES;
    tpipe_->InitBuffer(maskBuf_, maskBytes);
    tpipe_->InitBuffer(histBuf_, EXPERT_HISTO_BIN_NUM * sizeof(uint16_t));
    if (IsSerial()) {
        tpipe_->InitBuffer(serialBatchBuf_, DATA_BATCH_BYTES);
    }
    tpipe_->InitBuffer(rowBuf_, layout_->countTableRowBytes * (IsSerial() ? 2 : 1));
    tpipe_->InitBuffer(prefixBuf_, TRIPLET_TILE * UB_ALIGN);

    // 有 token mask 时，按有效 token 数划分统计区间。
    validBs_ = info_->bs;
    if (info_->isTokenMask) {
        auto tokenMask = maskBuf_.Get<uint8_t>();
        validBs_ = 0;
        for (uint32_t begin = 0; begin < info_->bs;) {
            const uint32_t rows = Std::min(info_->bs - begin, ROUTE_TILE);
            LoadBytes(tokenMask, xActiveMaskGM_ + begin, rows);
            SyncFunc<HardEvent::MTE2_V>();
            validBs_ += SelectRows<int8_t, CMPMODE::EQ>(GetUbAddr<int8_t>(tokenMask), rows, int8_t{1},
                                                        selectBuf_.Get<int32_t>());
            begin += rows;
        }
    }
}

template <A5UrmaParams>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::CalExpertCnt()
{
    auto row = rowBuf_.Get<int32_t>();
    Duplicate(row, static_cast<int32_t>(0), layout_->countTableRowBytes / sizeof(int32_t));
    SyncFunc<HardEvent::V_S>();
    const uint32_t first = GetCoreStartToken(aivId_);
    auto* counts = GetUbAddr(row) + 2 * sharedExpertRankNum_;
    auto* ids = GetUbAddr(expertIdsBuf_.Get<int32_t>());
    uint32_t activeRows = 0;
    // 倒序统计，让较早的路由位置覆盖较晚的位置。
    for (uint32_t end = GetCoreStartToken(aivId_ + 1); end > first;) {
        const uint32_t rows = GetTileRows(first, end);
        end -= rows;
        activeRows += info_->isExpertMask && sharedExpertRankNum_ != 0 ? CalValidSharedRows(end, rows) : rows;
        LoadExpertTile(end, rows, expertIdsBuf_.Get<uint8_t>(), maskBuf_.Get<uint8_t>());
        const uint64_t offset = static_cast<uint64_t>(end - first) * info_->k;
        CalExpertCntByTile(counts, ids, rows * info_->k, moeExpertNum_,
                           offset < NO_INDEX ? static_cast<uint32_t>(offset) : NO_INDEX);
    }
    SyncFunc<HardEvent::V_S>();
    for (uint32_t sharedRank = epRankId_ % rankNumPerSharedExpert_; sharedRank < sharedExpertRankNum_;
         sharedRank += rankNumPerSharedExpert_) {
        row.SetValue(2 * sharedRank, activeRows);
    }
    SyncFunc<HardEvent::S_MTE3>();
    StoreBytes(GetCountAddr(aivId_, 0), row, layout_->countTableRowBytes);
    SyncFunc<HardEvent::MTE3_S>();
}

template <A5UrmaParams>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::CalExpertCntPrefix()
{
    // 只累加低 32 位计数，高 32 位仍保留各统计核的首个路由位置。
    constexpr uint32_t columnsPerLine = CACHE_LINE_BYTES / sizeof(uint64_t);
    constexpr uint32_t bufferedRows = ROUTE_TILE * UB_ALIGN / CACHE_LINE_BYTES;
    const uint32_t gapBytes = layout_->countTableRowBytes - CACHE_LINE_BYTES;
    auto lines = maskBuf_.Get<int32_t>();
    auto carry = rowBuf_.Get<int32_t>();
    for (uint32_t column = aivId_ * columnsPerLine; column < layout_->aivExpertNum;
         column += info_->aivNum * columnsPerLine) {
        for (uint32_t begin = 0; begin < info_->aivNum;) {
            const uint32_t count = Std::min(info_->aivNum - begin, bufferedRows);
            GM_ADDR addr = GetCountAddr(begin, column);
            SyncFunc<HardEvent::MTE3_MTE2>();
            LoadRows(lines, addr, DataCopyExtParams{static_cast<uint16_t>(count), CACHE_LINE_BYTES, gapBytes, 0, 0});
            SyncFunc<HardEvent::MTE2_V>();
            AccumulateCountLines(GetUbAddr(lines), GetUbAddr(carry), count, begin == 0);
            SyncFunc<HardEvent::V_MTE3>();
            StoreRows(addr, lines, DataCopyExtParams{static_cast<uint16_t>(count), CACHE_LINE_BYTES, 0, gapBytes, 0});
            begin += count;
        }
    }
    SyncFunc<HardEvent::MTE3_S>();
}

template <A5UrmaParams>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::LoadExpertTile(uint32_t begin, uint32_t rows,
                                                                                 LocalTensor<uint8_t> ids,
                                                                                 LocalTensor<uint8_t> mask)
{
    const uint32_t routes = rows * info_->k;
    const uint64_t offset = static_cast<uint64_t>(begin) * info_->k;
    SyncFunc<HardEvent::V_MTE2>();
    LoadBytes(ids, expertIdsGM_ + offset * sizeof(int32_t), routes * sizeof(int32_t));
    if (info_->isExpertMask) {
        LoadBytes(mask, xActiveMaskGM_ + offset, routes);
    }
    SyncFunc<HardEvent::MTE2_V>();
    if (info_->isExpertMask) {
        // 被掩码过滤的专家编号置为 -1，保留原 topk 下标。
        MaskExpertIds(GetUbAddr(ids), GetUbAddr<int8_t>(mask), routes);
    }
}

template <A5UrmaParams>
__aicore__ inline uint32_t MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::CalValidSharedRows(uint32_t begin, uint32_t rows)
{
    auto bytes = maskBuf_.Get<int8_t>();
    auto rowSum = selectBuf_.Get<half>();
    // 等上一块的 MaskExpertIds 读完 maskBuf_，再搬入下一块共享专家掩码。
    SyncFunc<HardEvent::V_MTE2>();
    LoadRows(bytes, xActiveMaskGM_ + static_cast<uint64_t>(begin) * info_->k,
             DataCopyExtParams{static_cast<uint16_t>(rows), info_->k, 0, 0, 0});
    SyncFunc<HardEvent::MTE2_V>();
    auto padded = bytes[64 * UB_ALIGN].template ReinterpretCast<half>();
    Cast(padded, bytes, RoundMode::CAST_NONE, rows * UB_ALIGN);
    Sum(rowSum, padded, SumParams{rows, UB_ALIGN, info_->k});
    // 专家掩码每块最多 64 行，先读完各行的和再复用 selectBuf_。
    return SelectRows<half, CMPMODE::GT>(GetUbAddr<half>(rowSum), rows, static_cast<half>(0),
                                         selectBuf_.Get<int32_t>());
}

template <A5UrmaParams>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::CalCumSum()
{
    if (epWorldSize_ > 1) {
        WaitForCounts();
    }
    const uint32_t expertCount = GetExpertNum(epRankId_);
    const uint32_t ranksPerTile = Std::min(epWorldSize_, PREFIX_TILE);
    const uint32_t expertsPerTile = PREFIX_TILE / ranksPerTile;
    auto rows = maskBuf_.Get<int32_t>();
    auto prefixes = prefixBuf_.Get<int32_t>();
    auto* rowAddr = GetUbAddr(rows);
    auto* prefixAddr = GetUbAddr(prefixes);
    int32_t carry = 0;
    for (uint32_t expert = 0; expert < expertCount;) {
        const uint32_t experts = Std::min(expertCount - expert, expertsPerTile);
        const int32_t beforeExpert = carry;
        for (uint32_t rank = 0; rank < epWorldSize_;) {
            const uint32_t ranks = Std::min(epWorldSize_ - rank, ranksPerTile);
            const uint32_t entries = ranks * experts;
            const bool finalRanks = rank + ranks == epWorldSize_;
            LoadCountTile(expert, experts, rank, ranks);
            BuildCountPrefixes(rowAddr, prefixAddr, ranks, experts, carry);
            if (finalRanks) {
                if (info_->expertTokenNumsType == 0) {
                    BuildExpertCounts<true>(prefixAddr, rowAddr, ranks, experts, beforeExpert);
                } else {
                    BuildExpertCounts<false>(prefixAddr, rowAddr, ranks, experts, beforeExpert);
                }
            }
            SyncFunc<HardEvent::V_MTE3>();
            const uint64_t offset = static_cast<uint64_t>(expert) * epWorldSize_ + rank;
            StoreBytes(sendCountsOutGM_ + offset * sizeof(int32_t), prefixes, entries * sizeof(int32_t));
            if (finalRanks) {
                StoreBytes(expertTokenNumsOutGM_ + expert * sizeof(int64_t), rows, experts * sizeof(int64_t));
            }
            SyncFunc<HardEvent::MTE3_S>();
            carry = prefixes.GetValue(entries - 1);
            rank += ranks;
        }
        expert += experts;
    }
    if (info_->aivNum > 1 || info_->epWorldSize > 1) {
        WriteStateValue(GetCumSumFlagAddr(), countBank_);
    }
}

template <A5UrmaParams>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::LoadCountTile(uint32_t expertBegin, uint32_t experts,
                                                                                uint32_t rankBegin, uint32_t ranks)
{
    const uint32_t rankEnd = rankBegin + ranks;
    const uint32_t rowWords = Align32(experts * sizeof(int32_t)) / sizeof(int32_t);
    auto rows = maskBuf_.Get<int32_t>();
    uint32_t before = rankBegin < epRankId_ ? (rankEnd < epRankId_ ? ranks : epRankId_ - rankBegin) : 0;
    SyncFunc<HardEvent::V_MTE2>();
    CopyRemoteCountRows(rows, rankBegin, before, expertBegin, experts);
    if (rankBegin <= epRankId_ && epRankId_ < rankEnd) {
        LoadRows<int32_t, true>(
            rows[before * rowWords], GetCountAddr(info_->aivNum - 1, GetExpertStartId(epRankId_) + expertBegin),
            DataCopyExtParams{static_cast<uint16_t>(experts), sizeof(int32_t), sizeof(int32_t), 0, 0});
        ++before;
    }
    if (before < ranks) {
        CopyRemoteCountRows(rows[before * rowWords], rankBegin + before, ranks - before, expertBegin, experts);
    }
    SyncFunc<HardEvent::MTE2_V>();
}

template <A5UrmaParams>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::CopyRemoteCountRows(LocalTensor<int32_t> dst,
                                                                                      uint32_t rank, uint32_t ranks,
                                                                                      uint32_t expertBegin,
                                                                                      uint32_t experts)
{
    if (ranks == 0) {
        return;
    }
    const uint32_t bytes = experts * sizeof(int32_t);
    const uint64_t offset = GetPeerIndex(rank, epRankId_) * layout_->countRowBytes + expertBegin * sizeof(int32_t);
    LoadRows(dst, GetCountBufferAddr(windowGM_) + offset,
             DataCopyExtParams{static_cast<uint16_t>(ranks), bytes, layout_->countRowBytes - bytes, 0, 0});
}

template <A5UrmaParams>
template <bool Receive>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::LoadBatchIds(uint32_t peers, bool isComm,
                                                                               uint32_t batchOffset)
{
    // 准备核读全部远端，通信核按分核步长取自己负责的 peer。批号区不含本卡。
    auto ids = maskBuf_.Get<uint64_t>();
    const uint32_t stateBytes = isComm ? COMM_STATE_BYTES : SEND_STATE_BYTES;
    if (!firstUse_ && isScalingDownFlag_) {
        // 缩容后逻辑 rank 不再连续映射到物理窗口，逐个读取对应物理对端的批号。
        SyncFunc<HardEvent::V_S>();
        for (uint32_t i = 0; i < peers; ++i) {
            const uint32_t peer = isComm ? GetCommRankId(i) : i + static_cast<uint32_t>(i >= epRankId_);
            ids.SetValue(i, ReadStateValue(GetBatchIdAddr(peer, Receive)));
        }
        SyncFunc<HardEvent::S_V>();
    } else if (!firstUse_) {
        const uint32_t first = isComm ? GetCommRankId(0) : static_cast<uint32_t>(epRankId_ == 0);
        const uint32_t step = isComm ? layout_->commAivNum : 1;
        SyncFunc<HardEvent::V_MTE2>();
        LoadRows<uint64_t, true>(ids, GetBatchIdAddr(first, Receive),
                                 DataCopyExtParams{static_cast<uint16_t>(peers), sizeof(uint64_t),
                                                   static_cast<uint32_t>((step - 1) * sizeof(uint64_t)), 0, 0});
        SyncFunc<HardEvent::MTE2_V>();
    }
    auto* state = GetUbAddr(stateBuf_.Get<uint64_t>()) + 2 * batchOffset;
    InitBatchIds<Receive>(GetUbAddr(ids), state, peers, stateBytes / sizeof(int32_t), firstUse_);
}

template <A5UrmaParams>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::InitCommState(uint32_t peers)
{
    tpipe_->InitBuffer(stateBuf_, Align32(peers * COMM_STATE_BYTES));
    Duplicate(stateBuf_.Get<uint32_t>(), 0U, peers * COMM_STATE_BYTES / sizeof(uint32_t));
    auto zeros = zeroBuf_.Get<uint32_t>();
    Duplicate(zeros, 0U, layout_->ringDepth * UB_ALIGN / sizeof(uint32_t));
    LoadBatchIds(peers, true, COMM_SEND_BATCH);
    LoadBatchIds<true>(peers, true, COMM_READ_BATCH);

    // 各通信核初始化自己负责的物理槽。单核还需要初始化 consumed。
    SyncFunc<HardEvent::V_MTE3>();
    if (firstUse_) {
        const DataCopyExtParams params{static_cast<uint16_t>(layout_->ringDepth), sizeof(uint64_t), 0,
                                       static_cast<int64_t>(layout_->pollBytes - sizeof(uint64_t)), 0};
        for (uint32_t i = 0; i < peers; ++i) {
            GM_ADDR slot = GetSlotAddr(GetCommRankId(i), epRankId_, 1);
            StoreRows(slot, zeros, params);
            if (IsSerial()) {
                StoreRows(slot + CACHE_LINE_BYTES, zeros, params);
            }
        }
    }
    SyncFunc<HardEvent::MTE3_S>();
}

template <A5UrmaParams>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::RunCommunication(uint32_t peers)
{
    // 同一 peer 的计数、READ 和信号共用一条 SQ。
    Duplicate(GetBatchScratch(), static_cast<uint8_t>(0), DATA_BATCH_BYTES);
    SyncFunc<HardEvent::V_S>();

    // 轮询尚未发出计数的 peer，直到全部发送。
    uint32_t pending = peers;
    while (pending != 0) {
        for (uint32_t i = 0; i < peers; ++i) {
            auto words = GetCommState(i).template ReinterpretCast<uint32_t>();
            if (words.GetValue(COMM_SEND_REMAINING) != ROWS_UNKNOWN) {
                continue;
            }
            sqUsed_ = words.GetValue(COMM_SQ_USED);
            sendRemainingRows_ = 0;
            if (TrySendExpertCnt(GetCommRankId(i))) {
                words.SetValue(COMM_SEND_REMAINING, sendRemainingRows_);
                --pending;
            }
            words.SetValue(COMM_SQ_USED, sqUsed_);
        }
    }
    if (IsSerial()) {
        // 计数全部发出后才能等待入站计数，随后在同一核轮转打包和收取。
        PrepareTokenSend();
    } else {
        ProcessPeerBatches(peers);
    }
}

template <A5UrmaParams>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::ProcessPeerBatches(uint32_t peers)
{
    HcommBatchHandle batch{};
    uint32_t boundIndex = NO_INDEX;
    uint32_t remainingPeers = peers;
    while (remainingPeers != 0) {
        for (uint32_t i = 0; i < peers; ++i) {
            if (boundIndex != i) {
                const uint64_t nextReadBatch = GetCommState(i).GetValue(COMM_READ_BATCH);
                if (nextReadBatch == 0) {
                    continue;
                }
                BindPeer(batch, i, boundIndex, nextReadBatch);
            }
            const uint32_t peer = GetCommRankId(i);
            // 收数据要等本卡输出前缀，发 ready 可以先走。
            if (recvRemainingRows_ == ROWS_UNKNOWN && ReadStateValue(GetCumSumFlagAddr()) == countBank_) {
                recvRemainingRows_ = LoadRecvCntPrefix(peer);
            }

            // 通知 peer 来读本卡数据，再读取 peer 已就绪的 batch。
            const bool canSend = !IsSerial() || TryPackSerialSlot(peer);
            const uint32_t checkCount = CheckBatchFlags(peer);
            if (canSend) {
                SendReady(batch, peer);
            }
            ReadReadyBatches(batch, peer, checkCount);
            if (!IsChannelDone()) {
                continue;
            }
            hcomm_.Drain(batch);
            WriteStateValue(GetBatchIdAddr(peer, true), readBatchId_);
            if (IsSerial()) {
                WriteStateValue(GetBatchIdAddr(peer, false), sendBatchId_);
            }
            GetCommState(i).SetValue(COMM_READ_BATCH, 0);
            boundIndex = NO_INDEX;
            --remainingPeers;
        }
    }
}

template <A5UrmaParams>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::BindPeer(HcommBatchHandle& batch, uint32_t index,
                                                                           uint32_t& boundIndex, uint64_t nextReadBatch)
{
    if (boundIndex != NO_INDEX) {
        // 保存当前 peer 的收发进度。
        auto prevCursor = GetCommState(boundIndex);
        auto prevState = prevCursor.template ReinterpretCast<uint32_t>();
        prevCursor.SetValue(COMM_READ_BATCH, readBatchId_);
        prevCursor.SetValue(COMM_SEND_BATCH, sendBatchId_);
        prevCursor.SetValue(COMM_READ_RANGE, readRange_);
        prevState.SetValue(COMM_LOCAL_EXPERT, localExpertIdx_);
        prevState.SetValue(COMM_RECV_REMAINING, recvRemainingRows_);
        prevState.SetValue(COMM_SEND_REMAINING, sendRemainingRows_);
        prevState.SetValue(COMM_SQ_USED, sqUsed_);
    }

    // 恢复下一个 peer 的批号和读写位置。
    auto cursor = GetCommState(index);
    auto state = cursor.template ReinterpretCast<uint32_t>();
    sendBatchId_ = cursor.GetValue(COMM_SEND_BATCH);
    readRange_ = cursor.GetValue(COMM_READ_RANGE);
    localExpertIdx_ = state.GetValue(COMM_LOCAL_EXPERT);
    recvRemainingRows_ = state.GetValue(COMM_RECV_REMAINING);
    sendRemainingRows_ = state.GetValue(COMM_SEND_REMAINING);
    sqUsed_ = state.GetValue(COMM_SQ_USED);
    readBatchId_ = nextReadBatch;

    // 按需重载接收前缀，切换 batch handle。
    const uint32_t peer = GetCommRankId(index);
    if (recvRemainingRows_ != ROWS_UNKNOWN) {
        LoadRecvCntPrefix(peer);
    }
    batch = MakeBatch(peer);
    boundIndex = index;
}

template <A5UrmaParams>
__aicore__ inline bool MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::TrySendExpertCnt(uint32_t rank)
{
    auto batch = MakeBatch(rank);
    GM_ADDR win = GetWindAddrByRankId(rank);
    // 弹性缩容可能改变通信组，写入前先确认对端已用完上一次计数。
    if (info_->hasElasticInfo && !firstUse_) {
        const uint64_t stride = (layout_->countSendOffset - layout_->pollOffset) / layout_->commAivNum;
        GM_ADDR response = workspaceGM_ + layout_->pollOffset + aivId_ * stride;
        WriteStateValue(response, UINT64_MAX);
        EnsureQueueRoom(batch);
        QueueRead<true>(batch, response, win + layout_->recvCountFlagOffset, sizeof(uint64_t), true);
        uint64_t value;
        do {
            value = ReadStateValue(response);
        } while (value == UINT64_MAX);
        if (value != (countBank_ ^ 1U)) {
            return false;
        }
    }
    constexpr uint32_t countBytes = sizeof(int32_t);
    const uint32_t expertCount = GetExpertNum(rank);
    auto counts = prefixBuf_.Get<int32_t>();
    // 每个对端独占一行，切换对端时无需回读通知来确认发送区能否复用。
    GM_ADDR buffer = workspaceGM_ + layout_->countSendOffset + GetPeerRow(rank) * layout_->countRowBytes;
    for (uint32_t cursor = 0; cursor < expertCount;) {
        const uint32_t count = Std::min(expertCount - cursor, PREFIX_TILE);
        LoadRows<int32_t, true>(counts, GetCountAddr(info_->aivNum - 1, GetExpertStartId(rank) + cursor),
                                DataCopyExtParams{static_cast<uint16_t>(count), countBytes, countBytes, 0, 0});
        SyncFunc<HardEvent::MTE2_MTE3>();
        StoreBytes(buffer + cursor * countBytes, counts, count * countBytes);
        SyncFunc<HardEvent::MTE3_S>();
        auto sum = selectBuf_.Get<int32_t>();
        SyncFunc<HardEvent::MTE2_V>();
        SumRows(GetUbAddr(counts), GetUbAddr(sum), count);
        SyncFunc<HardEvent::V_S>();
        sendRemainingRows_ += static_cast<uint32_t>(sum.GetValue(0));
        SyncFunc<HardEvent::V_MTE2>();
        cursor += count;
    }
    const uint32_t peer = GetPeerIndex(epRankId_, rank);
    EnsureQueueRoom(batch);
    hcomm_.WriteWithNotifyNbi(batch, GetCountBufferAddr(win) + peer * layout_->countRowBytes, buffer,
                              expertCount * countBytes, GetCountBufferAddr(win, true) + peer * UB_ALIGN, uint64_t{1});
    CommitBatch(batch, COUNT_WQEBB);
    return true;
}

template <A5UrmaParams>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::WaitForCounts()
{
    auto flags = maskBuf_.Get<int32_t>();
    auto ready = expertIdsBuf_.Get<int32_t>();
    auto arrived = routeBuf_.Get<int32_t>();
    const uint32_t remotePeers = epWorldSize_ - 1;
    const uint64_t start = info_->isPerformance ? GetSystemCycle() : 0;
    for (uint32_t begin = 0; begin < remotePeers; begin += COUNT_LANES) {
        const uint32_t peers = Std::min(remotePeers - begin, COUNT_LANES);
        if (info_->isPerformance) {
            Duplicate(arrived, 0, peers);
            SyncFunc<HardEvent::V_S>();
        }
        GM_ADDR notify = GetCountBufferAddr(windowGM_, true) + static_cast<uint64_t>(begin) * UB_ALIGN;
        auto* flagAddr = GetUbAddr<uint32_t>(flags);
        auto* readyAddr = GetUbAddr(ready);
        do {
            SyncFunc<HardEvent::V_MTE2>();
            LoadBytes(flags, notify, peers * UB_ALIGN);
            SyncFunc<HardEvent::MTE2_V>();
            CompareNotifies(flagAddr, readyAddr, peers);
            SyncFunc<HardEvent::V_S>();
            if (info_->isPerformance) {
                for (uint32_t i = 0; i < peers; ++i) {
                    if (!arrived.GetValue(i) && ready.GetValue(UB_ALIGN / sizeof(int32_t) + i)) {
                        arrived.SetValue(i, 1);
                        const uint32_t index = begin + i;
                        RecordRankCommDuration(index + (index >= epRankId_), start);
                    }
                }
            }
        } while (ready.GetValue(0) != peers);
        // 下轮使用另一块计数区。本轮收齐后清通知，供隔轮复用。
        Duplicate(flags, 0, peers * UB_ALIGN / sizeof(int32_t));
        SyncFunc<HardEvent::V_MTE3>();
        StoreBytes(notify, flags, peers * UB_ALIGN);
        SyncFunc<HardEvent::MTE3_MTE2>();
    }
    if (info_->isPerformance && remotePeers != 0) {
        RecordRankCommDuration(epRankId_, start);
    }
}

template <A5UrmaParams>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::RecordRankCommDuration(uint32_t rank,
                                                                                         uint64_t startCycle)
{
    GM_ADDR addr = performanceInfoGM_ + GetPhysicalRankId(rank) * sizeof(int64_t);
    const int64_t saved = static_cast<int64_t>(ReadStateValue(addr));
    const int64_t elapsed = static_cast<int64_t>((GetSystemCycle() - startCycle) / A5_CYCLES_PER_US);
    if (elapsed > saved) {
        WriteStateValue(addr, static_cast<uint64_t>(elapsed));
    }
}

// 单核每次最多填一个槽。未收到 consumed 时仍要推进接收，不能在发送端阻塞。
template <A5UrmaParams>
__aicore__ inline bool MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::TryPackSerialSlot(uint32_t peer)
{
    if (sendRemainingRows_ == 0) {
        return false;
    }
    const uint64_t prevBatchId = sendBatchId_ > layout_->ringDepth ? sendBatchId_ - layout_->ringDepth : 0;
    if (ReadStateValue(GetSlotAddr(peer, epRankId_, sendBatchId_) + CACHE_LINE_BYTES) != prevBatchId) {
        return false;
    }
    const uint32_t first = GetRankTokenNum(peer) - sendRemainingRows_;
    const uint32_t rows = Std::min(sendRemainingRows_, layout_->tokenNumPerSlot);
    SetTokenDst(GetSlotAddr(peer, epRankId_, sendBatchId_, true), 0);
    CopyTokenRange(peer, first, first + rows, first);
    SyncFunc<HardEvent::MTE3_S>();
    reusedBufferMask_ = 0;
    return true;
}

template <A5UrmaParams>
__aicore__ inline uint32_t MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::CheckBatchFlags(uint32_t peer)
{
    const uint32_t pendingBatches =
        recvRemainingRows_ == ROWS_UNKNOWN ? 0 : Ceil(recvRemainingRows_, layout_->tokenNumPerSlot);
    const uint32_t checkCount = Std::min(pendingBatches, layout_->ringDepth);
    // 发送侧汇总各准备核的写入行数，接收侧同时取各槽的 ready 批号。
    if (!IsSerial() && sendRemainingRows_ != 0) {
        auto records = maskBuf_.Get<int32_t>();
        const uint32_t lines = layout_->pollBytes / CACHE_LINE_BYTES;
        SyncFunc<HardEvent::V_MTE2>();
        LoadRows<int32_t, true>(records, GetSlotAddr(peer, epRankId_, sendBatchId_),
                                DataCopyExtParams{static_cast<uint16_t>(lines), STATE_COMPACT_BYTES,
                                                  CACHE_LINE_BYTES - STATE_COMPACT_BYTES, 0, 0});
        SyncFunc<HardEvent::MTE2_V>();
        SumRows<true>(GetUbAddr(records), GetUbAddr(selectBuf_.Get<int32_t>()), layout_->packAivNum, 4U, sendBatchId_);
    }
    if (checkCount != 0) {
        SyncFunc<HardEvent::S_MTE2>();
        LoadRows<uint64_t, true>(routeBuf_.Get<uint64_t>(), GetSlotAddr(peer, epRankId_, 1),
                                 DataCopyExtParams{static_cast<uint16_t>(layout_->ringDepth), sizeof(uint64_t),
                                                   layout_->pollBytes - sizeof(uint64_t), 0, 0});
        SyncFunc<HardEvent::MTE2_S>();
    }
    if (!IsSerial() && sendRemainingRows_ != 0) {
        SyncFunc<HardEvent::V_S>();
    }
    return checkCount;
}

template <A5UrmaParams>
__aicore__ inline uint32_t MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::LoadRecvCntPrefix(uint32_t peer)
{
    // 每个本卡专家只读前后两个前缀值，所需空间与 BS 无关。
    const uint32_t first = static_cast<uint32_t>(peer == 0);
    const uint32_t count = GetExpertNum(epRankId_) - first;
    readFirstRows_ = first == 0 ? 0 : ReadCount(sendCountsOutGM_);
    if (count == 0) {
        return readFirstRows_;
    }
    auto pairs = GetRecvPairs().template ReinterpretCast<int32_t>();
    auto result = selectBuf_.Get<int32_t>();
    const uint64_t word = static_cast<uint64_t>(first) * epWorldSize_ + peer - 1;
    SyncFunc<HardEvent::V_MTE2>();
    SyncFunc<HardEvent::S_MTE2>();
    LoadRows<int32_t, true>(pairs, sendCountsOutGM_ + word * sizeof(int32_t),
                            DataCopyExtParams{static_cast<uint16_t>(count), 2 * sizeof(int32_t),
                                              (epWorldSize_ - 2) * sizeof(int32_t), 0, 0});
    SyncFunc<HardEvent::MTE2_V>();
    SumRows<false, true>(GetUbAddr(pairs), GetUbAddr(result), count, 2U);
    SyncFunc<HardEvent::V_S>();
    return readFirstRows_ + result.GetValue(0);
}

template <A5UrmaParams>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::SendReady(HcommBatchHandle& batch, uint32_t peer)
{
    if (sendRemainingRows_ == 0) {
        return;
    }
    const uint32_t rows = Std::min(sendRemainingRows_, layout_->tokenNumPerSlot);
    if (!IsSerial() && static_cast<uint32_t>(selectBuf_.Get<int32_t>().GetValue(0)) != rows) {
        return;
    }
    // peer 初始化 ready 后才会发来计数。
    const uint32_t sender = GetPeerIndex(peer, epRankId_);
    if (recvRemainingRows_ == ROWS_UNKNOWN &&
        ReadStateValue(GetCountBufferAddr(windowGM_, true) + sender * UB_ALIGN) != 1) {
        return;
    }
    // 准备核收到上一批 consumed 后才能重写该槽，此前保留原批号。
    GM_ADDR source = GetSlotAddr(peer, epRankId_, sendBatchId_) + sizeof(uint64_t);
    WriteStateValue(source, sendBatchId_);
    sendRemainingRows_ -= rows;
    WriteSignal(batch, GetSlotAddr(epRankId_, peer, sendBatchId_), source);
    ++sendBatchId_;
}

template <A5UrmaParams>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::ReadReadyBatches(HcommBatchHandle& batch,
                                                                                   uint32_t peer, uint32_t checkCount)
{
    // 按批号顺序提交，遇到首个未就绪的槽就停。
    auto readyFlags = routeBuf_.Get<uint64_t>();
    for (uint32_t i = 0; i < checkCount; ++i) {
        if (readyFlags.GetValue(GetSlotIndex(readBatchId_)) != readBatchId_) {
            break;
        }
        const uint32_t rows = Std::min(recvRemainingRows_, layout_->tokenNumPerSlot);
        const uint32_t expert = localExpertIdx_;
        const uint64_t range = readRange_;
        // 一次为整组 WQE 预留空间，组内只有提交才会推进 SQ。
        EnsureQueueRoom(batch);
        QueueSlotPayload<true>(batch, peer, rows);
        // 沿用同一组专家前缀，按相同行序读取附加数据。
        localExpertIdx_ = expert;
        readRange_ = range;
        QueueSlotPayload<false>(batch, peer, rows);
        // 同一 SQ 上用强序 WRITE 归还槽位，收到 consumed 后对端才能更新 ready。
        const uint64_t id = readBatchId_++;
        recvRemainingRows_ -= rows;
        GM_ADDR ready = GetSlotAddr(peer, epRankId_, id);
        WriteSignal<true>(batch, GetSlotAddr(epRankId_, peer, id) + CACHE_LINE_BYTES, ready);
        if (sendRemainingRows_ != 0) {
            break;
        }
    }
}

template <A5UrmaParams>
template <bool Tokens>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::QueueSlotPayload(HcommBatchHandle& batch,
                                                                                   uint32_t peer, uint32_t slotRows)
{
    // token、量化系数和三元组分区存放，按相同的卡内专家顺序读取。
    GM_ADDR slot = GetSlotAddr(epRankId_, peer, readBatchId_, true);
    uint32_t packedRows = 0;
    const uint32_t expertNum = GetExpertNum(epRankId_);
    auto pairs = GetRecvPairs();
    while (packedRows < slotRows && localExpertIdx_ < expertNum) {
        // 两个连续的前缀组成 [起始行, 结束行)。第一个专家的首行隐含为 0。
        if (readRange_ == 0) {
            readRange_ = peer == 0 && localExpertIdx_ == 0 ?
                             static_cast<uint64_t>(readFirstRows_) << 32U :
                             pairs.GetValue(localExpertIdx_ - static_cast<uint32_t>(peer == 0));
        }
        const uint32_t row = static_cast<uint32_t>(readRange_);
        const uint32_t remaining = static_cast<uint32_t>(readRange_ >> 32U) - row;
        const uint32_t rows = Std::min(remaining, slotRows - packedRows);
        readRange_ = rows == remaining ? 0 : readRange_ + rows;
        localExpertIdx_ += static_cast<uint32_t>(rows == remaining);
        if (rows == 0) {
            continue;
        }
        if constexpr (Tokens) {
            // 读到覆盖槽内中点的完整专家段后提交前半批。
            const uint32_t middle = (slotRows + 1) / 2;
            QueueRead(batch, expandXOutGM_ + row * layout_->tokenDataBytes, slot + packedRows * layout_->tokenDataBytes,
                      rows * layout_->tokenDataBytes, packedRows < middle && middle <= packedRows + rows);
        } else {
            if (layout_->scaleOutBytes != 0) {
                QueueRead(batch, dynamicScalesOutGM_ + row * layout_->scaleOutBytes,
                          slot + layout_->scaleOffset + packedRows * layout_->scaleOutBytes,
                          rows * layout_->scaleOutBytes);
            }
            QueueRead(batch, expandIdxOutGM_ + row * TRIPLET_BYTES,
                      slot + layout_->tripletOffset + packedRows * TRIPLET_BYTES, rows * TRIPLET_BYTES);
            if (info_->hasExpertScales && epRankId_ >= sharedExpertRankNum_) {
                QueueRead(batch, expandScalesOutGM_ + row * sizeof(float),
                          slot + layout_->topkWeightOffset + packedRows * sizeof(float), rows * sizeof(float));
            }
        }
        packedRows += rows;
    }
}

template <A5UrmaParams>
template <bool Consumed>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::WriteSignal(HcommBatchHandle& batch, GM_ADDR dst,
                                                                              GM_ADDR source)
{
    EnsureQueueRoom(batch);
    // consumed 和本批尚未提交的 READ 一起提交。两个方向的末次通知各留一条 CQE。
    const uint32_t count = pendingWqebb_ + 1;
    const bool last = Consumed ? recvRemainingRows_ == 0 : sendRemainingRows_ == 0;
    if (last || NeedsSqDrain(count)) {
        hcomm_.template WriteNbi<DISPATCH_WQE_CFG<Consumed, true>>(batch, dst, source, sizeof(uint64_t));
    } else {
        hcomm_.template WriteNbi<DISPATCH_WQE_CFG<Consumed, false>>(batch, dst, source, sizeof(uint64_t));
    }
    CommitBatch(batch, count);
    pendingWqebb_ = 0;
}

template <A5UrmaParams>
template <bool Control>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::QueueRead(HcommBatchHandle& batch, GM_ADDR dst,
                                                                            GM_ADDR src, uint64_t bytes, bool submit)
{
    while (bytes != 0) {
        const uint32_t requestBytes = bytes < MAX_HCOMM_BYTES ? bytes : MAX_HCOMM_BYTES;
        ++pendingWqebb_;
        const bool commit = pendingWqebb_ == BATCH_CAPACITY || (submit && bytes == requestBytes);
        const bool notify = Control || (commit && NeedsSqDrain(pendingWqebb_));
        if (notify) {
            hcomm_.template ReadNbi<DISPATCH_WQE_CFG<false, true>>(batch, dst, src, requestBytes);
        } else {
            hcomm_.template ReadNbi<DISPATCH_WQE_CFG<false, false>>(batch, dst, src, requestBytes);
        }
        if (commit) {
            CommitBatch(batch, pendingWqebb_);
            pendingWqebb_ = 0;
            if constexpr (!Control) {
                EnsureQueueRoom(batch);
            }
        }
        bytes -= requestBytes;
        dst += requestBytes;
        src += requestBytes;
    }
}

template <A5UrmaParams>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::CommitBatch(HcommBatchHandle& batch, uint32_t wqebb)
{
    hcomm_.BatchCommit(batch);
    sqUsed_ += wqebb;
}

template <A5UrmaParams>
__aicore__ inline bool MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::NeedsSqDrain(uint32_t pending) const
{
    // 提交前选中需要 CQE 的尾请求，为下次满批预留空间。
    return sqUsed_ + pending + BATCH_CAPACITY > URMA_SQ_LIMIT;
}

template <A5UrmaParams>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::EnsureQueueRoom(HcommBatchHandle& batch)
{
    if (NeedsSqDrain(0)) {
        hcomm_.Drain(batch);
        sqUsed_ = 0;
    }
}

template <A5UrmaParams>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::InitSendState()
{
    tpipe_->InitBuffer(stateBuf_, epWorldSize_ * SEND_STATE_BYTES);
    const uint32_t remoteNum = epWorldSize_ - 1;
    if (remoteNum == 0) {
        return;
    }
    Duplicate(stateBuf_.Get<uint32_t>(), 0U, remoteNum * SEND_STATE_BYTES / sizeof(uint32_t));
    auto zeros = zeroBuf_.Get<uint32_t>();
    Duplicate(zeros, 0U, ROUTE_TILE);
    LoadBatchIds(remoteNum, false, SEND_BATCH_ID);
    SyncFunc<HardEvent::V_S>();

    // 每个槽中，各准备核独占一条缓存行，记录本核已写行数和批号。
    // 首次使用通信域时，首个准备核还要清零 consumed。
    const uint32_t slotCount = (info_->epWorldSize - 1) * layout_->ringDepth;
    if (!firstUse_) {
        return;
    }
    constexpr uint32_t rowsPerTile = ROUTE_TILE * sizeof(int32_t) / UB_ALIGN;
    SyncFunc<HardEvent::V_MTE3>();
    const uint32_t readyOffset = (2 + aivId_ - layout_->commAivNum) * CACHE_LINE_BYTES;
    for (uint32_t begin = 0; begin < slotCount; begin += rowsPerTile) {
        const uint16_t rows = static_cast<uint16_t>(Std::min(slotCount - begin, rowsPerTile));
        GM_ADDR state = windowGM_ + layout_->ringStateOffset + static_cast<uint64_t>(begin) * layout_->pollBytes;
        const DataCopyExtParams params{rows, UB_ALIGN, 0, layout_->pollBytes - UB_ALIGN, 0};
        StoreRows(state + readyOffset, zeros, params);
        if (aivId_ == layout_->commAivNum) {
            StoreRows(state + CACHE_LINE_BYTES, zeros, params);
        }
    }
    SyncFunc<HardEvent::MTE3_S>();
}

template <A5UrmaParams>
__aicore__ inline uint32_t MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::InitTokenBuffers()
{
    xRowBytes_ = PACKED_X ? Ceil(info_->h, 2U) : info_->h * sizeof(XInType);
    uint32_t outBytes = layout_->tokenDataBytes;
    uint32_t inScaleBytes = info_->scalesCol * info_->scalesTypeSize, ignoredScaleBytes = 0;
    int32_t indexOffset = 0;
    quantInst_.QuantInit(inputBufferBytes_, outBytes, inScaleBytes, indexOffset, outputBufferBytes_, ignoredScaleBytes,
                         info_->h);
    constexpr uint32_t inputAlign = QuantMode == PERTOKEN_DYNAMIC_QUANT ? COUNT_LANES * sizeof(XInType) : UB_ALIGN;
    inputBufferBytes_ = Ceil(inputBufferBytes_, inputAlign) * inputAlign;
    outputBufferBytes_ = Align32(outputBufferBytes_);
    const uint32_t alignedH = Ceil(info_->h, 128U) * 128U;
    if (info_->hasExpertScales) {
        tpipe_->InitBuffer(expertScalesBuf_, UB_ALIGN);
    }
    if constexpr (ENCODE) {
        tpipe_->InitBuffer(encodedBuf_, outputBufferBytes_ * layout_->packBufferNum);
        const uint32_t scratchBytes = alignedH * sizeof(float);
        tpipe_->InitBuffer(floatBuf_, scratchBytes);
        if constexpr (QuantMode != UNQUANT) {
            tpipe_->InitBuffer(smoothBuf_, scratchBytes);
            tpipe_->InitBuffer(absBuf_, scratchBytes);
            GlobalTensor<uint8_t> outputScale;
            outputScale.SetGlobalBuffer(dynamicScalesOutGM_);
            quantInst_.SetQuantInitParams(floatBuf_.Get<float>(), smoothBuf_.Get<float>(), smoothBuf_, outputScale,
                                          absBuf_.Get<float>());
        }
    }
    ubScaleOffset_ = Align32(outBytes);
    if constexpr (QuantMode == PERGROUP_DYNAMIC_QUANT) {
        ubScaleOffset_ = alignedH * sizeof(XOutType);
    } else if constexpr (QuantMode == MX_QUANT || QuantMode == MX_QUANT_CLIP) {
        ubScaleOffset_ = Ceil(outBytes, 256U) * 256U;
    }

    const uint32_t fixed = layout_->packFixedBytes;
    const uint32_t ub = Std::min<uint64_t>(info_->totalUbSize, 248U * 1024U);
    // 按均匀路由估算，每取一行输入，平均筛查 moeExpertNum_ 个专家号。
    const uint32_t available = ub - fixed - (ENCODE ? outputBufferBytes_ * layout_->packBufferNum : 0);
    const uint32_t rows = available / (inputBufferBytes_ + ROUTE_BYTES * moeExpertNum_);
    inputTileRows_ = Std::max<uint32_t>(layout_->packBufferNum, rows);
    const uint32_t inputBytes = inputBufferBytes_ * inputTileRows_;
    tpipe_->InitBuffer(xBuf_, inputBytes);
    return (available - inputBytes) / UB_ALIGN * UB_ALIGN + layout_->packScratchBytes;
}

template <A5UrmaParams>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::InitEncodedPipe()
{
    // 分组量化按 128 个元素读取。搬入只覆盖到 32 B 边界，余下的行尾只需清零一次。
    if constexpr (GROUP_QUANT) {
        if (Align32(xRowBytes_) < inputBufferBytes_) {
            Duplicate(xBuf_.Get<uint8_t>(), static_cast<uint8_t>(0), inputTileRows_ * inputBufferBytes_);
            SyncFunc<HardEvent::V_MTE2>();
        }
    }
    if constexpr (ENCODE) {
        encodedReady0_ = tpipe_->AllocEventID<HardEvent::V_MTE3>();
        encodedFree0_ = tpipe_->AllocEventID<HardEvent::MTE3_V>();
        reuseDone_ = tpipe_->AllocEventID<HardEvent::MTE3_V>();
        rawReady0_ = tpipe_->AllocEventID<HardEvent::MTE2_V>();
        SetFlag<HardEvent::MTE3_V>(encodedFree0_);
        if (layout_->packBufferNum > 1) {
            encodedReady1_ = tpipe_->AllocEventID<HardEvent::V_MTE3>();
            encodedFree1_ = tpipe_->AllocEventID<HardEvent::MTE3_V>();
            rawReady1_ = tpipe_->AllocEventID<HardEvent::MTE2_V>();
            SetFlag<HardEvent::MTE3_V>(encodedFree1_);
        }
    }
}

template <A5UrmaParams>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::PrepareTokenSend()
{
    // 最后一个准备核汇总各卡计数，公布输出起点。
    if (aivId_ == info_->aivNum - 1) {
        if (firstUse_ && info_->epWorldSize > 1) {
            WriteStateValue(GetCumSumFlagAddr() + sizeof(uint64_t), uint64_t{1});
        }
        CalCumSum();
    }
    auto totals = maskBuf_.Get<int32_t>();
    LoadBytes(totals, GetCountAddr(info_->aivNum - 1, 0), layout_->countTableRowBytes);
    SyncFunc<HardEvent::MTE2_V>();
    CalSendCntPrefix(GetUbAddr(totals), GetUbAddr(rowBuf_.Get<int32_t>()), moeExpertNum_ + sharedExpertRankNum_,
                     sharedExpertRankNum_, moeExpertNumPerRank_);
    InitEncodedPipe();
    SyncFunc<HardEvent::V_S>();

    if (IsSerial()) {
        const uint32_t localRows = GetRankTokenNum(epRankId_);
        if (localRows != 0) {
            CopyTokenRange(epRankId_, 0, localRows, 0);
            SyncFunc<HardEvent::MTE3_S>();
            reusedBufferMask_ = 0;
        }
        ProcessPeerBatches(epWorldSize_ - 1);
    } else {
        PrepareRankTokens();
    }

    // 一个准备核保存各卡的下次起始批号。
    if (aivId_ == layout_->commAivNum) {
        for (uint32_t peer = 0; peer + 1 < epWorldSize_; ++peer) {
            const uint32_t rank = peer + static_cast<uint32_t>(peer >= epRankId_);
            const uint64_t base = GetSendState(rank).GetValue(SEND_BATCH_ID);
            const uint32_t batches = Ceil(GetRankTokenNum(rank), layout_->tokenNumPerSlot);
            WriteStateValue(GetBatchIdAddr(rank, false), base + batches);
        }
    }
    SyncFunc<HardEvent::MTE3_S>();

    // 等最后一次写出完成，再释放 event。
    if constexpr (ENCODE) {
        WaitFlag<HardEvent::MTE3_V>(encodedFree0_);
        SyncFunc<HardEvent::V_S>();
        tpipe_->ReleaseEventID<HardEvent::V_MTE3>(encodedReady0_);
        tpipe_->ReleaseEventID<HardEvent::MTE3_V>(encodedFree0_);
        tpipe_->ReleaseEventID<HardEvent::MTE3_V>(reuseDone_);
        tpipe_->ReleaseEventID<HardEvent::MTE2_V>(rawReady0_);
        if (layout_->packBufferNum > 1) {
            WaitFlag<HardEvent::MTE3_V>(encodedFree1_);
            tpipe_->ReleaseEventID<HardEvent::V_MTE3>(encodedReady1_);
            tpipe_->ReleaseEventID<HardEvent::MTE3_V>(encodedFree1_);
            tpipe_->ReleaseEventID<HardEvent::MTE2_V>(rawReady1_);
        }
    }
}

// 每批按各目的卡的实际行数分核，批次之间无需全核同步。
template <A5UrmaParams>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::PrepareRankTokens()
{
    const uint32_t packNum = layout_->packAivNum;
    const uint32_t localRows = GetRankTokenNum(epRankId_);
    const uint32_t slotRows = layout_->tokenNumPerSlot;
    const uint32_t packCoreId = aivId_ - layout_->commAivNum;
    uint32_t shift = 0;
    for (uint64_t batchRow = 0;; batchRow += slotRows) {
        uint64_t remoteRows = 0;
        for (uint32_t rank = 0; rank < epWorldSize_; ++rank) {
            remoteRows += GetRemoteBatchRows(rank, batchRow);
        }
        // 远端发完后，一次分完本卡余下的行。
        const uint32_t localLeft = localRows > batchRow ? localRows - batchRow : 0;
        const uint64_t localBatchRows = remoteRows != 0 && localLeft > slotRows ? slotRows : localLeft;

        // 按行数划分任务编号，远端在前。本卡占满所有核时，首核兼顾剩余远端行。
        const uint32_t firstLocal = remoteRows == 0 ? 0 : remoteRows * packNum / (remoteRows + localBatchRows);
        const uint32_t sendCores = firstLocal == 0 ? 1 : firstLocal;
        const uint32_t localCores = packNum - firstLocal;
        // 本卡任务均匀分散，每批轮换。localBefore 是当前核之前的本卡任务数。
        const uint32_t offset = packCoreId * localCores + shift;
        const uint32_t localBefore = offset / packNum;
        const uint32_t taskId = offset % packNum >= firstLocal ? firstLocal + localBefore : packCoreId - localBefore;
        shift = (shift + localCores) % packNum;
        if (taskId < sendCores && remoteRows != 0) {
            const uint64_t begin = remoteRows * taskId / sendCores;
            const uint64_t end = remoteRows * (taskId + 1) / sendCores;
            while (begin < end && !TryFillSendSlots(batchRow, begin, end)) {
            }
        }
        if (taskId >= firstLocal && localBatchRows != 0) {
            const uint32_t begin = batchRow + localBatchRows * localBefore / localCores;
            const uint32_t end = batchRow + localBatchRows * (localBefore + 1) / localCores;
            while (aivId_ + 1 != info_->aivNum && ReadStateValue(GetCumSumFlagAddr()) != countBank_) {
            }
            if (begin < end) {
                CopyTokenRange(epRankId_, begin, end, 0);
            }
        }
        if (remoteRows == 0) {
            break;
        }
    }
}

template <A5UrmaParams>
__aicore__ inline bool MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::TryFillSendSlots(uint32_t batchRow, uint64_t startRow,
                                                                                   uint64_t endRow)
{
    bool complete = true;
    uint64_t rankEnd = 0;
    for (uint32_t rank = 0; rank < epWorldSize_ && rankEnd < endRow; ++rank) {
        // 本核的行区间与当前 rank 的区间取交集。
        const uint64_t rankBegin = rankEnd;
        rankEnd += GetRemoteBatchRows(rank, batchRow);
        const uint64_t writeBegin = Std::max(startRow, rankBegin);
        const uint64_t writeEnd = Std::min(endRow, rankEnd);
        auto sendState = GetSendState(rank);
        if (writeBegin >= writeEnd || sendState.GetValue(PACKED_BATCH_MARK) > batchRow) {
            continue;
        }

        // 收到上次的 consumed 才能复用 slot。
        const uint64_t batchId = sendState.GetValue(SEND_BATCH_ID) + batchRow / layout_->tokenNumPerSlot;
        GM_ADDR state = GetSlotAddr(rank, epRankId_, batchId);
        const uint64_t prevBatchId = batchId > layout_->ringDepth ? batchId - layout_->ringDepth : 0;
        if (ReadStateValue(state + CACHE_LINE_BYTES) != prevBatchId) {
            complete = false;
            continue;
        }
        SetTokenDst(GetSlotAddr(rank, epRankId_, batchId, true), 0);
        CopyTokenRange(rank, batchRow + writeBegin - rankBegin, batchRow + writeEnd - rankBegin, batchRow);

        // 数据写完后，用一次 32 B 写入发布行数和批号。
        SyncFunc<HardEvent::MTE3_S>();
        if constexpr (ENCODE) {
            reusedBufferMask_ = 0;
        }
        // 沿用初始化时已清零的 32 B，后半段始终为零。
        auto record = zeroBuf_.Get<uint64_t>();
        record.SetValue(0, writeEnd - writeBegin);
        record.SetValue(1, batchId);
        SyncFunc<HardEvent::S_MTE3>();
        StoreBytes(state + (2 + aivId_ - layout_->commAivNum) * CACHE_LINE_BYTES, record, UB_ALIGN);
        // 起始行加一，留出 0 表示还没写过。
        sendState.SetValue(PACKED_BATCH_MARK, batchRow + 1U);
    }
    return complete;
}

template <A5UrmaParams>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::SetTokenDst(GM_ADDR slotData, uint64_t rowOffset)
{
    dstXGM_ = (slotData == nullptr ? expandXOutGM_ : slotData) + rowOffset * layout_->tokenDataBytes;
    dstIdxGM_ = (slotData == nullptr ? expandIdxOutGM_ : slotData + layout_->tripletOffset) + rowOffset * TRIPLET_BYTES;
    if (layout_->scaleOutBytes != 0) {
        dstDynamicScalesGM_ = (slotData == nullptr ? dynamicScalesOutGM_ : slotData + layout_->scaleOffset) +
                              rowOffset * layout_->scaleOutBytes;
    }
    if (info_->hasExpertScales) {
        dstExpertScalesGM_ = (slotData == nullptr ? expandScalesOutGM_ : slotData + layout_->topkWeightOffset) +
                             rowOffset * sizeof(float);
    }
}

// 从目的卡的行区间定位专家、统计核和原始 token。
template <A5UrmaParams>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::CopyTokenRange(uint32_t rank, uint32_t first,
                                                                                 uint32_t end, uint32_t batchStartRow)
{
    // 在目标卡的专家前缀中二分定位首行，再按专家切分行区间。
    const uint32_t startExpertId = GetExpertStartId(rank);
    uint32_t expertCol = startExpertId;
    uint32_t endExpertId = startExpertId + GetExpertNum(rank);
    while (expertCol < endExpertId) {
        const uint32_t mid = (expertCol + endExpertId) / 2;
        if (GetExpertCntPrefix(mid) <= first) {
            expertCol = mid + 1;
        } else {
            endExpertId = mid;
        }
    }
    uint32_t expertBeginRow = expertCol == startExpertId ? 0 : GetExpertCntPrefix(expertCol - 1);
    for (; first < end; ++expertCol) {
        const uint32_t expertEndRow = GetExpertCntPrefix(expertCol);
        if (expertEndRow > first) {
            const uint32_t stop = Std::min(end, expertEndRow);
            if (rank == epRankId_) {
                const uint64_t index = static_cast<uint64_t>(expertCol - startExpertId) * epWorldSize_ + rank;
                SetTokenDst(nullptr, index == 0 ? 0 : ReadCount(sendCountsOutGM_ + (index - 1) * sizeof(int32_t)));
            }
            writeRow_ = first - (rank == epRankId_ ? expertBeginRow : batchStartRow);
            const uint32_t expert = expertCol < sharedExpertRankNum_ ?
                                        expertCol / rankNumPerSharedExpert_ :
                                        expertCol - sharedExpertRankNum_ + info_->sharedExpertNum;
            // 同一专家的 token 共用一行系数，首个 token 的 MTE2_V 也会等这次搬入。
            if constexpr (QuantMode == PERTOKEN_DYNAMIC_QUANT && IsSmoothScaleExist) {
                SyncFunc<HardEvent::V_MTE2>();
                const uint32_t bytes = info_->h * sizeof(float);
                LoadBytes(smoothBuf_.Get<uint8_t>(), scalesGM_ + static_cast<uint64_t>(expert) * bytes, bytes);
            }
            CopyExpertTokens(expertCol, expert, first - expertBeginRow, stop - expertBeginRow);
            if (rank == epRankId_) {
                CopyOutExpandIdx();
            }
            first = stop;
        }
        expertBeginRow = expertEndRow;
    }
    CopyOutExpandIdx();
}

// maskBuf_ 的末尾 2 KiB 存放每个统计核的 4 列计数。
template <A5UrmaParams>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::CopyExpertTokens(uint32_t col, uint32_t expert,
                                                                                   uint32_t first, uint32_t end)
{
    constexpr uint32_t group = UB_ALIGN / sizeof(uint64_t);
    // 用前缀差找出来源核，跳过整段前缀后从第一个命中核的前一项恢复行号。
    auto table = maskBuf_.Get<uint64_t>()[countOffset_ / sizeof(uint64_t)];
    uint32_t prior = 0;
    for (uint32_t base = 0; base < info_->aivNum && prior < end; base += COUNT_LANES) {
        const uint32_t cores = Std::min(info_->aivNum - base, COUNT_LANES);
        const uint64_t key = (static_cast<uint64_t>(base) << 32) | (col / group);
        if (key != expertGroupKey_) {
            SyncFunc<HardEvent::S_MTE2>();
            SyncFunc<HardEvent::V_MTE2>();
            LoadRows(table, GetCountAddr(base, col / group * group),
                     DataCopyExtParams{static_cast<uint16_t>(cores), UB_ALIGN, layout_->countTableRowBytes - UB_ALIGN,
                                       0, 0});
            SyncFunc<HardEvent::MTE2_V>();
            expertGroupKey_ = key;
        }
        auto active = routeBuf_.Get<int32_t>();
        SyncFunc<HardEvent::S_V>();
        SelectSourceCores(GetUbAddr(table) + 2 * (col % group), GetUbAddr(active), cores, prior, first);
        SyncFunc<HardEvent::V_S>();
        const uint32_t count = Reg::GetSpr<AscendC::SpecialPurposeReg::AR>() / sizeof(int32_t);
        const uint32_t start = count == 0 ? cores : active.GetValue(0);
        prior = start == 0 ? prior : static_cast<uint32_t>(table.GetValue((start - 1) * group + col % group));
        for (uint32_t i = 0; i < count && prior < end; ++i) {
            const uint32_t core = active.GetValue(i);
            const uint64_t record = table.GetValue(core * group + col % group);
            uint32_t limit = static_cast<uint32_t>(record);
            const uint32_t route = record >> 32;
            const uint32_t begin = GetCoreStartToken(base + core);
            // 单行的位置已在计数表。需反查时，合并相邻统计核的筛选范围。
            if (col >= sharedExpertRankNum_ && route != NO_INDEX && limit - prior == 1) {
                CopyToken(writeRow_++, begin + route / info_->k, route % info_->k, expert);
            } else {
                uint32_t last = core;
                while (limit < end && i + 1 < count && active.GetValue(i + 1) == last + 1) {
                    ++i;
                    ++last;
                    limit = static_cast<uint32_t>(table.GetValue(last * group + col % group));
                }
                const uint32_t startToken = route == NO_INDEX ? begin : begin + route / info_->k;
                CopyCoreTokens(col, startToken, GetCoreStartToken(base + last + 1), first > prior ? first - prior : 0,
                               (Std::min(limit, end)) - prior);
            }
            prior = limit;
        }
    }
}

template <A5UrmaParams>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::CopyCoreTokens(uint32_t col, uint32_t begin,
                                                                                 uint32_t stop, uint32_t skipRows,
                                                                                 uint32_t end)
{
    const bool shared = col < sharedExpertRankNum_;
    const uint32_t expert =
        shared ? col / rankNumPerSharedExpert_ : col - sharedExpertRankNum_ + info_->sharedExpertNum;
    const uint32_t stride = shared ? 1U : info_->k;
    uint32_t index = 0;
    while (index < end && begin < stop) {
        const uint32_t rows = shared ? GetTileRows(begin, stop) : Std::min(stop - begin, lookupRoutes_ / info_->k);
        auto selected = shared ? selectBuf_.Get<int32_t>() : maskBuf_.Get<int32_t>();
        const uint32_t count = SelectExpertRows(begin, rows, col, selected);
        for (uint32_t i = 0; i < count && index < end; ++i) {
            const uint32_t pos = selected.GetValue(i);
            if (index++ >= skipRows) {
                CopyToken(writeRow_++, begin + pos / stride, shared ? info_->k + expert : pos % stride, expert);
            }
        }
        begin += rows;
    }
}

template <A5UrmaParams>
__aicore__ inline uint32_t MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::SelectExpertRows(uint32_t begin, uint32_t rows,
                                                                                       uint32_t expertCol,
                                                                                       LocalTensor<int32_t> selected)
{
    if (expertCol < sharedExpertRankNum_) {
        if (info_->isExpertMask) {
            return CalValidSharedRows(begin, rows);
        }
        CreateVecIndex(selected, 0, rows);
        SyncFunc<HardEvent::V_S>();
        return rows;
    }
    // 专家号从第二个向量开始存。筛选下标从头写回，只覆盖已读位置。
    auto ids = maskBuf_.Get<uint8_t>()[ROUTE_SCRATCH_BYTES];
    SyncFunc<HardEvent::S_MTE2>();
    LoadExpertTile(begin, rows, ids, ids[lookupRoutes_ * sizeof(int32_t)]);
    return SelectRows<int32_t, CMPMODE::EQ>(GetUbAddr(ids), rows * info_->k,
                                            static_cast<int32_t>(expertCol - sharedExpertRankNum_), selected);
}

template <A5UrmaParams>
__aicore__ inline LocalTensor<uint8_t> MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::LoadInputRow(uint32_t tokenIndex)
{
    // 输入按搬入顺序使用，回到起始位置时才复用空间。
    if (rawRow_ == inputTileRows_) {
        SyncFunc<ENCODE ? HardEvent::V_MTE2 : HardEvent::MTE3_MTE2>();
        rawRow_ = 0;
    }
    auto input = xBuf_.Get<uint8_t>()[rawRow_++ * inputBufferBytes_];
    const uint8_t pad = GROUP_QUANT ? Align32(xRowBytes_) - xRowBytes_ : 0;
    LoadRows(input, xGM_ + static_cast<uint64_t>(tokenIndex) * xRowBytes_, {1, xRowBytes_, 0, 0, 0},
             {GROUP_QUANT, 0, pad, 0});
    if constexpr (!ENCODE && IsSmoothScaleExist) {
        const uint32_t bytes = layout_->scaleOutBytes;
        LoadBytes(input[ubScaleOffset_], scalesGM_ + static_cast<uint64_t>(tokenIndex) * bytes, bytes);
    }
    return input;
}

template <A5UrmaParams>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::EncodeToken(LocalTensor<uint8_t> output,
                                                                              LocalTensor<uint8_t> input,
                                                                              uint32_t expert, uint32_t id)
{
    const TEventID rawReady = id == 0 ? rawReady0_ : rawReady1_;
    SetFlag<HardEvent::MTE2_V>(rawReady);
    WaitFlag<HardEvent::MTE2_V>(rawReady);
    WaitFlag<HardEvent::MTE3_V>(id == 0 ? encodedFree0_ : encodedFree1_);
    // 同一结果再次写出时，首次写出设置的 MTE3_V 事件不覆盖后续写出。
    // 覆盖该缓冲区前需等后续写出完成。
    if ((reusedBufferMask_ & (1U << id)) != 0) {
        SetFlag<HardEvent::MTE3_V>(reuseDone_);
        WaitFlag<HardEvent::MTE3_V>(reuseDone_);
        reusedBufferMask_ = 0;
    }
    // Q1 和 Q3 处理不同行时也会复用平滑系数的临时空间。
    constexpr bool staticInt8 = QuantMode == STATIC_QUANT && Std::IsSame<ExpandXOutType, int8_t>::value;
    if ((staticInt8 && info_->scalesCount != 1) || (QuantMode == PERGROUP_DYNAMIC_QUANT && IsSmoothScaleExist)) {
        SyncFunc<HardEvent::V_MTE2>();
    }
    auto xIn = input.template ReinterpretCast<XInType>();
    auto xOut = output.template ReinterpretCast<XOutType>();
    if constexpr (QuantMode == UNQUANT) {
        auto fp32 = floatBuf_.Get<float>();
        Cast(fp32, xIn, RoundMode::CAST_NONE, info_->h);
        Cast(xOut, fp32, RoundMode::CAST_ROUND, info_->h);
    } else if constexpr (QuantMode == PERTOKEN_DYNAMIC_QUANT) {
        auto values = GetUbAddr<float>(floatBuf_.Get<float>());
        auto peak = GetUbAddr<float>(absBuf_.Get<float>());
        GetTokenMax<IsSmoothScaleExist>(GetUbAddr<XInType>(xIn), values, GetUbAddr<float>(smoothBuf_.Get<float>()),
                                        peak, info_->h);
        QuantizeToken(values, peak, GetUbAddr<XOutType>(xOut), info_->h, quantInst_.GetDynamicQuantMaxValue());
    } else {
        GlobalTensor<float> scale;
        scale.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scalesGM_));
        quantInst_.QuantProcess(xOut, xIn, expert, info_->scalesCount, scale);
    }
    const TEventID ready = id == 0 ? encodedReady0_ : encodedReady1_;
    SetFlag<HardEvent::V_MTE3>(ready);
    WaitFlag<HardEvent::V_MTE3>(ready);
}

template <A5UrmaParams>
__aicore__ inline LocalTensor<uint8_t> MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::PrepareToken(uint32_t tokenIndex,
                                                                                               uint32_t expert)
{
    if constexpr (!ENCODE) {
        auto input = LoadInputRow(tokenIndex);
        SyncFunc<HardEvent::MTE2_MTE3>();
        return input;
    } else {
        uint32_t quantKey = 0;
        if constexpr (IsSmoothScaleExist &&
                      (QuantMode == PERTOKEN_DYNAMIC_QUANT || QuantMode == PERGROUP_DYNAMIC_QUANT)) {
            quantKey = expert;
        } else if constexpr (QuantMode == STATIC_QUANT && Std::IsSame<ExpandXOutType, int8_t>::value) {
            quantKey = info_->scalesCount == 1 || info_->scalesCount == info_->h ? 0 : expert;
        }
        const uint64_t tokenKey = (static_cast<uint64_t>(tokenIndex) << 32U) | quantKey;
        uint32_t id =
            tokenKey0_ == tokenKey ? 0U : (layout_->packBufferNum > 1 && tokenKey1_ == tokenKey ? 1U : NO_INDEX);
        needEncode_ = id == NO_INDEX;
        if (needEncode_) {
            id = nextTokenBuffer_++ % layout_->packBufferNum;
            (id == 0 ? tokenKey0_ : tokenKey1_) = tokenKey;
        }
        encodedBufferId_ = id;
        auto output = encodedBuf_.Get<uint8_t>()[id * outputBufferBytes_];
        if (needEncode_) {
            EncodeToken(output, LoadInputRow(tokenIndex), expert, id);
            if constexpr (QuantMode == UNQUANT && IsSmoothScaleExist) {
                SyncFunc<HardEvent::MTE3_MTE2>();
                LoadBytes(output[ubScaleOffset_], scalesGM_ + tokenIndex * layout_->scaleOutBytes,
                          layout_->scaleOutBytes);
                SyncFunc<HardEvent::MTE2_MTE3>();
            }
        }
        return output;
    }
}

template <A5UrmaParams>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::CopyToken(uint64_t row, uint32_t tokenIndex,
                                                                            uint32_t topkId, uint32_t quantExpert)
{
    auto encoded = PrepareToken(tokenIndex, quantExpert);
    StoreBytes(dstXGM_ + row * layout_->tokenDataBytes, encoded, layout_->tokenDataBytes);
    if (layout_->scaleOutBytes != 0) {
        StoreBytes(dstDynamicScalesGM_ + row * layout_->scaleOutBytes, encoded[ubScaleOffset_], layout_->scaleOutBytes);
    }
    if constexpr (ENCODE) {
        const uint32_t id = encodedBufferId_;
        if (needEncode_) {
            // 每次生成新结果只在首次写出时设置 MTE3_V，复用时记录缓冲区编号。
            SetFlag<HardEvent::MTE3_V>(id == 0 ? encodedFree0_ : encodedFree1_);
        } else {
            reusedBufferMask_ |= 1U << id;
        }
    }
    if (info_->hasExpertScales && topkId < info_->k) {
        SyncFunc<HardEvent::MTE3_MTE2>();
        const uint64_t from = static_cast<uint64_t>(tokenIndex) * info_->k + topkId;
        auto weight = expertScalesBuf_.Get<uint8_t>();
        LoadBytes(weight, expertScalesGM_ + from * sizeof(float), sizeof(float));
        SyncFunc<HardEvent::MTE2_MTE3>();
        StoreBytes(dstExpertScalesGM_ + row * sizeof(float), weight, sizeof(float));
    }
    // 每行只写一次，FillTriple 批量拆出 token 和 topk 下标。
    auto records = prefixBuf_.Get<uint64_t>();
    records.SetValue(tripletRows_, (static_cast<uint64_t>(topkId) << 32U) | tokenIndex);
    if (++tripletRows_ == COUNT_LANES) {
        CopyOutExpandIdx();
    }
}

template <A5UrmaParams>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::CopyOutExpandIdx()
{
    if (tripletRows_ != 0) {
        auto records = prefixBuf_.Get<int32_t>();
        SyncFunc<HardEvent::S_V>();
        SyncFunc<HardEvent::MTE3_V>();
        FillTriple(GetUbAddr(records), tripletRows_, epRankId_);
        SyncFunc<HardEvent::V_MTE3>();
        StoreBytes(dstIdxGM_ + (writeRow_ - tripletRows_) * TRIPLET_BYTES, records[2 * COUNT_LANES],
                   tripletRows_ * TRIPLET_BYTES);
        SyncFunc<HardEvent::V_S>();
        tripletRows_ = 0;
    }
}

template <A5UrmaParams>
__aicore__ inline uint64_t MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::ReadStateValue(GM_ADDR addr)
{
    auto status = statusBuf_.Get<uint64_t>();
    LoadBytes(status, addr, sizeof(uint64_t));
    SyncFunc<HardEvent::MTE2_S>();
    return status.GetValue(0);
}

template <A5UrmaParams>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::WriteStateValue(GM_ADDR addr, uint64_t value)
{
    auto status = statusBuf_.Get<uint64_t>();
    SyncFunc<HardEvent::MTE3_S>();
    status.SetValue(0, value);
    SyncFunc<HardEvent::S_MTE3>();
    StoreBytes(addr, status, sizeof(value));
    SyncFunc<HardEvent::MTE3_S>();
}

// 同一对端的 READ 和通知共用一个 SQ。
template <A5UrmaParams>
__aicore__ inline HcommBatchHandle MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::MakeBatch(uint32_t peer)
{
    const uint32_t physical = GetPhysicalRankId(peer);
    const uint32_t index = GetPeerIndex(physical, info_->epRankId);
    const auto channel = static_cast<ChannelHandle>(context_->hcommHandle_[index]);
    return hcomm_.MakeBatchHandle(channel, GetBatchScratch(), DATA_BATCH_BYTES, GetWindAddrByRankId(peer));
}

template <A5UrmaParams>
__aicore__ inline bool MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::IsChannelDone() const
{
    return sendRemainingRows_ == 0 && recvRemainingRows_ == 0;
}

template <A5UrmaParams>
__aicore__ inline GM_ADDR MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::GetSlotAddr(uint32_t peer, uint32_t owner,
                                                                                 uint64_t batchId, bool data) const
{
    // 批号、ready、consumed 与数据槽都按物理对端持久化，逻辑 rank 压缩不能改变环的归属。
    const uint32_t shift = info_->epWorldSize - info_->sharedExpertRankNum;
    const uint32_t rotatedPeer = (GetPhysicalRankId(peer) + shift) % info_->epWorldSize;
    const uint32_t rotatedOwner = (GetPhysicalRankId(owner) + shift) % info_->epWorldSize;
    const uint64_t index = GetPeerIndex(rotatedPeer, rotatedOwner);
    const uint64_t slot = index * layout_->ringDepth + GetSlotIndex(batchId);
    const uint64_t offset = data ? layout_->dispatchDataOffset : layout_->ringStateOffset;
    const uint64_t stride = data ? layout_->boundSlotBytes : layout_->pollBytes;
    return GetWindAddrByRankId(owner) + offset + slot * stride;
}

template <A5UrmaParams>
__aicore__ inline GM_ADDR MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::GetCountBufferAddr(GM_ADDR window,
                                                                                        bool notify) const
{
    const uint64_t first = notify ? layout_->countNotifyOffset : layout_->countOffset;
    const uint64_t last = notify ? layout_->countOffset : layout_->recvCountFlagOffset;
    return window + first + countBank_ * ((last - first) / 2);
}

template <A5UrmaParams>
__aicore__ inline uint64_t MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::GetPeerRow(uint32_t peer) const
{
    const uint32_t maxPeers = Ceil(info_->epWorldSize - 1U, layout_->commAivNum);
    const uint32_t peerIndex = GetPeerIndex(peer, epRankId_) / layout_->commAivNum;
    return static_cast<uint64_t>(aivId_) * maxPeers + peerIndex;
}

template <A5UrmaParams>
__aicore__ inline void MoeDistributeDispatchV2A5Urma<A5UrmaArgs>::Process()
{
    if (epRankId_ >= epWorldSize_) {
        return;
    }
    const bool isComm = aivId_ < layout_->commAivNum;
    InitCountState(!isComm || IsSerial());

    // 0 号核每次调用更新维测计数，通信不依赖该计数。
    GM_ADDR opCntAddr = windowGM_ + OP_CNT_OFFSET;
    if (aivId_ == 0) {
        WriteStateValue(opCntAddr, ReadStateValue(opCntAddr) + 1);
        if (info_->aivNum > 1 && info_->epWorldSize == 1) {
            WriteStateValue(GetCumSumFlagAddr(), uint64_t{0});
        }
    }

    // 所有核先按各自的 token 范围统计，再按专家列计算跨核前缀和。
    CalExpertCnt();
    if (info_->aivNum > 1) {
        SyncAll<true>();
    }
    // 同一缓存行的前两个字分别记录已完成的计数区和初始化标志。本轮用另一区。
    if (info_->epWorldSize > 1) {
        auto state = statusBuf_.Get<uint64_t>();
        LoadBytes(state, GetCumSumFlagAddr(), 2 * sizeof(uint64_t));
        SyncFunc<HardEvent::MTE2_S>();
        countBank_ = state.GetValue(0) ^ 1U;
        firstUse_ = state.GetValue(1) == 0;
    }
    CalExpertCntPrefix();

    // 弹性缩容后，部分通信核可能没有 peer，仍须参与下方同步。
    const uint32_t remoteNum = epWorldSize_ - 1;
    const uint32_t peers = isComm && aivId_ < remoteNum ? Ceil(remoteNum - aivId_, layout_->commAivNum) : 0;
    if (!isComm) {
        InitSendState();
    } else if (peers != 0) {
        InitCommState(peers);
    }
    if (info_->aivNum > 1) {
        SyncAll<true>();
    }

    // 计数表和各核的槽状态都就绪后，两类核并行工作。
    if (!isComm || (IsSerial() && peers == 0)) {
        PrepareTokenSend();
    } else if (peers != 0) {
        RunCommunication(peers);
    }
    SyncFunc<HardEvent::MTE3_S>();
}

#undef A5UrmaParams
#undef A5UrmaArgs
} // namespace MoeDistributeDispatchV2A5UrmaImpl
#endif
