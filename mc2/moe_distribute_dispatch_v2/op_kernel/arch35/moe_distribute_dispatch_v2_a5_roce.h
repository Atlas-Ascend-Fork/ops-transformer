/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 **/

/*!
 * \file moe_distribute_dispatch_v2_a5_roce.h
 * \brief
 */
#ifndef MOE_DISTRIBUTE_DISPATCH_V2_A5_ROCE_H
#define MOE_DISTRIBUTE_DISPATCH_V2_A5_ROCE_H

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
// This RoCE implementation requires the Ascend 950 Hcomm APIs.
#if ASC_DEVKIT_MAJOR >= 9
#include "basic_api/kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "adv_api/reduce/reduce.h"
#include "adv_api/math/xor.h"
#include "adv_api/reduce/sum.h"
#include "adv_api/hcomm/hcomm.h"
#include "kernel_tiling/kernel_tiling.h"
#include "utils/std/algorithm.h"
#include "../moe_distribute_dispatch_v2_tiling.h"
#include "../moe_distribute_v2_constant.h"
#include "../moe_distribute_dispatch_v2_quant.h"
#include "../moe_distribute_elastic.h"
#include "../moe_distribute_v2_base.h"
#include "../check_winsize.h"
#include "../hccl_context_holder.h"
#include "../mc2_moe_context_holder.h"
#if __has_include("../../common/mc2_kernel_context.h")
#include "../../common/mc2_kernel_context.h"
#include "../../common/mc2_distribute_base.h"
#else
#include "../../../common/op_kernel/mc2_kernel_context.h"
#include "../../../common/op_kernel/mc2_distribute_base.h"
#endif

namespace Mc2Kernel {
constexpr uint64_t SERVER_STATE_ALIGN = 512UL;
constexpr uint64_t SERVER_TOKEN_AREA_OFFSET = SERVER_STATE_ALIGN;
constexpr uint32_t SERVER_ACTIVE_BS_OFFSET = sizeof(uint32_t);
// The first word of the Combine assist header carries the tagged active token count.
constexpr uint32_t ROCE_ASSIST_TOKEN_COUNT_TAG = 0xA5500000U;
constexpr uint32_t INSERT_DATA_STRIDE = 1U;
constexpr uint32_t COMM_COPY_BLOCK = 15U;
constexpr uint32_t FLAG_COPY_BLOCK = 1U;
constexpr uint32_t INSERT_FLAG_STRIDE = 15U;
constexpr uint32_t COMM_FLAG_COPY_STRIDE = 504;
constexpr uint32_t MAX_LOCAL_SEND_BUFFERS = 8U;
constexpr uint32_t ROCE_DATA_STATE_NUM = 2; // RoCE区按dataState_对半分区
constexpr uint32_t ROCE_CHAN_TOKEN = 0U;
constexpr uint32_t ROCE_CHAN_MASK = 1U;
constexpr uint32_t ROCE_COUNT_CORES = 4U;
constexpr uint32_t MAX_ROCE_SENDER_CORES = 8U;
constexpr uint32_t ROCE_MAX_GATHER_CORES = 32U;
constexpr uint32_t MASK_TILE_BLOCKS = 32U;
constexpr uint32_t MASK_TILE_BYTES = MASK_TILE_BLOCKS * SERVER_STATE_ALIGN;
constexpr uint32_t MASK_COUNT_WORD = 1U;
constexpr uint32_t MASK_HISTOGRAM_BINS = 256U;
constexpr uint32_t MASK_EXPERTS_PER_HISTOGRAM = 254U;
constexpr uint32_t ROCE_WQEBB_BYTES = 64U;
constexpr uint32_t FLAG_COMPARE_ALIGN = 256U;
#define FLOAT_OVERFLOW_MODE_CTRL 60
constexpr uint32_t ROCE_VECTOR_COUNT_LIMIT = 128U;
constexpr uint32_t GATHER_WIRE_PREFIX_BLOCKS = 7U;
constexpr uint32_t GATHER_WIRE_FLAG_WORDS = GATHER_WIRE_PREFIX_BLOCKS * UB_ALIGN / sizeof(uint32_t);
constexpr uint32_t GATHER_VECTOR_WORDS = 64U;

#define RoceDispatchTypeClass \
    typename ContextHolder, typename XType, typename ExpandXOutType, int32_t QuantMode, bool IsSmoothScaleExist
#define RoceDispatchTypeFunc ContextHolder, XType, ExpandXOutType, QuantMode, IsSmoothScaleExist

using namespace AscendC;
using namespace MoeDistributeV2Base;
using namespace Mc2Aclnn;

struct RoceMaskWireTile {
    GM_ADDR source;
    GM_ADDR target;
    uint32_t sourceBytes, blocks; // Per card when packing multiple cards in one tile.
    uint32_t cards{1U};
};

struct RoceMaskCountTile {
    uint32_t firstRank, ranks, firstExpert, experts;
    bool fullCards;
};

struct RoceCopyCursor {
    uint32_t nextPair, pairsRead, pair, ordinal, count, destination;
    GM_ADDR sourceBase{nullptr};
};

static __aicore__ inline void CopyGatherWireTailVf(__local_mem__ uint32_t* destination, __local_mem__ uint32_t* source,
                                                   uint32_t kLane, uint32_t scaleLane, uint32_t k, float scale)
{
    Reg::RegTensor<uint32_t> values, lanes, kValues;
    Reg::RegTensor<float> scaleValues;
    Reg::MaskReg full = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg kMask, scaleMask;
    Reg::DataCopy(values, source);
    Reg::DataCopy(destination, values, full);
    Reg::DataCopy(values, source + GATHER_VECTOR_WORDS);
    Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(lanes), int32_t(0));
    Reg::Compares<uint32_t, CMPMODE::EQ>(kMask, lanes, kLane, full);
    Reg::Compares<uint32_t, CMPMODE::EQ>(scaleMask, lanes, scaleLane, full);
    Reg::Duplicate(kValues, k, full);
    Reg::Duplicate(scaleValues, scale, full);
    Reg::Select(values, kValues, values, kMask);
    Reg::Select(values, reinterpret_cast<Reg::RegTensor<uint32_t>&>(scaleValues), values, scaleMask);
    Reg::DataCopy(destination + GATHER_VECTOR_WORDS, values, full);
}

static __aicore__ inline void PrefixCountsVf(__local_mem__ uint32_t* status, uint32_t count, uint32_t base)
{
    Reg::RegTensor<uint32_t> values, laneIds, shiftedIds, shiftedValues, sum, zeros, carry;
    Reg::MaskReg full = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg active;
    Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(laneIds), int32_t(0));
    Reg::Duplicate(zeros, 0U, full);
    for (uint32_t offset = 0U; count != 0U; offset += 64U) {
        const uint32_t blockCount = count < 64U ? count : 64U;
        Reg::MaskReg tail = Reg::UpdateMask<uint32_t>(count);
        Reg::DataCopy(values, status + offset);
        for (uint32_t distance = 1U; distance < 64U; distance <<= 1U) {
            Reg::Compares<uint32_t, CMPMODE::GE>(active, laneIds, distance, full);
            Reg::Adds(shiftedIds, laneIds, uint32_t(0U - distance), full);
            Reg::Select(shiftedIds, shiftedIds, zeros, active);
            Reg::Gather(shiftedValues, values, shiftedIds);
            Reg::Add(sum, values, shiftedValues, full);
            Reg::Select(values, sum, values, active);
        }
        if (offset == 0U) {
            Reg::Adds(values, values, base, full);
        } else {
            Reg::Add(values, values, carry, full);
        }
        Reg::DataCopy(status + offset, values, tail);
        if (count != 0U) {
            Reg::Duplicate(shiftedIds, blockCount - 1U, full);
            Reg::Gather(carry, values, shiftedIds);
        }
    }
}

static __aicore__ inline void GatherCountRowsVf(__local_mem__ uint32_t* rows, __local_mem__ uint32_t* status,
                                                uint32_t firstRow, uint32_t count)
{
    Reg::RegTensor<uint32_t> laneIds, indices, values;
    Reg::MaskReg full = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(laneIds), int32_t(0));
    // Reg Gather uses element indices; each received count header occupies eight words.
    Reg::Add(indices, laneIds, laneIds, full);
    Reg::Add(indices, indices, indices, full);
    Reg::Add(indices, indices, indices, full);
    Reg::Adds(indices, indices, firstRow * uint32_t(UB_ALIGN / sizeof(uint32_t)) + MASK_COUNT_WORD, full);
    for (uint32_t offset = 0U; count != 0U; offset += 64U) {
        Reg::MaskReg tail = Reg::UpdateMask<uint32_t>(count);
        Reg::Gather(values, rows, indices, tail);
        Reg::DataCopy(status + offset, values, tail);
        Reg::Adds(indices, indices, 64U * uint32_t(UB_ALIGN / sizeof(uint32_t)), full);
    }
}

static __aicore__ inline void SumCountValuesVf(__local_mem__ uint32_t* status, __local_mem__ uint32_t* output,
                                               uint32_t count)
{
    Reg::RegTensor<uint32_t> values, sum, total;
    uint32_t oneWord = 1U;
    Reg::MaskReg one = Reg::UpdateMask<uint32_t>(oneWord);
    Reg::Duplicate(total, 0U, one);
    for (uint32_t offset = 0U; count != 0U; offset += 64U) {
        Reg::MaskReg tail = Reg::UpdateMask<uint32_t>(count);
        Reg::DataCopy(values, status + offset);
        Reg::ReduceSum(sum, values, tail);
        Reg::Add(total, total, sum, one);
    }
    Reg::DataCopy(output, total, one);
}

static __aicore__ inline void CheckFlagSequenceVf(__local_mem__ uint32_t* flags, __local_mem__ uint32_t* matches,
                                                  uint32_t count, uint64_t sequence)
{
    Reg::RegTensor<uint32_t> values, laneIds, parity, ones, zeros, low, high, expected, selected, result;
    Reg::MaskReg full = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    uint32_t words = count * 2U;
    Reg::MaskReg tail = Reg::UpdateMask<uint32_t>(words);
    Reg::MaskReg even, equal;
    Reg::DataCopy(values, flags);
    Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(laneIds), int32_t(0));
    Reg::Duplicate(ones, 1U, full);
    Reg::Duplicate(zeros, 0U, full);
    Reg::And(parity, laneIds, ones, full);
    Reg::Compares<uint32_t, CMPMODE::EQ>(even, parity, 0U, full);
    Reg::Duplicate(low, static_cast<uint32_t>(sequence), full);
    Reg::Duplicate(high, static_cast<uint32_t>(sequence >> 32U), full);
    Reg::Select(expected, low, high, even);
    Reg::Compare<uint32_t, CMPMODE::EQ>(equal, values, expected, tail);
    Reg::Select(selected, ones, zeros, equal);
    Reg::ReduceSum(result, selected, tail);
    uint32_t oneWord = 1U;
    Reg::MaskReg output = Reg::UpdateMask<uint32_t>(oneWord);
    Reg::DataCopy(matches, result, output);
}

template <RoceDispatchTypeClass>
class MoeDistributeDispatchV2Roce {
public:
    using XInType = typename std::conditional<
        (Std::IsSame<XType, fp4x2_e2m1_t>::value) || (Std::IsSame<XType, fp4x2_e1m2_t>::value), uint8_t, XType>::type;
    using XOutType = typename std::conditional<(Std::IsSame<ExpandXOutType, fp4x2_e2m1_t>::value) ||
                                                   (Std::IsSame<ExpandXOutType, fp4x2_e1m2_t>::value),
                                               uint8_t, ExpandXOutType>::type;
    using XCommInType = XOutType;
    using XCommOutType = XOutType;
    __aicore__ inline MoeDistributeDispatchV2Roce(){};
    __aicore__ inline void Init(GM_ADDR mc2Context, GM_ADDR x, GM_ADDR expertIds, GM_ADDR scales, GM_ADDR xActiveMask,
                                GM_ADDR expertScales, GM_ADDR elasticInfo, GM_ADDR expandXOut, GM_ADDR dynamicScalesOut,
                                GM_ADDR expandIdxOut, GM_ADDR expertTokenNumsOut, GM_ADDR sendCountsOut,
                                GM_ADDR expandScalesOut, GM_ADDR workspaceGM,
                                const MoeDistributeDispatchV2Info* dispatchV2Info);
    __aicore__ inline void Process();

private:
    __aicore__ inline void InitRecieveTilingContext(const MoeDistributeDispatchV2Info* dispatchV2Info);
    __aicore__ inline void InitCommInfo(GM_ADDR mc2Context);
    __aicore__ inline void ConfigureRoleCores();
    __aicore__ inline void InitComputeInfo();
    __aicore__ inline void InitSetWindows(const MoeDistributeDispatchV2Info* dispatchV2Info);
    __aicore__ inline void InitExtraInfo();
    __aicore__ inline void InitMaskInfo();
    __aicore__ inline void CalcSplitRange(uint32_t totalCnt, uint32_t coreNum, uint32_t relativeId, uint32_t& startIdx,
                                          uint32_t& endIdx, uint32_t& perCnt);
    __aicore__ inline void SplitToCore(uint32_t curSendCnt, uint32_t startAivId, uint32_t curUseAivNum,
                                       uint32_t& startTokenId, uint32_t& endTokenId, uint32_t& sendTokenNum);
    __aicore__ inline void InitMaskReSource();
    __aicore__ inline void TokenActiveMaskCal();
    __aicore__ inline void ExpertActiveMaskCal();
    __aicore__ inline void ApplyExpertMask(LocalTensor<int32_t> expertIds, LocalTensor<bool> expertMask,
                                           LocalTensor<half> halfMask, LocalTensor<int32_t> intMask, uint32_t count);
    __aicore__ inline void CalTokenMask();
    __aicore__ inline void CalExpertSendMask();
    __aicore__ inline void CountSourceExperts(uint32_t first, uint32_t count, LocalTensor<uint32_t>& rows);
    __aicore__ inline void InitCalCumSumBuffer(bool forward);
    __aicore__ inline void ForwardMasksOnCopyCore(uint32_t relativeCore);
    __aicore__ inline uint32_t GetCumSum();
    __aicore__ inline void CalRecvAndSetFlag();
    __aicore__ inline void SetExpertTokenNums();
    __aicore__ inline void SetOwnedExpertTokenNums(uint32_t prefix);
    __aicore__ inline bool OwnsCompleteExpertRows() const;
    __aicore__ inline void PrepareMaskServer(uint32_t server, uint32_t cardsPerTile, uint32_t tilesPerCard,
                                             uint32_t tiles);
    __aicore__ inline void InitMaskFlagBuffer(uint32_t flagOffset);
    __aicore__ inline void InitMaskWireFlags(uint32_t flagOffset);
    __aicore__ inline void ReadSourceMaskTile(const RoceMaskWireTile& tile, LocalTensor<uint8_t>& wire);
    __aicore__ inline RoceMaskWireTile GetSenderMaskTile(GM_ADDR source, GM_ADDR staging, uint32_t item,
                                                         uint32_t cardsPerTile, uint32_t tilesPerCard);
    __aicore__ inline void ReadMaskRows(GM_ADDR wire, uint64_t offset, uint32_t bytes, LocalTensor<uint8_t>& rows);
    __aicore__ inline void ForwardMaskTile(const RoceMaskWireTile& tile, uint32_t slot);
    __aicore__ inline RoceMaskWireTile GetForwardMaskTile(uint32_t server, uint32_t firstRank, uint32_t item);
    __aicore__ inline void PrefetchMaskFlags(const RoceMaskWireTile& tile, uint32_t slot);
    __aicore__ inline RoceMaskCountTile GetCountTile(uint32_t item);
    __aicore__ inline RoceMaskWireTile GetCountWireTile(const RoceMaskCountTile& tile);
    __aicore__ inline bool IssueCountTile(uint32_t item, uint32_t total);
    __aicore__ inline uint32_t GetCountRowFlagBlocks(const RoceMaskCountTile& tile, uint32_t& firstBlock);
    __aicore__ inline void PrefetchCountFlags(const RoceMaskCountTile& tile, uint32_t slot);
    __aicore__ inline bool TestCountFlags(const RoceMaskCountTile& tile, uint32_t slot);
    __aicore__ inline void IssueSenderMask(const RoceMaskWireTile& tile, uint32_t slot);
    __aicore__ inline void ForwardMaskServer(uint32_t server, uint32_t firstRank, uint32_t endRank);
    __aicore__ inline bool IssueForwardMask(uint32_t server, uint32_t firstRank, uint32_t item, uint32_t total);
    __aicore__ inline void SplitRemoteMaskWork(uint32_t& firstServer, uint32_t& endServer, uint32_t& firstRank,
                                               uint32_t& endRank);
    __aicore__ inline void DistributeExpertMasks();
    __aicore__ inline void ReadReceiveMaskTile(const RoceMaskCountTile& tile, LocalTensor<uint32_t>& rows);
    __aicore__ inline uint32_t ReadReceiveCounts(const RoceMaskCountTile& tile, LocalTensor<uint32_t>& rows);
    __aicore__ inline void PublishCountReady(uint32_t total);
    __aicore__ inline void CollectReceiveCounts();
    __aicore__ inline void CalCumSum();
    template <typename T, bool disableL2 = false>
    __aicore__ inline void ReadDataFromWindows(GM_ADDR dataAddr, uint32_t blockCnt, LocalTensor<T>& xInTensor);
    template <typename T, bool disableL2 = false>
    __aicore__ inline void WriteDataToWinOut(LocalTensor<T>& xOutTensor, LocalTensor<T>& xTempTensor, GM_ADDR rankGM,
                                             uint32_t blockCnt);
    template <bool isContinueWait>
    __aicore__ inline bool WaitFlag(GM_ADDR flagAddr, LocalTensor<uint64_t> flagInLTTensor, uint32_t srcStride,
                                    uint32_t waitNum);
    __aicore__ inline uint32_t GetFlagCheckBufferSize(uint32_t flagNum);
    __aicore__ inline bool CheckFlagBySequence(LocalTensor<uint64_t> flagTensor, uint32_t flagNum);
    __aicore__ inline void CalServerSplitCore(uint32_t serverNum, uint32_t startAivId, uint32_t useAivNum,
                                              uint32_t& startServerId, uint32_t& endServerId, uint32_t& useAivPerServer,
                                              uint32_t& firstAivId);
    __aicore__ inline void InitQuantBuffers();
    __aicore__ inline void FinishQuantMetadata(LocalTensor<XCommInType>& output, uint32_t token, uint32_t slot);
    __aicore__ inline void QuantAllTokens();
    __aicore__ inline LocalTensor<uint32_t> InitGatherTokenBuffer();
    __aicore__ inline void PrefetchGatherHeader(uint32_t server);
    __aicore__ inline uint32_t WaitStatusFlag(uint32_t serverIdx, LocalTensor<uint32_t>& tokenCntTensor);
    __aicore__ inline void FillKAndScale(LocalTensor<XOutType>& xOutTensor, uint32_t k, float expertScale);
    __aicore__ inline void ProcessToken(LocalTensor<XCommInType>& xInTensor, GM_ADDR rankGM, uint32_t topKIndex,
                                        float expertScale, uint32_t sourceRank, uint32_t tokenId);
    __aicore__ inline bool IsInSameServer(uint32_t targetRankId);
    __aicore__ inline void QuantCleanTensor(LocalTensor<XInType>& tokenData);
    __aicore__ inline void StoreTokenBitmap(uint32_t serverIdx, uint32_t tokenId, uint32_t bitmap,
                                            uint32_t tokenStride);
    template <bool FixedLayout>
    __aicore__ inline void SendToExpertRoutes(LocalTensor<XCommInType>& recvTmpTensor, uint32_t serverIdx,
                                              uint32_t tokenStride, uint32_t bufferIndex);
    __aicore__ inline void SendToExpert(LocalTensor<XCommInType>& recvTmpTensor, uint32_t serverIdx,
                                        uint32_t tokenStride, uint32_t bufferIndex);
    __aicore__ inline void WaitToken(uint32_t tokenCnt, uint32_t serverIdx, uint32_t startTokenIdx,
                                     uint32_t tokenStride);
    __aicore__ inline uint64_t GetCombineServerInfoOffset(uint32_t serverIdx) const;
    __aicore__ inline void GatherServerTokens(uint32_t serverIdx, uint32_t firstAivId, uint32_t useAivPerServer,
                                              LocalTensor<uint32_t>& serverFlagTensor);
    __aicore__ inline void GatherTokenFrRemote();
    __aicore__ inline void GatherBs32Pair(uint32_t lane);
    __aicore__ inline uint32_t ReadGatherActiveTokens(GM_ADDR header);
    __aicore__ inline void IssueGatherPairInput(GM_ADDR address, uint32_t slot);
    __aicore__ inline void ConsumeGatherPairInput(uint32_t server, uint32_t slot);
    __aicore__ inline void HcclTokenDispatch();
    __aicore__ inline LocalTensor<uint8_t> InitSenderBuffers();
    __aicore__ inline void PublishLocalServerHeader();
    template <bool SendMask, bool SendToken>
    __aicore__ inline void SubmitServerBatch(uint32_t server, GM_ADDR source, LocalTensor<uint8_t> storage);
    __aicore__ inline void ReadTokenData(uint32_t tokenIndex, LocalTensor<XInType>& tokenData, bool reuse);
    __aicore__ inline void QuantToken(LocalTensor<XInType>& xInTensor, LocalTensor<XCommInType>& xOutTensor,
                                      uint32_t slot);
    __aicore__ inline void WriteToken(uint32_t tokenIndex, LocalTensor<XCommInType>& xOutTensor, uint32_t slot);
    __aicore__ inline uint32_t InitLocalCopyBuffer(uint32_t firstPair, uint32_t endPair);
    __aicore__ inline void WaitCumSumFlag(uint32_t firstPair, uint32_t endPair);
    __aicore__ inline void WaitAndFormatOutput(RoceCopyCursor& cursor, uint32_t end, uint32_t active,
                                               uint32_t tokenCount);
    __aicore__ inline void InitCopyTokenIndices();
    __aicore__ inline void BuildCopyTokenIds(uint32_t slot);
    __aicore__ inline bool IssueCopyPair(uint32_t& pair, uint32_t end, uint32_t slot);
    __aicore__ inline GM_ADDR GetCopyPairBase(uint32_t pair);
    __aicore__ inline void SubmitCopyFlag(GM_ADDR sourceBase, uint32_t ordinal, uint32_t destination, uint32_t slot);
    __aicore__ inline bool IssueCopyToken(uint32_t slot, uint32_t queueSlot);
    __aicore__ inline void LoadNextCopyPair(RoceCopyCursor& cursor, uint32_t end);
    __aicore__ inline void PrefetchCopyTokens(RoceCopyCursor& cursor, uint32_t end, uint32_t active, uint32_t slots);
    __aicore__ inline void PrefetchCurrentCopyTokens(RoceCopyCursor& cursor, uint32_t slots);
    __aicore__ inline void CopyExpertPairs(uint32_t first, uint32_t end, uint32_t active, uint32_t tokens);
    __aicore__ inline void CopyOut(LocalTensor<XOutType> tokenTensor, uint32_t dstPosition, uint32_t tokenCount);
    __aicore__ inline void LocalWindowCopy();
    __aicore__ inline void InitMaskWorkspace(const MoeDistributeDispatchV2Info* dispatchV2Info);

    __aicore__ inline GM_ADDR GetRoceDispatchAddr(GM_ADDR roceBufferBase) const
    {
        return roceBufferBase + static_cast<uint64_t>(dataState_) * roceStateCapacity_;
    }

    // 以下地址均以GetRoceDispatchAddr返回的当前半区起点为基准；serverId须小于serverNum_。
    __aicore__ inline GM_ADDR GetRoceMaskSendAddr(GM_ADDR dispatchBase, uint32_t targetServerId) const
    {
        return dispatchBase + static_cast<uint64_t>(serverNum_) * SERVER_STATE_ALIGN +
               static_cast<uint64_t>(targetServerId) * maskSlotBytes_;
    }

    // 接收区按 source server 索引：框间只有与本地同 localIndex 的远端卡会发给本卡，
    // 一个 server 只需一个接收槽，容量按本卡单次最多发送的 token 数(axisMaxBS_)计算。
    __aicore__ inline GM_ADDR GetRoceReceiveAddr(GM_ADDR dispatchBase, uint32_t sourceServerId) const
    {
        return dispatchBase + roceSendAreaSize_ + static_cast<uint64_t>(sourceServerId) * roceReceiveSlotSize_;
    }

    __aicore__ inline GM_ADDR GetRoceMaskReceiveAddr(GM_ADDR dispatchBase, uint32_t sourceServerId) const
    {
        return GetRoceReceiveAddr(dispatchBase, sourceServerId) + SERVER_TOKEN_AREA_OFFSET +
               static_cast<uint64_t>(axisMaxBS_) * serverRecordAlignLen_;
    }

    // server的RoCE注册区首地址：本地项为本卡，远端项为同localIndex的对端卡
    __aicore__ inline GM_ADDR GetRoceBaseByServerId(uint32_t serverIndex) const
    {
        return reinterpret_cast<GM_ADDR>(ctx_.GetRoceBufferByServerId(serverIndex));
    }

    __aicore__ inline GM_ADDR GetWindAddrByRankId(const int32_t rankId)
    {
        return ctx_.GetWindAddrByRankId(rankId, epRankIdOriginal_) + winDataSizeOffsetEp_;
    }

    __aicore__ inline GM_ADDR GetWindStateAddrByRankId(const int32_t rankId)
    {
        return ctx_.GetWindStateAddrByRankId(rankId, epRankIdOriginal_) + dataState_ * WIN_STATE_OFFSET;
    }

    __aicore__ inline void InitPrefetchBuffers(uint32_t offset, uint32_t depth, uint32_t slotBytes);
    __aicore__ inline void ReleasePrefetchBuffers();
    template <uint32_t srcStride = COMM_FLAG_COPY_STRIDE>
    __aicore__ inline void SubmitPrefetchedFlag(uint32_t slot, GM_ADDR address, uint32_t count);
    template <uint32_t srcStride = COMM_FLAG_COPY_STRIDE>
    __aicore__ inline bool TestPrefetchedFlag(uint32_t slot, GM_ADDR address, uint32_t count);
    __aicore__ inline void IssueQuantInput(uint32_t token, uint32_t slot, bool reuse);
    __aicore__ inline bool IssueGatherInput(GM_ADDR source, uint32_t index, uint32_t total, uint32_t first,
                                            uint32_t stride, bool local);
    GlobalTensor<XInType> xGMTensor_;
    GlobalTensor<int32_t> expertIdsGMTensor_;
    GlobalTensor<float> scalesGMTensor_;
    GlobalTensor<float> expertScalesGMTensor_;
    GlobalTensor<float> expandScalesOutGMTensor_;
    GlobalTensor<int64_t> expertTokenNumsOutGMTensor_;
    GlobalTensor<bool> xActiveMaskGMTensor_;
    GlobalTensor<int32_t> expandIdxGMTensor_;
    GlobalTensor<uint32_t> combineServerInfoGMTensor_;
    GlobalTensor<uint32_t> selfDataStatusGMTensor_;

    LocalTensor<int32_t> expertIdsTensor_;
    LocalTensor<int32_t> statusTensor_;
    LocalTensor<uint64_t> copyStatusTensor_;
    LocalTensor<uint32_t> combineBitmapTensor_;
    LocalTensor<bool> expertMaskInputTensor_;
    LocalTensor<uint64_t> commFlagTensor_;
    LocalTensor<int32_t> sendCntTensor_;
    LocalTensor<uint32_t> pendingTokenIds_;

    LocalTensor<int64_t> tokenNumBuf_;
    LocalTensor<uint64_t> sumCoreBuf_;
    LocalTensor<uint64_t> sumLocalBuf_;
    LocalTensor<uint64_t> countReadyBuf_;
    LocalTensor<XCommInType> tokenDataBuf_;
    LocalTensor<bool> quantExpertMaskBuf_;
    LocalTensor<uint8_t> quantExpertMaskScratchBuf_;
    LocalTensor<uint8_t> dstExpBuf_;
    LocalTensor<uint8_t> subExpBuf_;
    LocalTensor<uint8_t> gatherMaskBuf_;
    LocalTensor<XCommInType> gatherPacketBuf_;
    LocalTensor<uint64_t> flagPrefetchBuf_;
    uint32_t flagPrefetchDepth_{0};
    uint32_t flagSlotWords_{0};
    uint32_t gatherPacketSlot_{0};
    bool gatherBs32Pair_{false};
    bool dedicatedMaskForward_{false};
    bool fastGatherPack_{false};
    uint32_t quantBufferNum_{0};
    uint32_t gatherPacketBufferNum_{0};
    uint32_t gatherInputBufferNum_{0};
    uint32_t copyBufferNum_{0};
    uint32_t copyPairs_[MAX_LOCAL_SEND_BUFFERS];
    GM_ADDR copyTokenSources_[MAX_LOCAL_SEND_BUFFERS];
    uint32_t copyFlagPositions_[MAX_LOCAL_SEND_BUFFERS];
    uint32_t copyPayloadPositions_[MAX_LOCAL_SEND_BUFFERS];
    bool copyFlagActive_[MAX_LOCAL_SEND_BUFFERS];
    uint32_t countMaskBufferNum_{0};
    uint32_t senderMaskBufferNum_{0};
    LocalTensor<uint8_t> senderMaskBuf_;
    LocalTensor<uint32_t> pendingTokenBuf_;
    LocalTensor<uint8_t> localCopyMaskBuf_;
    LocalTensor<uint32_t> localCopyIndexBuf_;
    LocalTensor<uint16_t> expertFreqBuf_;
    LocalTensor<XOutType> copyTokenBuf_;

    LocalTensor<uint8_t> inputBuf_;
    LocalTensor<uint8_t> countMaskBuf_;
    LocalTensor<XCommInType> quantPacketBuf_;

    GM_ADDR expandXOutGM_;
    GM_ADDR sendCountsOutGM_;
    GM_ADDR windowGM_;
    GM_ADDR statusDataSpaceGm_;

    GM_ADDR workspaceGM_;
    GM_ADDR countReadyGM_;
    uint64_t maskAreaOffset_{0};
    GM_ADDR rawMaskGM_;
    uint32_t maskBytes_{0};
    uint32_t maskCardPayloadBytes_{0};
    uint32_t maskCardBytes_{0};
    uint32_t copyPrefixStart_{0};
    uint64_t expertTokenStride_{0};

    uint32_t axisBS_{0};
    uint32_t axisMaxBS_{0};
    uint32_t combineBitmapTokenNum_{0};
    uint32_t axisH_{0};
    uint32_t axisK_{0};
    uint32_t aivNum_{0};
    uint32_t epWorldSize_{0};
    uint32_t epWorldSizeOriginal_{0};
    int32_t epRankId_{0};
    int32_t serverId_{0};          // 当前卡所在server编号
    int32_t rankSizePerServer_{0}; // 一个server内的rank数 epWorldSize_ -> rankSizePerServer_
    int32_t epRankIdOriginal_{0};
    uint32_t aivId_{0}; // aiv id
    uint32_t moeExpertNum_{0};
    uint32_t globalBS_{0};
    uint32_t moeExpertNumPerRank_{0};
    uint32_t startRankId_{0}; // 当前server的起始卡号 全局编号
    uint32_t expertNumInServer_{0}; // 当前server中共享专家副本数 + moe专家数 totalExpertNum_ -> expertNumInServer_
    uint32_t hOutSize_{0};
    uint32_t hAlignSize_{0};
    uint32_t hCommuSize_{0};
    uint32_t serverTripleOffset_{0};       // server窗记录：srcRank/tokenIndex起始，int32元素偏移
    uint32_t serverExpertIdsOffset_{0};    // server窗记录：expertIds列表起始，int32元素偏移
    uint32_t serverExpertScalesOffset_{0}; // server窗记录：expertScales起始，float元素偏移
    uint32_t serverRecordLen_{0};          // server窗单条记录字节长度（数据+三元组+元数据）
    uint32_t serverRecordBlockCnt_{0};     // server窗单条记录480B块数（写窗/等flag用）
    uint32_t serverRecordAlignLen_{0};     // server窗单条记录512B对齐后长度（记录槽位步长）
    uint64_t maskSlotBytes_{0};            // Registered mask staging bytes per destination server.
    uint64_t roceSendAreaSize_{0};         // Header and mask staging, separate from receive slots.
    uint64_t roceReceiveSlotSize_{0};      // One source server: header, fixed token slots and mask wire.
    uint64_t roceBufferSize_{0};           // RoCE注册区容量，取自context(与URMA窗口winSize同语义)
    uint64_t roceStateCapacity_{0};        // RoCE单个0/1半区容量=roceBufferSize_/ROCE_DATA_STATE_NUM
    uint32_t dataState_{0};
    uint64_t opSequence_{0}; // 本轮绝对轮次R(win状态块opCnt+1，InitWinState维护)，通信flag统一使用
    uint32_t axisBsAlignSize_{0};
    uint32_t activeMaskBsCnt_{0};
    uint64_t winDataSizeOffsetEp_{0};
    bool isTokenMaskFlag_ = false;
    bool isExpertMaskFlag_ = false;
    uint64_t totalWinSizeEp_{0};
    uint32_t expertTokenNumsType_{1};
    int32_t expertIdsCnt_{0};
    int32_t tokenQuantAlign_{0};
    uint32_t rscvStatusNum_{0};
    uint32_t startStatusIndex_{0};
    uint32_t endStatusIndex_{0};
    uint32_t recStatusNumPerCore_{0};
    uint32_t maxSize_{0};
    uint32_t blockCntPerTokenToExpert_{0};
    uint32_t maxBlockCnt_{0};
    uint32_t serverNum_{0};
    uint32_t hScaleIdxSize_{0};
    uint32_t tokenAlign_{0};
    uint32_t expertScaleAlign_{0};
    uint32_t scaleInBytes_{0};
    uint32_t scaleOutBytes_{0};
    uint32_t aivUsedCumSum_{0};
    uint32_t aivUsedRemotComm_{0}; // 用于专门框间通信的aiv数
    uint32_t aivUsedGather_{0};
    uint32_t copyInAxisH_{0};
    uint32_t copyOutAxisH_{0};

    AscendC::Hcomm<COMM_PROTOCOL_ROCE> hcomm_; // 框间RoCE通信对象
    ContextHolder ctx_;
    MoeDistributeDispatchV2Quant<XInType, ExpandXOutType, XOutType, QuantMode, IsSmoothScaleExist> quantInst_;
};

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitRecieveTilingContext(
    const MoeDistributeDispatchV2Info* dispatchV2Info)
{
    InitMaskWorkspace(dispatchV2Info);

    aivId_ = GetBlockIdx();

    totalWinSizeEp_ = static_cast<uint64_t>(dispatchV2Info->totalWinSizeEp);
    epRankId_ = dispatchV2Info->epRankId;
    epRankIdOriginal_ = dispatchV2Info->epRankId;
    quantBufferNum_ = dispatchV2Info->roceQuantBufferNum;
    gatherPacketBufferNum_ = dispatchV2Info->roceGatherBufferNum;
    gatherInputBufferNum_ = gatherPacketBufferNum_;
    copyBufferNum_ = dispatchV2Info->roceCopyBufferNum;
    countMaskBufferNum_ = dispatchV2Info->roceCountMaskBufferNum;
    senderMaskBufferNum_ = dispatchV2Info->roceSenderMaskBufferNum;
    axisBS_ = dispatchV2Info->bs;
    axisH_ = dispatchV2Info->h;
    epWorldSizeOriginal_ = dispatchV2Info->epWorldSize;
    epWorldSize_ = dispatchV2Info->epWorldSize;
    moeExpertNum_ = dispatchV2Info->moeExpertNum;
    globalBS_ = dispatchV2Info->globalBs;
    scaleInBytes_ = dispatchV2Info->scalesCol * dispatchV2Info->scalesTypeSize; // 量化使用
    isTokenMaskFlag_ = dispatchV2Info->isTokenMask;
    isExpertMaskFlag_ = dispatchV2Info->isExpertMask;
    expertTokenNumsType_ = dispatchV2Info->expertTokenNumsType;
    axisK_ = dispatchV2Info->k;
    aivNum_ = dispatchV2Info->aivNum;
    copyInAxisH_ = axisH_;
    copyOutAxisH_ = axisH_;
    if constexpr (Std::IsSame<ExpandXOutType, fp4x2_e2m1_t>::value ||
                  Std::IsSame<ExpandXOutType, fp4x2_e1m2_t>::value) {
        copyOutAxisH_ = Ceil(axisH_, FP4_ELEMS_PER_BYTE); // 这里按照Int8进行搬运
    }
    if constexpr (Std::IsSame<XType, fp4x2_e2m1_t>::value || Std::IsSame<XType, fp4x2_e1m2_t>::value) {
        copyInAxisH_ = Ceil(axisH_, FP4_ELEMS_PER_BYTE); // 这里按照Int8进行搬运
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitMaskWorkspace(
    const MoeDistributeDispatchV2Info* dispatchV2Info)
{
    const auto& info = *dispatchV2Info;
    maskBytes_ = Align32(Ceil(info.globalBs / info.epWorldSize * info.k, BITS_PER_BYTE));
    maskCardPayloadBytes_ = info.moeExpertNum / info.epWorldSize * (UB_ALIGN + maskBytes_);
    maskCardBytes_ = Ceil(maskCardPayloadBytes_, SPLIT_BLOCK_DATA_SIZE) * SERVER_STATE_ALIGN;
    rawMaskGM_ = workspaceGM_;
    countReadyGM_ = rawMaskGM_ + static_cast<uint64_t>(info.moeExpertNum) * (UB_ALIGN + maskBytes_);
    const uint64_t rawTokenBytes = Align32(static_cast<uint64_t>(info.h) * sizeof(half));
    expertTokenStride_ =
        (rawTokenBytes + 2U * UB_ALIGN + SPLIT_BLOCK_DATA_SIZE - 1U) / SPLIT_BLOCK_DATA_SIZE * SERVER_STATE_ALIGN;
    const uint64_t expertCapacity = AscendC::Std::max(1U, info.moeExpertNum / info.epWorldSize);
    maskAreaOffset_ = static_cast<uint64_t>(info.globalBs / info.epWorldSize) * info.epWorldSize * expertCapacity *
                      expertTokenStride_;
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitCommInfo(GM_ADDR mc2Context)
{
    ctx_.InitAndCheck(mc2Context, epWorldSize_, totalWinSizeEp_, nullptr, expandXOutGM_);
    uint32_t epRankIdHccl = ctx_.GetEpRankId();
    statusDataSpaceGm_ = ctx_.GetStatusDataSpaceGm();
    selfDataStatusGMTensor_.SetGlobalBuffer(
        reinterpret_cast<__gm__ uint32_t*>(statusDataSpaceGm_ + DISPATCH_STATE_WIN_OFFSET + aivId_ * WIN_ADDR_ALIGN));
    LocalTensor<uint32_t> dataStateTensor(TPosition::VECCALC, 0U, UB_ALIGN / sizeof(uint32_t));
    dataState_ = InitWinState<true>(selfDataStatusGMTensor_, epRankIdHccl, ctx_.GetEpWorldSize(), epRankIdOriginal_,
                                    moeExpertNum_, epWorldSizeOriginal_, globalBS_, dataStateTensor);
    // Protect the state writeback before MTE2 reuses the same UB address for expert IDs.
    DispatchSync<HardEvent::MTE3_MTE2, true>();
    opSequence_ = dataStateTensor.ReinterpretCast<uint64_t>().GetValue(OP_CNT_POSUL);
    rankSizePerServer_ = ctx_.GetRankNumPerUbDomain();
    serverNum_ = epWorldSize_ / rankSizePerServer_;
    ConfigureRoleCores();
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ConfigureRoleCores()
{
    aivUsedCumSum_ = ROCE_COUNT_CORES;
    aivUsedRemotComm_ = AscendC::Std::min(serverNum_, MAX_ROCE_SENDER_CORES);
    aivUsedGather_ = aivNum_ - aivUsedRemotComm_ - aivUsedCumSum_;
    if constexpr (ROCE_MAX_GATHER_CORES != 0U) {
        aivUsedGather_ = AscendC::Std::min(aivUsedGather_, ROCE_MAX_GATHER_CORES);
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitComputeInfo()
{
    axisMaxBS_ = globalBS_ / epWorldSizeOriginal_;
    combineBitmapTokenNum_ = Align32(axisMaxBS_ * sizeof(uint32_t)) / sizeof(uint32_t);
    moeExpertNumPerRank_ = moeExpertNum_ / epWorldSize_;
    serverId_ = epRankId_ / rankSizePerServer_;
    startRankId_ = serverId_ * rankSizePerServer_;
    expertNumInServer_ = rankSizePerServer_ * moeExpertNumPerRank_;
    expertIdsCnt_ = axisBS_ * axisK_;
    rscvStatusNum_ = epWorldSize_ * moeExpertNumPerRank_;
    dedicatedMaskForward_ = serverNum_ == 2U && rankSizePerServer_ == 16U && axisMaxBS_ == 32U &&
                            maskBytes_ == UB_ALIGN && moeExpertNumPerRank_ == 12U &&
                            aivNum_ >= 2U * aivUsedCumSum_ + aivUsedRemotComm_ + aivUsedGather_;
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitSetWindows(
    const MoeDistributeDispatchV2Info* dispatchV2Info)
{
#if defined(ASCENDC_OOM) && ASCENDC_OOM == 1
    for (int tempepRankId = 0; tempepRankId < epWorldSize_; tempepRankId++) {
        OOMCheckAddrRange<XOutType>(reinterpret_cast<__gm__ XOutType*>(GetWindAddrByRankId(tempepRankId)),
                                    totalWinSizeEp_);
        OOMCheckAddrRange<float>(reinterpret_cast<__gm__ float*>(GetWindStateAddrByRankId(tempepRankId)), STATE_SIZE);
    }
#endif
    winDataSizeOffsetEp_ = dataState_ * (totalWinSizeEp_ / 2) + dispatchV2Info->roceDispatchOffset;
    windowGM_ = GetWindAddrByRankId(epRankIdOriginal_);
#if defined(ASCENDC_OOM) && ASCENDC_OOM == 1
    GlobalTensor<XOutType> winDouble;
    winDouble.SetGlobalBuffer(reinterpret_cast<__gm__ XOutType*>(windowGM_));
    winDouble.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    OOMCheckAddrRange<XOutType>((__gm__ XOutType*)(winDouble.GetPhyAddr()), totalWinSizeEp_);
#endif
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitExtraInfo()
{
    hOutSize_ = copyOutAxisH_ * sizeof(XOutType);
    quantInst_.QuantInit(hAlignSize_, hOutSize_, scaleInBytes_, tokenQuantAlign_, hScaleIdxSize_, scaleOutBytes_,
                         axisH_);
    if constexpr (QuantMode == MX_QUANT || QuantMode == MX_QUANT_CLIP) {
        // MX loads two vector registers (256 FP16/BF16 elements) even on the last iteration.
        hAlignSize_ = Align256(axisH_) * sizeof(XInType);
    }
    hScaleIdxSize_ = Align32(hScaleIdxSize_);
    expertScaleAlign_ = hScaleIdxSize_ / sizeof(uint32_t);
    tokenAlign_ = hScaleIdxSize_ + UB_ALIGN;
    serverTripleOffset_ = tokenQuantAlign_;
    serverExpertIdsOffset_ = serverTripleOffset_ + UB_ALIGN / sizeof(int32_t);
    serverExpertScalesOffset_ = serverExpertIdsOffset_ + Align32(axisK_ * sizeof(int32_t)) / sizeof(int32_t);
    serverRecordLen_ = serverExpertScalesOffset_ * sizeof(int32_t) + Align32(axisK_ * sizeof(float));
    serverRecordBlockCnt_ = Ceil(serverRecordLen_, SPLIT_BLOCK_DATA_SIZE);
    maskSlotBytes_ = static_cast<uint64_t>(rankSizePerServer_) * maskCardBytes_;
    roceSendAreaSize_ = static_cast<uint64_t>(serverNum_) * (SERVER_STATE_ALIGN + maskSlotBytes_);
    blockCntPerTokenToExpert_ = Ceil(tokenAlign_, SPLIT_BLOCK_DATA_SIZE);
    serverRecordAlignLen_ = serverRecordBlockCnt_ * SERVER_STATE_ALIGN;
    roceReceiveSlotSize_ =
        SERVER_STATE_ALIGN + static_cast<uint64_t>(axisMaxBS_) * serverRecordAlignLen_ + maskSlotBytes_;
    roceBufferSize_ = ctx_.GetRoceBufferSize();
    roceStateCapacity_ = roceBufferSize_ / ROCE_DATA_STATE_NUM;
    hCommuSize_ = blockCntPerTokenToExpert_ * SERVER_STATE_ALIGN;
    maxBlockCnt_ = AscendC::Std::max(serverRecordBlockCnt_, blockCntPerTokenToExpert_);
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitMaskInfo()
{
    activeMaskBsCnt_ = axisBS_;
    const uint32_t idsBytes = Ceil(expertIdsCnt_ * sizeof(int32_t), ALIGNED_LEN_256) * ALIGNED_LEN_256;
    maxSize_ = AscendC::Std::max(idsBytes, Align32(axisBS_ * sizeof(half)));
    maxSize_ = AscendC::Std::max(maxSize_, GetFlagCheckBufferSize(aivNum_));
    maxSize_ = Ceil(maxSize_, ALIGNED_LEN_256) * ALIGNED_LEN_256;
    const uint32_t dstExpOffset = idsBytes + maxSize_;
    const uint32_t freqOffset = dstExpOffset + maxSize_;
    const uint32_t maskRowsOffset = freqOffset + MASK_HISTOGRAM_BINS * sizeof(uint16_t);
    const uint32_t maskRowsBytes =
        Align32(AscendC::Std::max(maxSize_, Ceil(moeExpertNum_, aivNum_) * (UB_ALIGN + maskBytes_)));
    expertIdsTensor_ = LocalTensor<int32_t>(TPosition::VECCALC, 0U, idsBytes / sizeof(int32_t));
    gatherMaskBuf_ = LocalTensor<uint8_t>(TPosition::VECCALC, idsBytes, maxSize_);
    dstExpBuf_ = LocalTensor<uint8_t>(TPosition::VECCALC, dstExpOffset, maxSize_);
    expertFreqBuf_ = LocalTensor<uint16_t>(TPosition::VECCALC, freqOffset, MASK_HISTOGRAM_BINS);
    subExpBuf_ = LocalTensor<uint8_t>(TPosition::VECCALC, maskRowsOffset, maskRowsBytes);
    if (isExpertMaskFlag_) {
        expertMaskInputTensor_ = LocalTensor<bool>(TPosition::VECCALC, maskRowsOffset + maskRowsBytes,
                                                   Align32(expertIdsCnt_ * sizeof(bool)) / sizeof(bool));
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::Init(
    GM_ADDR mc2Context, GM_ADDR x, GM_ADDR expertIds, GM_ADDR scales, GM_ADDR xActiveMask, GM_ADDR expertScales,
    GM_ADDR elasticInfo, GM_ADDR expandXOut, GM_ADDR dynamicScalesOut, GM_ADDR expandIdxOut, GM_ADDR expertTokenNumsOut,
    GM_ADDR sendCountsOut, GM_ADDR expandScalesOut, GM_ADDR workspaceGM,
    const MoeDistributeDispatchV2Info* dispatchV2Info)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
#endif
    xGMTensor_.SetGlobalBuffer(reinterpret_cast<__gm__ XInType*>(x));
    xGMTensor_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    xActiveMaskGMTensor_.SetGlobalBuffer(reinterpret_cast<__gm__ bool*>(xActiveMask));
    expertScalesGMTensor_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(expertScales));
    expandScalesOutGMTensor_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(expandScalesOut));
    expertIdsGMTensor_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(expertIds));
    quantInst_.dynamicScalesOutGMTensor_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(dynamicScalesOut));
    expertTokenNumsOutGMTensor_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(expertTokenNumsOut));
    expandIdxGMTensor_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(expandIdxOut));
    combineServerInfoGMTensor_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(
        expandIdxOut + static_cast<uint64_t>(dispatchV2Info->a) * EXPAND_IDX_INFO * sizeof(int32_t)));
    workspaceGM_ = workspaceGM;
    expandXOutGM_ = expandXOut;
    sendCountsOutGM_ = sendCountsOut; // 无GlobalTensor
    if constexpr (IsSmoothScaleExist) {
        scalesGMTensor_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales));
    }
    InitRecieveTilingContext(dispatchV2Info);
    InitCommInfo(mc2Context);
    InitComputeInfo();
    InitSetWindows(dispatchV2Info);
    InitExtraInfo();
    InitMaskInfo();
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::CalcSplitRange(
    uint32_t totalCnt, uint32_t coreNum, uint32_t relativeId, uint32_t& startIdx, uint32_t& endIdx, uint32_t& perCnt)
{
    perCnt = totalCnt / coreNum;
    uint32_t remainderCnt = totalCnt % coreNum;
    if (relativeId < remainderCnt) {
        perCnt += 1;
        startIdx = relativeId * perCnt;
    } else {
        startIdx = perCnt * relativeId + remainderCnt;
    }
    endIdx = startIdx + perCnt;
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::SplitToCore(
    uint32_t curSendCnt, uint32_t startAivId, uint32_t curUseAivNum, uint32_t& startTokenId, uint32_t& endTokenId,
    uint32_t& sendTokenNum)
{
    CalcSplitRange(curSendCnt, curUseAivNum, aivId_ - startAivId, startTokenId, endTokenId, sendTokenNum);
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitMaskReSource()
{
    if (isExpertMaskFlag_) {
        DataCopyPadExtParams<bool> maskCopyPadParams{false, 0U, 0U, 0U};
        DataCopyExtParams maskParams{1U, static_cast<uint32_t>(expertIdsCnt_ * sizeof(bool)), 0U, 0U, 0U};
        DataCopyPad(expertMaskInputTensor_, xActiveMaskGMTensor_, maskParams, maskCopyPadParams);
    }

    DataCopyExtParams expertIdsCntParams = {1U, static_cast<uint32_t>(expertIdsCnt_ * sizeof(int32_t)), 0U, 0U, 0U};
    DataCopyPadExtParams<int32_t> expertIdsCntCopyPadParams{false, 0U, 0U, 0U};
    DataCopyPad(expertIdsTensor_, expertIdsGMTensor_, expertIdsCntParams, expertIdsCntCopyPadParams); // copy expertid
    DispatchSync<HardEvent::MTE2_V, true>(); // 后续全部都需要依赖此数据，在这里全部一起等待
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::TokenActiveMaskCal()
{
    // 搬运x_active_mask, 当前仅用于计算有效token总数
    axisBsAlignSize_ = Ceil(axisBS_ * sizeof(bool), UB_ALIGN) * UB_ALIGN;
    LocalTensor<bool> maskInputTensor = dstExpBuf_.ReinterpretCast<bool>();
    LocalTensor<half> maskTmpTensor = subExpBuf_.ReinterpretCast<half>();
    LocalTensor<half> sumOutTensor = gatherMaskBuf_.ReinterpretCast<half>();
    DataCopyExtParams maskParams = {1U, static_cast<uint32_t>(axisBS_ * sizeof(bool)), 0U, 0U, 0U};
    DataCopyPadExtParams<bool> maskCopyPadParams{false, 0U, 0U, 0U};
    DataCopyPad(maskInputTensor, xActiveMaskGMTensor_, maskParams, maskCopyPadParams);
    DispatchSync<HardEvent::MTE2_V, true>();
    LocalTensor<int8_t> maskInputInt8Tensor = maskInputTensor.ReinterpretCast<int8_t>();
    Cast(maskTmpTensor, maskInputInt8Tensor, RoundMode::CAST_NONE, axisBS_);
    SumParams params{1, axisBsAlignSize_, axisBS_};
    // The raw mask is consumed by Cast before Sum reuses its UB on the V pipe.
    Sum(sumOutTensor, maskTmpTensor, maskInputTensor.ReinterpretCast<uint8_t>(), params);
    DispatchSync<HardEvent::V_S, true>();
    activeMaskBsCnt_ = static_cast<int32_t>(sumOutTensor.GetValue(0));
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ExpertActiveMaskCal()
{
    ApplyExpertMask(expertIdsTensor_, expertMaskInputTensor_, subExpBuf_.ReinterpretCast<half>(),
                    gatherMaskBuf_.ReinterpretCast<int32_t>(), expertIdsCnt_);
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ApplyExpertMask(
    LocalTensor<int32_t> expertIds, LocalTensor<bool> expertMask, LocalTensor<half> halfMask,
    LocalTensor<int32_t> intMask, uint32_t count)
{
    Adds(expertIds, expertIds, moeExpertNum_, count);
    Cast(halfMask, expertMask.ReinterpretCast<int8_t>(), RoundMode::CAST_NONE, count);
    Cast(intMask, halfMask, RoundMode::CAST_RINT, count);
    Mul(expertIds, expertIds, intMask, count);
    Adds(expertIds, expertIds, -moeExpertNum_, count);
    Abs(expertIds, expertIds, count);
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::CalTokenMask()
{
    InitMaskReSource();
    if (isTokenMaskFlag_) {
        TokenActiveMaskCal();
    }
    if (isExpertMaskFlag_) {
        ExpertActiveMaskCal();
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::CalExpertSendMask()
{
    uint32_t firstExpert, endExpert, expertCount;
    SplitToCore(moeExpertNum_, 0U, aivNum_, firstExpert, endExpert, expertCount);
    const uint32_t recordBytes = UB_ALIGN + maskBytes_;
    const uint32_t compareCount =
        Ceil(activeMaskBsCnt_ * axisK_ * sizeof(int32_t), ALIGNED_LEN_256) * ALIGNED_LEN_256 / sizeof(int32_t);
    LocalTensor<uint32_t> expertMaskTensorU32 = subExpBuf_.ReinterpretCast<uint32_t>();
    if (expertCount != 0U) {
        CountSourceExperts(firstExpert, expertCount, expertMaskTensorU32);
        if (compareCount != 0U) {
            for (uint32_t expertIndex = firstExpert; expertIndex < endExpert; ++expertIndex) {
                const uint32_t maskOffset = (expertIndex - firstExpert) * recordBytes + UB_ALIGN;
                LocalTensor<uint8_t> mask = expertMaskTensorU32.ReinterpretCast<uint8_t>()[maskOffset];
                CompareScalar(mask, expertIdsTensor_, static_cast<int32_t>(expertIndex), CMPMODE::EQ, compareCount);
            }
        }
        DispatchSync<HardEvent::S_MTE3, true>();
        DispatchSync<HardEvent::V_MTE3, true>();
        GlobalTensor<uint32_t> output;
        output.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint32_t*>(rawMaskGM_ + static_cast<uint64_t>(firstExpert) * recordBytes));
        DataCopy(output, expertMaskTensorU32, expertCount * recordBytes / sizeof(uint32_t));
        DispatchSync<HardEvent::MTE3_V, true>();
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::CountSourceExperts(
    uint32_t first, uint32_t count, LocalTensor<uint32_t>& rows)
{
    LocalTensor<int32_t> shifted = dstExpBuf_.ReinterpretCast<int32_t>();
    LocalTensor<uint8_t>& bins = gatherMaskBuf_;
    LocalTensor<uint16_t>& freq = expertFreqBuf_;
    const uint32_t valid = activeMaskBsCnt_ * axisK_;
    const uint32_t rowWords = (UB_ALIGN + maskBytes_) / sizeof(uint32_t);
    for (uint32_t begin = 0U; begin < count; begin += MASK_EXPERTS_PER_HISTOGRAM) {
        const uint32_t size = AscendC::Std::min(MASK_EXPERTS_PER_HISTOGRAM, count - begin);
        if (valid != 0U) {
            Subs(shifted, expertIdsTensor_, static_cast<int32_t>(first + begin) - 1, valid);
            Mins(shifted, shifted, static_cast<int32_t>(size + 1U), valid);
            Maxs(shifted, shifted, int32_t(0), valid);
            Cast(bins, shifted, RoundMode::CAST_NONE, valid);
            GetExpertFreq(freq, bins, valid);
            DispatchSync<HardEvent::V_S, true>();
        }
        for (uint32_t i = 0U; i < size; ++i) {
            const uint32_t word = (begin + i) * rowWords;
            rows.SetValue(word, activeMaskBsCnt_);
            rows.SetValue(word + MASK_COUNT_WORD, valid == 0U ? 0U : freq.GetValue(i + 1U));
        }
        DispatchSync<HardEvent::S_V, true>();
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline uint32_t MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::GetFlagCheckBufferSize(uint32_t flagNum)
{
    uint32_t compareBufferSize = Ceil(flagNum * sizeof(uint64_t), FLAG_COMPARE_ALIGN) * FLAG_COMPARE_ALIGN;
    uint32_t gatherBufferSize = Ceil(flagNum * sizeof(uint32_t), UB_ALIGN) * UB_ALIGN;
    uint32_t compareCount = compareBufferSize / sizeof(uint64_t);
    uint32_t compareMaskSize = Ceil(compareCount, BITS_PER_BYTE * UB_ALIGN) * UB_ALIGN;
    return compareBufferSize + gatherBufferSize + compareMaskSize;
}

template <RoceDispatchTypeClass>
__aicore__ inline bool MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::CheckFlagBySequence(
    LocalTensor<uint64_t> flagTensor, uint32_t flagNum)
{
    if (flagNum == 0) {
        return true;
    }

    uint32_t compareCount =
        Ceil(flagNum * sizeof(uint64_t), FLAG_COMPARE_ALIGN) * FLAG_COMPARE_ALIGN / sizeof(uint64_t);
    uint32_t compareBufferSize = compareCount * sizeof(uint64_t);
    uint32_t gatherBufferSize = Ceil(flagNum * sizeof(uint32_t), UB_ALIGN) * UB_ALIGN;
    LocalTensor<uint8_t> flagBuffer = flagTensor.ReinterpretCast<uint8_t>();
    LocalTensor<uint32_t> gatherOutTensor = flagBuffer[compareBufferSize].ReinterpretCast<uint32_t>();
    LocalTensor<uint8_t> compareMaskTensor = flagBuffer[compareBufferSize + gatherBufferSize];
    LocalTensor<uint32_t> compareMaskU32Tensor = compareMaskTensor.ReinterpretCast<uint32_t>();

    if (flagNum <= 32U) {
        VF_CALL<CheckFlagSequenceVf>(reinterpret_cast<__local_mem__ uint32_t*>(flagTensor.GetPhyAddr()),
                                     reinterpret_cast<__local_mem__ uint32_t*>(gatherOutTensor.GetPhyAddr()), flagNum,
                                     opSequence_);
        DispatchSync<HardEvent::V_S, true>();
        return gatherOutTensor.GetValue(0U) == flagNum * 2U;
    }
    Compares(compareMaskTensor, flagTensor, opSequence_, AscendC::CMPMODE::EQ, compareCount);
    uint64_t arrivedNum = 0;
    GatherMask(gatherOutTensor, flagTensor.ReinterpretCast<uint32_t>(), compareMaskU32Tensor, true, flagNum,
               {1, 1, 0, 0}, arrivedNum);
    DispatchSync<HardEvent::V_S, true>();
    return arrivedNum == flagNum;
}

template <RoceDispatchTypeClass>
template <bool isContinueWait>
__aicore__ inline bool MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::WaitFlag(GM_ADDR flagAddr,
                                                                                   LocalTensor<uint64_t> flagInLTTensor,
                                                                                   uint32_t srcStride, uint32_t waitNum)
{
    uint32_t copyNum = 1; // srcStride为0时flag连续存放，可一次拷入
    uint32_t copyBlockLength = waitNum * sizeof(uint64_t);

    if (srcStride != 0) {
        copyNum = waitNum;
        copyBlockLength = sizeof(uint64_t);
    }

    GlobalTensor<uint64_t> flagInGMTensor;
    flagInGMTensor.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(flagAddr));
    flagInGMTensor.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopyExtParams flagCopyParams{static_cast<uint16_t>(copyNum), copyBlockLength, srcStride, 0, 0};
    DataCopyPadExtParams<uint64_t> flagPadParams{false, 0U, 0U, 0U};
    bool isArrived = false;
    do {
        DataCopyPad<uint64_t, PaddingMode::Compact>(flagInLTTensor, flagInGMTensor, flagCopyParams, flagPadParams);
        DispatchSync<HardEvent::MTE2_V, true>();
        isArrived = CheckFlagBySequence(flagInLTTensor, waitNum);
        DispatchSync<HardEvent::V_MTE2, true>();
        if constexpr (isContinueWait) {
            if (isArrived) { // 循环等待直到全部到达
                break;
            }
        }

    } while (isContinueWait);

    return isArrived;
}

template <RoceDispatchTypeClass>
template <typename T, bool disableL2>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ReadDataFromWindows(GM_ADDR dataAddr,
                                                                                              uint32_t blockCnt,
                                                                                              LocalTensor<T>& xInTensor)
{
    GlobalTensor<T> dataFlagGlobal;
    dataFlagGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dataAddr));
    if constexpr (disableL2) {
        dataFlagGlobal.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    DataCopyParams srcTokenCopyParams{static_cast<uint16_t>(blockCnt), static_cast<uint32_t>(SPLIT_BLOCK_DATA_SIZE),
                                      static_cast<uint32_t>(SERVER_STATE_ALIGN - SPLIT_BLOCK_DATA_SIZE), 0};
    DataCopyPadParams srcTokenPadParams{false, 0U, 0U, 0U};
    DataCopyPad(xInTensor, dataFlagGlobal, srcTokenCopyParams, srcTokenPadParams);
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitMaskFlagBuffer(uint32_t flagOffset)
{
    constexpr uint32_t flagWords = MASK_TILE_BLOCKS * UB_ALIGN / sizeof(uint64_t);
    commFlagTensor_ = LocalTensor<uint64_t>(TPosition::VECCALC, flagOffset, flagWords);
    Duplicate(commFlagTensor_, opSequence_, flagWords);
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitMaskWireFlags(uint32_t flagOffset)
{
    InitMaskFlagBuffer(flagOffset);
    const DataCopyParams flags{MASK_TILE_BLOCKS, FLAG_COPY_BLOCK, 0U, INSERT_FLAG_STRIDE};
    LocalTensor<uint64_t> wire = countMaskBuf_.ReinterpretCast<uint64_t>();
    for (uint32_t slot = 0U; slot < countMaskBufferNum_; ++slot) {
        DataCopy(wire[(slot * MASK_TILE_BYTES + SPLIT_BLOCK_DATA_SIZE) / sizeof(uint64_t)], commFlagTensor_, flags);
    }
    DispatchSync<HardEvent::V_MTE3, true>();
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ReadSourceMaskTile(
    const RoceMaskWireTile& tile, LocalTensor<uint8_t>& wire)
{
    GlobalTensor<uint8_t> input;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(tile.source));
    input.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    const uint32_t tail = tile.sourceBytes % SPLIT_BLOCK_DATA_SIZE;
    if (tile.cards == 1U || tail == 0U) {
        const uint32_t fullBlocks = tile.sourceBytes / SPLIT_BLOCK_DATA_SIZE * tile.cards;
        if (fullBlocks != 0U) {
            DataCopy(wire, input,
                     DataCopyParams{static_cast<uint16_t>(fullBlocks), COMM_COPY_BLOCK, 0U, INSERT_DATA_STRIDE});
        }
        if (tail != 0U) {
            DataCopy(wire[fullBlocks * SERVER_STATE_ALIGN], input[fullBlocks * SPLIT_BLOCK_DATA_SIZE], tail);
        }
        return;
    }

    // Group the same block of several short cards into one strided copy.
    for (uint32_t block = 0U; block < tile.blocks; ++block) {
        const uint32_t bytes = block + 1U == tile.blocks ? tail : SPLIT_BLOCK_DATA_SIZE;
        const DataCopyParams copy{static_cast<uint16_t>(tile.cards), static_cast<uint16_t>(bytes / UB_ALIGN),
                                  static_cast<uint16_t>((maskCardPayloadBytes_ - bytes) / UB_ALIGN),
                                  static_cast<uint16_t>((maskCardBytes_ - bytes) / UB_ALIGN)};
        DataCopy(wire[block * SERVER_STATE_ALIGN], input[block * SPLIT_BLOCK_DATA_SIZE], copy);
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline RoceMaskWireTile MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::GetSenderMaskTile(
    GM_ADDR source, GM_ADDR staging, uint32_t item, uint32_t cardsPerTile, uint32_t tilesPerCard)
{
    const uint32_t rank = item / tilesPerCard * cardsPerTile;
    const uint32_t firstBlock = item % tilesPerCard * MASK_TILE_BLOCKS;
    const uint32_t cards = AscendC::Std::min(cardsPerTile, rankSizePerServer_ - rank);
    const uint32_t payloadOffset = firstBlock * SPLIT_BLOCK_DATA_SIZE;
    const uint32_t bytes =
        AscendC::Std::min(maskCardPayloadBytes_ - payloadOffset, MASK_TILE_BLOCKS * SPLIT_BLOCK_DATA_SIZE);
    return {source + static_cast<uint64_t>(rank) * maskCardPayloadBytes_ + payloadOffset,
            staging + static_cast<uint64_t>(rank) * maskCardBytes_ + firstBlock * SERVER_STATE_ALIGN, bytes,
            Ceil(bytes, SPLIT_BLOCK_DATA_SIZE), cards};
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::IssueSenderMask(const RoceMaskWireTile& tile,
                                                                                          uint32_t slot)
{
    AscendC::WaitFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(slot));
    LocalTensor<uint8_t> wire = senderMaskBuf_[slot * MASK_TILE_BYTES];
    ReadSourceMaskTile(tile, wire);
    AscendC::SetFlag<HardEvent::MTE2_MTE3>(static_cast<TEventID>(slot));
}

template <RoceDispatchTypeClass>
__aicore__ inline RoceMaskWireTile MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::GetForwardMaskTile(
    uint32_t server, uint32_t firstRank, uint32_t item)
{
    const uint32_t tiles = Ceil(maskCardBytes_, MASK_TILE_BLOCKS * SERVER_STATE_ALIGN);
    const uint32_t rank = firstRank + item / tiles;
    const uint32_t offset = item % tiles * MASK_TILE_BLOCKS * SERVER_STATE_ALIGN;
    const uint32_t bytes = AscendC::Std::min(MASK_TILE_BLOCKS * SERVER_STATE_ALIGN, maskCardBytes_ - offset);
    const uint32_t blocks = bytes / SERVER_STATE_ALIGN;
    const uint32_t sourceRank = server * rankSizePerServer_ + epRankId_ % rankSizePerServer_;
    GM_ADDR target = GetWindAddrByRankId(startRankId_ + rank) + maskAreaOffset_ +
                     static_cast<uint64_t>(sourceRank) * maskCardBytes_ + offset;
    if (server == static_cast<uint32_t>(serverId_)) {
        const uint32_t targetRank = server * rankSizePerServer_ + rank;
        const uint32_t payloadOffset = offset / SERVER_STATE_ALIGN * SPLIT_BLOCK_DATA_SIZE;
        const uint32_t payload =
            AscendC::Std::min(maskCardPayloadBytes_ - payloadOffset, blocks * SPLIT_BLOCK_DATA_SIZE);
        GM_ADDR source = rawMaskGM_ + static_cast<uint64_t>(targetRank) * maskCardPayloadBytes_ + payloadOffset;
        return {source, target, payload, blocks};
    }
    GM_ADDR source = GetRoceMaskReceiveAddr(GetRoceDispatchAddr(GetRoceBaseByServerId(serverId_)), server);
    return {source + static_cast<uint64_t>(rank) * maskCardBytes_ + offset, target, bytes, blocks};
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::PrefetchMaskFlags(
    const RoceMaskWireTile& tile, uint32_t slot)
{
    SubmitPrefetchedFlag(slot, tile.source + SPLIT_BLOCK_DATA_SIZE, tile.blocks);
}

template <RoceDispatchTypeClass>
__aicore__ inline RoceMaskCountTile MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::GetCountTile(uint32_t item)
{
    const uint32_t row = UB_ALIGN + maskBytes_;
    const uint32_t blocks = Ceil(moeExpertNumPerRank_ * row, SPLIT_BLOCK_DATA_SIZE);
    const bool full = blocks <= MASK_TILE_BLOCKS;
    const uint32_t first = startStatusIndex_ / epWorldSize_;
    const uint32_t end = Ceil(endStatusIndex_, epWorldSize_);
    const uint32_t experts =
        full ? end - first : (MASK_TILE_BLOCKS * SPLIT_BLOCK_DATA_SIZE - (SPLIT_BLOCK_DATA_SIZE - UB_ALIGN)) / row;
    const uint32_t ranks = full ? MASK_TILE_BLOCKS / blocks : 1U;
    const uint32_t rankTiles = Ceil(epWorldSize_, ranks);
    const uint32_t expert = first + item / rankTiles * experts;
    uint32_t rankTile = item % rankTiles;
    if (dedicatedMaskForward_ && rankTiles == 2U) {
        rankTile ^= static_cast<uint32_t>(serverId_);
    }
    const uint32_t rank = rankTile * ranks;
    return {rank, AscendC::Std::min(ranks, epWorldSize_ - rank), expert, AscendC::Std::min(experts, end - expert),
            full};
}

template <RoceDispatchTypeClass>
__aicore__ inline RoceMaskWireTile MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::GetCountWireTile(
    const RoceMaskCountTile& tile)
{
    const uint32_t row = UB_ALIGN + maskBytes_;
    const uint32_t cardBlocks = Ceil(moeExpertNumPerRank_ * row, SPLIT_BLOCK_DATA_SIZE);
    GM_ADDR card = windowGM_ + maskAreaOffset_ + static_cast<uint64_t>(tile.firstRank) * maskCardBytes_;
    const uint32_t offset = tile.fullCards ? 0U : tile.firstExpert * row;
    const uint32_t bytes = tile.fullCards ? tile.ranks * cardBlocks * SPLIT_BLOCK_DATA_SIZE : tile.experts * row;
    return {card + offset / SPLIT_BLOCK_DATA_SIZE * SERVER_STATE_ALIGN, nullptr, bytes,
            Ceil(offset % SPLIT_BLOCK_DATA_SIZE + bytes, SPLIT_BLOCK_DATA_SIZE)};
}

template <RoceDispatchTypeClass>
__aicore__ inline uint32_t MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::GetCountRowFlagBlocks(
    const RoceMaskCountTile& tile, uint32_t& firstBlock)
{
    // Block-major compact groups must begin at a 32-byte UB boundary.
    if (tile.fullCards && tile.ranks % (UB_ALIGN / sizeof(uint64_t)) == 0U) {
        const uint32_t row = UB_ALIGN + maskBytes_;
        firstBlock = tile.firstExpert * row / SPLIT_BLOCK_DATA_SIZE;
        return Ceil((tile.firstExpert + tile.experts) * row, SPLIT_BLOCK_DATA_SIZE) - firstBlock;
    }
    return 0U;
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::PrefetchCountFlags(
    const RoceMaskCountTile& tile, uint32_t slot)
{
    uint32_t firstBlock = 0U;
    const uint32_t blocks = GetCountRowFlagBlocks(tile, firstBlock);
    if (blocks == 0U) {
        PrefetchMaskFlags(GetCountWireTile(tile), slot);
        return;
    }
    AscendC::WaitFlag<HardEvent::V_MTE2>(static_cast<TEventID>(slot));
    GlobalTensor<uint64_t> source;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(
        windowGM_ + maskAreaOffset_ + static_cast<uint64_t>(tile.firstRank) * maskCardBytes_ +
        static_cast<uint64_t>(firstBlock) * SERVER_STATE_ALIGN + SPLIT_BLOCK_DATA_SIZE));
    source.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    LocalTensor<uint64_t> destination = flagPrefetchBuf_[slot * flagSlotWords_];
    for (uint32_t block = 0U; block < blocks; ++block) {
        DataCopyPad<uint64_t, PaddingMode::Compact>(
            destination[block * tile.ranks], source[block * SERVER_STATE_ALIGN / sizeof(uint64_t)],
            DataCopyExtParams{static_cast<uint16_t>(tile.ranks), uint32_t(sizeof(uint64_t)),
                              static_cast<uint32_t>(maskCardBytes_ - sizeof(uint64_t)), 0U, 0U},
            DataCopyPadExtParams<uint64_t>{false, 0U, 0U, 0U});
    }
    AscendC::SetFlag<HardEvent::MTE2_V>(static_cast<TEventID>(slot));
}

template <RoceDispatchTypeClass>
__aicore__ inline bool MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::TestCountFlags(const RoceMaskCountTile& tile,
                                                                                         uint32_t slot)
{
    uint32_t firstBlock = 0U;
    const uint32_t blocks = GetCountRowFlagBlocks(tile, firstBlock);
    if (blocks == 0U) {
        const auto wire = GetCountWireTile(tile);
        return TestPrefetchedFlag(slot, wire.source + SPLIT_BLOCK_DATA_SIZE, wire.blocks);
    }
    AscendC::WaitFlag<HardEvent::MTE2_V>(static_cast<TEventID>(slot));
    const bool ready = CheckFlagBySequence(flagPrefetchBuf_[slot * flagSlotWords_], blocks * tile.ranks);
    AscendC::SetFlag<HardEvent::V_MTE2>(static_cast<TEventID>(slot));
    if (!ready) {
        PrefetchCountFlags(tile, slot);
    }
    return ready;
}

template <RoceDispatchTypeClass>
__aicore__ inline bool MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::IssueCountTile(uint32_t item, uint32_t total)
{
    const uint32_t slot = item % countMaskBufferNum_;
    const auto tile = GetCountTile(item);
    if (!TestCountFlags(tile, slot)) {
        return false;
    }
    if (item >= countMaskBufferNum_) {
        // Refill only after the scalar Count consumer has read this slot.
        DispatchSync<HardEvent::S_MTE2, true>(static_cast<TEventID>(slot));
    }
    LocalTensor<uint32_t> rows = countMaskBuf_.ReinterpretCast<uint32_t>()[slot * MASK_TILE_BYTES / sizeof(uint32_t)];
    ReadReceiveMaskTile(tile, rows);
    AscendC::SetFlag<HardEvent::MTE2_S>(static_cast<TEventID>(slot));
    if (item + countMaskBufferNum_ < total) {
        PrefetchCountFlags(GetCountTile(item + countMaskBufferNum_), slot);
    }
    return true;
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitCalCumSumBuffer(bool forward)
{
    const uint32_t wireBytes = countMaskBufferNum_ * MASK_TILE_BYTES;
    const uint32_t prefetchOffset = wireBytes + MASK_TILE_BLOCKS * UB_ALIGN;
    const uint32_t prefetchSlotBytes = GetFlagCheckBufferSize(32U);
    const uint32_t statusOffset = prefetchOffset + countMaskBufferNum_ * prefetchSlotBytes;
    const uint32_t statusBytes = Align32(rscvStatusNum_ * sizeof(int32_t));
    const uint32_t tokenNumOffset = statusOffset + statusBytes;
    const uint32_t tokenNumBytes = Align32(moeExpertNumPerRank_ * sizeof(int64_t));
    const uint32_t sumCoreOffset = tokenNumOffset + tokenNumBytes;
    const uint32_t sumLocalOffset = sumCoreOffset + aivNum_ * UB_ALIGN;
    const uint32_t sumLocalBytes = AscendC::Std::max(aivUsedCumSum_ * UB_ALIGN, GetFlagCheckBufferSize(aivUsedCumSum_));

    countMaskBuf_ = LocalTensor<uint8_t>(TPosition::VECCALC, 0U, wireBytes);
    if (forward) {
        InitMaskWireFlags(wireBytes);
    }
    InitPrefetchBuffers(prefetchOffset, countMaskBufferNum_, prefetchSlotBytes);
    statusTensor_ = LocalTensor<int32_t>(TPosition::VECCALC, statusOffset, statusBytes / sizeof(int32_t));
    tokenNumBuf_ = LocalTensor<int64_t>(TPosition::VECCALC, tokenNumOffset, tokenNumBytes / sizeof(int64_t));
    sumCoreBuf_ = LocalTensor<uint64_t>(TPosition::VECCALC, sumCoreOffset, aivNum_ * UB_ALIGN / sizeof(uint64_t));
    sumLocalBuf_ = LocalTensor<uint64_t>(TPosition::VECCALC, sumLocalOffset, sumLocalBytes / sizeof(uint64_t));
    countReadyBuf_ =
        LocalTensor<uint64_t>(TPosition::VECCALC, sumLocalOffset + sumLocalBytes, UB_ALIGN / sizeof(uint64_t));
}

template <RoceDispatchTypeClass>
__aicore__ inline uint32_t MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::GetCumSum()
{
    LocalTensor<uint64_t>& rows = sumLocalBuf_;
    if (aivId_ == 0U) {
        return 0U;
    }
    WaitFlag<true>(countReadyGM_, rows, UB_ALIGN - sizeof(uint64_t), aivId_);
    GlobalTensor<uint64_t> global;
    global.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(countReadyGM_));
    global.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopy(rows, global, aivId_ * UB_ALIGN / sizeof(uint64_t));
    DispatchSync<HardEvent::MTE2_S, true>();
    uint32_t base = 0U;
    LocalTensor<uint32_t> counts = rows.ReinterpretCast<uint32_t>();
    for (uint32_t core = 0U; core < aivId_; ++core) {
        base += counts.GetValue(core * UB_ALIGN / sizeof(uint32_t) + 2U);
    }
    return base;
}

template <RoceDispatchTypeClass>
__aicore__ inline bool MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::OwnsCompleteExpertRows() const
{
    return recStatusNumPerCore_ != 0U && recStatusNumPerCore_ <= ROCE_VECTOR_COUNT_LIMIT &&
           startStatusIndex_ % epWorldSize_ == 0U && endStatusIndex_ % epWorldSize_ == 0U &&
           moeExpertNumPerRank_ % aivUsedCumSum_ == 0U;
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::CalRecvAndSetFlag()
{
    uint32_t prefix = GetCumSum();
    const uint32_t initialPrefix = prefix;
    const bool ownsExperts = OwnsCompleteExpertRows();
    const bool vectorPrefix = recStatusNumPerCore_ != 0U && recStatusNumPerCore_ <= ROCE_VECTOR_COUNT_LIMIT;
    if (vectorPrefix) {
        DispatchSync<HardEvent::S_V, true>();
        if (ownsExperts) {
            if (prefix != 0U) {
                Adds(statusTensor_, statusTensor_, static_cast<int32_t>(prefix), recStatusNumPerCore_);
            }
        } else {
            VF_CALL<PrefixCountsVf>(reinterpret_cast<__local_mem__ uint32_t*>(statusTensor_.GetPhyAddr()),
                                    recStatusNumPerCore_, prefix);
        }
    } else {
        for (uint32_t index = 0U; index < recStatusNumPerCore_; ++index) {
            prefix += statusTensor_.GetValue(index);
            statusTensor_.SetValue(index, prefix);
        }
    }
    GlobalTensor<int32_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sendCountsOutGM_));
    if (vectorPrefix) {
        DispatchSync<HardEvent::V_MTE3, true>();
    } else {
        DispatchSync<HardEvent::S_MTE3, true>();
    }
    if (recStatusNumPerCore_ != 0U) {
        DataCopyExtParams copy{1U, recStatusNumPerCore_ * uint32_t(sizeof(int32_t)), 0U, 0U, 0U};
        DataCopyPad(output[startStatusIndex_], statusTensor_, copy);
        PipeBarrier<PIPE_MTE3>(); // Complete this core's prefix write before publishing ready.
    }
    LocalTensor<uint64_t>& ready = sumCoreBuf_;
    Duplicate(ready, opSequence_, aivNum_ * UB_ALIGN / sizeof(uint64_t));
    GlobalTensor<uint64_t> flags;
    flags.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(statusDataSpaceGm_ + CUMSUM_FLAG_OFFSET +
                                                             static_cast<uint64_t>(aivId_) * UB_ALIGN));
    DispatchSync<HardEvent::V_MTE3, true>();
    DataCopy(flags, ready,
             DataCopyParams{static_cast<uint16_t>(aivNum_), 1U, 0U, static_cast<uint16_t>(aivUsedCumSum_ - 1U)});
    // Copy consumes prefixes and bitmaps; expert metadata remains a kernel completion dependency.
    // The prefix MTE3 barrier above completes this writer's output before readiness is published.
    if (ownsExperts) {
        SetOwnedExpertTokenNums(initialPrefix);
    } else if (aivId_ == 0U) {
        if (aivUsedCumSum_ > 1U) {
            DispatchSync<HardEvent::MTE3_MTE2, true>();
            WaitFlag<true>(statusDataSpaceGm_ + CUMSUM_FLAG_OFFSET + UB_ALIGN, sumLocalBuf_,
                           UB_ALIGN - sizeof(uint64_t), aivUsedCumSum_ - 1U);
        }
        SetExpertTokenNums();
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::SetOwnedExpertTokenNums(uint32_t prefix)
{
    const uint32_t begin = startStatusIndex_ / epWorldSize_;
    const uint32_t count = recStatusNumPerCore_ / epWorldSize_;
    int32_t previous = static_cast<int32_t>(prefix);
    DispatchSync<HardEvent::V_S, true>();
    for (uint32_t expert = 0U; expert < count; ++expert) {
        const int32_t inclusive = statusTensor_.GetValue((expert + 1U) * epWorldSize_ - 1U);
        tokenNumBuf_.SetValue(expert, expertTokenNumsType_ == 0U ? inclusive : inclusive - previous);
        previous = inclusive;
    }
    DispatchSync<HardEvent::S_MTE3, true>();
    DataCopyPad(expertTokenNumsOutGMTensor_[begin], tokenNumBuf_,
                DataCopyExtParams{1U, count * uint32_t(sizeof(int64_t)), 0U, 0U, 0U});
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::SetExpertTokenNums()
{
    GlobalTensor<int32_t> prefixes;
    prefixes.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sendCountsOutGM_));
    prefixes.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DispatchSync<HardEvent::MTE3_MTE2, true>();
    DataCopyPad(statusTensor_, prefixes, DataCopyExtParams{1U, rscvStatusNum_ * uint32_t(sizeof(int32_t)), 0U, 0U, 0U},
                DataCopyPadExtParams<int32_t>{false, 0U, 0U, 0U});
    DispatchSync<HardEvent::MTE2_S, true>();
    LocalTensor<int64_t>& expertCounts = tokenNumBuf_;
    int32_t previous = 0;
    for (uint32_t expert = 0U; expert < moeExpertNumPerRank_; ++expert) {
        const int32_t inclusive = statusTensor_.GetValue((expert + 1U) * epWorldSize_ - 1U);
        expertCounts.SetValue(expert, expertTokenNumsType_ == 0U ? inclusive : inclusive - previous);
        previous = inclusive;
    }
    DispatchSync<HardEvent::S_MTE3, true>();
    DataCopyPad(expertTokenNumsOutGMTensor_, expertCounts,
                DataCopyExtParams{1U, moeExpertNumPerRank_ * uint32_t(sizeof(int64_t)), 0U, 0U, 0U});
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::CalCumSum()
{
    InitCalCumSumBuffer(!dedicatedMaskForward_);
    if (!dedicatedMaskForward_) {
        uint32_t first, end, count;
        SplitToCore(rankSizePerServer_, 0U, aivUsedCumSum_, first, end, count);
        ForwardMaskServer(serverId_, first, end);
        DistributeExpertMasks();
    }
    CollectReceiveCounts();
    PipeBarrier<PIPE_MTE3>();
    ReleasePrefetchBuffers();
    CalRecvAndSetFlag();
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ForwardMasksOnCopyCore(uint32_t relativeCore)
{
    InitCalCumSumBuffer(true);
    uint32_t first, end, count;
    CalcSplitRange(rankSizePerServer_, aivUsedCumSum_, relativeCore, first, end, count);
    const uint32_t local = static_cast<uint32_t>(serverId_);
    ForwardMaskServer(local, first, end);
    ForwardMaskServer(local ^ 1U, first, end);
    ReleasePrefetchBuffers();
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::PrepareMaskServer(uint32_t server,
                                                                                            uint32_t cardsPerTile,
                                                                                            uint32_t tilesPerCard,
                                                                                            uint32_t tiles)
{
    GM_ADDR staging = GetRoceMaskSendAddr(GetRoceDispatchAddr(GetRoceBaseByServerId(serverId_)), server);
    GM_ADDR source = rawMaskGM_ + static_cast<uint64_t>(server) * rankSizePerServer_ * maskCardPayloadBytes_;
    for (uint32_t slot = 0U; slot < senderMaskBufferNum_; ++slot) {
        IssueSenderMask(GetSenderMaskTile(source, staging, slot, cardsPerTile, tilesPerCard), slot);
    }
    for (uint32_t item = 0U; item < tiles; ++item) {
        const uint32_t slot = item % senderMaskBufferNum_;
        const auto tile = GetSenderMaskTile(source, staging, item, cardsPerTile, tilesPerCard);
        AscendC::WaitFlag<HardEvent::MTE2_MTE3>(static_cast<TEventID>(slot));
        LocalTensor<uint8_t> wire = senderMaskBuf_[slot * MASK_TILE_BYTES];
        GlobalTensor<uint8_t> target;
        target.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(tile.target));
        DataCopy(target, wire, tile.cards * tile.blocks * SERVER_STATE_ALIGN);
        AscendC::SetFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(slot));
        const uint32_t next = item + senderMaskBufferNum_;
        if (next < tiles) {
            IssueSenderMask(GetSenderMaskTile(source, staging, next, cardsPerTile, tilesPerCard), slot);
        }
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ReadMaskRows(GM_ADDR wire, uint64_t offset,
                                                                                       uint32_t bytes,
                                                                                       LocalTensor<uint8_t>& rows)
{
    uint32_t copied = 0U;
    while (copied < bytes) {
        const uint64_t position = offset + copied;
        const uint32_t within = position % SPLIT_BLOCK_DATA_SIZE;
        const uint32_t full = within == 0U ? (bytes - copied) / SPLIT_BLOCK_DATA_SIZE : 0U;
        const uint32_t part =
            full ? SPLIT_BLOCK_DATA_SIZE : AscendC::Std::min<uint32_t>(bytes - copied, SPLIT_BLOCK_DATA_SIZE - within);
        const uint32_t blocks = full ? full : 1U;
        GlobalTensor<uint8_t> source;
        source.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint8_t*>(wire + position / SPLIT_BLOCK_DATA_SIZE * SERVER_STATE_ALIGN + within));
        source.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        DataCopyPad(rows[copied], source, DataCopyExtParams{static_cast<uint16_t>(blocks), part, UB_ALIGN, 0U, 0U},
                    DataCopyPadExtParams<uint8_t>{false, 0U, 0U, 0U});
        copied += blocks * part;
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ForwardMaskTile(const RoceMaskWireTile& tile,
                                                                                          uint32_t slot)
{
    AscendC::WaitFlag<HardEvent::MTE2_MTE3>(static_cast<TEventID>(slot));
    LocalTensor<uint8_t> wire = countMaskBuf_[slot * MASK_TILE_BYTES];
    GlobalTensor<uint8_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(tile.target));
    output.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopy(output, wire, tile.blocks * SERVER_STATE_ALIGN);
    AscendC::SetFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(slot));
}

template <RoceDispatchTypeClass>
__aicore__ inline bool MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::IssueForwardMask(uint32_t server,
                                                                                           uint32_t firstRank,
                                                                                           uint32_t item,
                                                                                           uint32_t total)
{
    const bool local = server == static_cast<uint32_t>(serverId_);
    const uint32_t slot = item % countMaskBufferNum_;
    const auto tile = GetForwardMaskTile(server, firstRank, item);
    if (!local && !TestPrefetchedFlag(slot, tile.source + SPLIT_BLOCK_DATA_SIZE, tile.blocks)) {
        return false;
    }
    AscendC::WaitFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(slot));
    LocalTensor<uint8_t> wire = countMaskBuf_[slot * MASK_TILE_BYTES];
    if (local) {
        ReadSourceMaskTile(tile, wire);
    } else {
        GlobalTensor<uint8_t> input;
        input.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(tile.source));
        input.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        DataCopy(wire, input, tile.sourceBytes);
    }
    AscendC::SetFlag<HardEvent::MTE2_MTE3>(static_cast<TEventID>(slot));
    if (!local && item + countMaskBufferNum_ < total) {
        PrefetchMaskFlags(GetForwardMaskTile(server, firstRank, item + countMaskBufferNum_), slot);
    }
    return true;
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ForwardMaskServer(uint32_t server,
                                                                                            uint32_t firstRank,
                                                                                            uint32_t endRank)
{
    const uint32_t total = (endRank - firstRank) * Ceil(maskCardBytes_, MASK_TILE_BLOCKS * SERVER_STATE_ALIGN);
    const bool local = server == static_cast<uint32_t>(serverId_);
    const uint32_t slots = AscendC::Std::min(total, countMaskBufferNum_);
    for (uint32_t slot = 0U; slot < slots; ++slot) {
        AscendC::SetFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(slot));
        if (!local) {
            PrefetchMaskFlags(GetForwardMaskTile(server, firstRank, slot), slot);
        }
    }
    uint32_t issued = 0U;
    for (uint32_t done = 0U; done < total; ++done) {
        do {
            while (issued < total && issued < done + countMaskBufferNum_ &&
                   IssueForwardMask(server, firstRank, issued, total)) {
                ++issued;
            }
        } while (issued == done);
        ForwardMaskTile(GetForwardMaskTile(server, firstRank, done), done % countMaskBufferNum_);
    }
    for (uint32_t slot = 0U; slot < slots; ++slot) {
        AscendC::WaitFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(slot));
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::SplitRemoteMaskWork(uint32_t& firstServer,
                                                                                              uint32_t& endServer,
                                                                                              uint32_t& firstRank,
                                                                                              uint32_t& endRank)
{
    const uint32_t remoteServers = serverNum_ - 1U; // Caller excludes the single-server case.
    uint32_t count;
    if (remoteServers > aivUsedCumSum_) {
        SplitToCore(remoteServers, 0U, aivUsedCumSum_, firstServer, endServer, count);
        firstRank = 0U;
        endRank = rankSizePerServer_;
        return;
    }
    const uint32_t coresPerServer = aivUsedCumSum_ / remoteServers;
    const uint32_t extra = aivUsedCumSum_ % remoteServers;
    const uint32_t wideCores = (coresPerServer + 1U) * extra;
    firstServer = aivId_ < wideCores ? aivId_ / (coresPerServer + 1U) : extra + (aivId_ - wideCores) / coresPerServer;
    endServer = firstServer + 1U;
    const uint32_t firstCore = firstServer * coresPerServer + AscendC::Std::min(firstServer, extra);
    const uint32_t groupCores = coresPerServer + (firstServer < extra ? 1U : 0U);
    SplitToCore(rankSizePerServer_, firstCore, groupCores, firstRank, endRank, count);
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::DistributeExpertMasks()
{
    if (serverNum_ <= 1U) {
        return;
    }
    uint32_t first, end, firstRank, endRank;
    SplitRemoteMaskWork(first, end, firstRank, endRank);
    if (firstRank == endRank) {
        return;
    }
    const uint32_t local = static_cast<uint32_t>(serverId_);
    for (uint32_t index = first; index < end; ++index) {
        const uint32_t server = index < local ? index : index + 1U;
        ForwardMaskServer(server, firstRank, endRank);
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline uint32_t MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ReadReceiveCounts(
    const RoceMaskCountTile& tile, LocalTensor<uint32_t>& rows)
{
    if (recStatusNumPerCore_ != 0U && recStatusNumPerCore_ <= ROCE_VECTOR_COUNT_LIMIT) {
        // MTE2_S is already consumed by the caller. Keep the flag-prefetch event IDs independent.
        DispatchSync<HardEvent::S_V, true>();
        for (uint32_t expert = 0U; expert < tile.experts; ++expert) {
            const uint32_t base = (tile.firstExpert + expert) * epWorldSize_;
            const uint32_t first =
                AscendC::Std::max(tile.firstRank, startStatusIndex_ > base ? startStatusIndex_ - base : 0U);
            if (base >= endStatusIndex_) {
                continue;
            }
            const uint32_t end = AscendC::Std::min(tile.firstRank + tile.ranks, endStatusIndex_ - base);
            if (first >= end) {
                continue;
            }
            const uint32_t destination = base + first - startStatusIndex_;
            const uint32_t source = expert * tile.ranks + first - tile.firstRank;
            if (destination % (UB_ALIGN / sizeof(uint32_t)) == 0U) {
                VF_CALL<GatherCountRowsVf>(
                    reinterpret_cast<__local_mem__ uint32_t*>(rows.GetPhyAddr()),
                    reinterpret_cast<__local_mem__ uint32_t*>(statusTensor_.GetPhyAddr()) + destination, source,
                    end - first);
            } else {
                // Preserve arbitrary EP/core splits without unaligned vector stores.
                for (uint32_t rank = first; rank < end; ++rank) {
                    statusTensor_.SetValue(
                        base + rank - startStatusIndex_,
                        rows.GetValue((expert * tile.ranks + rank - tile.firstRank) * (UB_ALIGN / sizeof(uint32_t)) +
                                      MASK_COUNT_WORD));
                }
            }
        }
        // A later S_MTE2 refill must wait for all vector reads of this wire slot.
        DispatchSync<HardEvent::V_S, true>();
        return 0U; // Reduce the complete per-core status array once after all tiles.
    }
    uint32_t total = 0U;
    for (uint32_t expert = 0U; expert < tile.experts; ++expert) {
        for (uint32_t rank = 0U; rank < tile.ranks; ++rank) {
            const uint32_t pair = (tile.firstExpert + expert) * epWorldSize_ + tile.firstRank + rank;
            if (pair < startStatusIndex_ || pair >= endStatusIndex_) {
                continue;
            }
            const uint32_t offset = (expert * tile.ranks + rank) * UB_ALIGN;
            const uint32_t selected = rows.GetValue(offset / sizeof(uint32_t) + MASK_COUNT_WORD);
            statusTensor_.SetValue(pair - startStatusIndex_, selected);
            total += selected;
        }
    }
    return total;
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ReadReceiveMaskTile(
    const RoceMaskCountTile& tile, LocalTensor<uint32_t>& rows)
{
    const uint32_t row = UB_ALIGN + maskBytes_;
    // Count flags cover the entire header and bitmap of each assigned expert/rank row.
    // Copy waits for the writers of its assigned rows before reading their bitmaps.
    for (uint32_t expert = 0U; expert < tile.experts; ++expert) {
        const uint32_t base = (tile.firstExpert + expert) * epWorldSize_;
        const uint32_t first =
            AscendC::Std::max(tile.firstRank, startStatusIndex_ > base ? startStatusIndex_ - base : 0U);
        const uint32_t end = AscendC::Std::min(tile.firstRank + tile.ranks, endStatusIndex_ - base);
        if (first >= end) {
            continue;
        }
        const uint64_t offset = static_cast<uint64_t>(tile.firstExpert + expert) * row;
        GlobalTensor<uint32_t> source;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(
            windowGM_ + maskAreaOffset_ + static_cast<uint64_t>(first) * maskCardBytes_ +
            offset / SPLIT_BLOCK_DATA_SIZE * SERVER_STATE_ALIGN + offset % SPLIT_BLOCK_DATA_SIZE));
        source.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        const uint32_t target = (expert * tile.ranks + first - tile.firstRank) * UB_ALIGN / sizeof(uint32_t);
        DataCopyPad(rows[target], source,
                    DataCopyExtParams{static_cast<uint16_t>(end - first), UB_ALIGN,
                                      static_cast<uint32_t>(maskCardBytes_ - UB_ALIGN), 0U, 0U},
                    DataCopyPadExtParams<uint32_t>{false, 0U, 0U, 0U});
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::PublishCountReady(uint32_t total)
{
    LocalTensor<uint64_t>& ready = countReadyBuf_;
    Duplicate(ready, opSequence_, UB_ALIGN / sizeof(uint64_t));
    DispatchSync<HardEvent::V_S, true>();
    ready.ReinterpretCast<uint32_t>().SetValue(2, total);
    GlobalTensor<uint64_t> global;
    global.SetGlobalBuffer(
        reinterpret_cast<__gm__ uint64_t*>(countReadyGM_ + static_cast<uint64_t>(aivId_) * UB_ALIGN));
    DispatchSync<HardEvent::S_MTE3, true>();
    DataCopy(global, ready, UB_ALIGN / sizeof(uint64_t));
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::CollectReceiveCounts()
{
    SplitToCore(rscvStatusNum_, 0U, aivUsedCumSum_, startStatusIndex_, endStatusIndex_, recStatusNumPerCore_);
    if (recStatusNumPerCore_ == 0U) {
        PublishCountReady(0U);
        return;
    }
    const auto first = GetCountTile(0U);
    const uint32_t expertTiles = Ceil(Ceil(endStatusIndex_, epWorldSize_) - first.firstExpert, first.experts);
    const uint32_t total = expertTiles * Ceil(epWorldSize_, first.ranks);
    for (uint32_t item = 0U; item < AscendC::Std::min(total, countMaskBufferNum_); ++item) {
        PrefetchCountFlags(GetCountTile(item), item);
    }
    uint32_t issued = 0U;
    uint32_t sum = 0U;
    for (uint32_t done = 0U; done < total; ++done) {
        do {
            while (issued < total && issued < done + countMaskBufferNum_ && IssueCountTile(issued, total)) {
                ++issued;
            }
        } while (issued == done);
        const uint32_t slot = done % countMaskBufferNum_;
        AscendC::WaitFlag<HardEvent::MTE2_S>(static_cast<TEventID>(slot));
        LocalTensor<uint32_t> rows =
            countMaskBuf_.ReinterpretCast<uint32_t>()[slot * MASK_TILE_BYTES / sizeof(uint32_t)];
        sum += ReadReceiveCounts(GetCountTile(done), rows);
    }
    if (recStatusNumPerCore_ != 0U && recStatusNumPerCore_ <= ROCE_VECTOR_COUNT_LIMIT) {
        DispatchSync<HardEvent::S_V, true>();
        if (OwnsCompleteExpertRows()) {
            VF_CALL<PrefixCountsVf>(reinterpret_cast<__local_mem__ uint32_t*>(statusTensor_.GetPhyAddr()),
                                    recStatusNumPerCore_, 0U);
            DispatchSync<HardEvent::V_S, true>();
            sum = statusTensor_.GetValue(recStatusNumPerCore_ - 1U);
        } else {
            VF_CALL<SumCountValuesVf>(reinterpret_cast<__local_mem__ uint32_t*>(statusTensor_.GetPhyAddr()),
                                      reinterpret_cast<__local_mem__ uint32_t*>(countReadyBuf_.GetPhyAddr()),
                                      recStatusNumPerCore_);
            DispatchSync<HardEvent::V_S, true>();
            sum = countReadyBuf_.ReinterpretCast<uint32_t>().GetValue(0U);
        }
    }
    PublishCountReady(sum);
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::PublishLocalServerHeader()
{
    GM_ADDR base = GetRoceDispatchAddr(GetRoceBaseByServerId(serverId_));
    GM_ADDR header = GetRoceReceiveAddr(base, serverId_);
    auto* activeBs = reinterpret_cast<__gm__ uint32_t*>(header + SERVER_ACTIVE_BS_OFFSET);
    AscendC::WriteGmByPassDCache(activeBs, activeMaskBsCnt_);
    AscendC::WriteGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(header + SPLIT_BLOCK_DATA_SIZE), opSequence_);
}

template <RoceDispatchTypeClass>
__aicore__ inline LocalTensor<uint8_t> MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitSenderBuffers()
{
    const uint32_t wireBytes = senderMaskBufferNum_ * MASK_TILE_BYTES;
    const uint32_t batchOffset = wireBytes + MASK_TILE_BLOCKS * UB_ALIGN;
    senderMaskBuf_ = LocalTensor<uint8_t>(TPosition::VECCALC, 0U, wireBytes);
    InitMaskFlagBuffer(wireBytes);
    LocalTensor<uint64_t> wire = senderMaskBuf_.ReinterpretCast<uint64_t>();
    const DataCopyParams flags{MASK_TILE_BLOCKS, FLAG_COPY_BLOCK, 0U, INSERT_FLAG_STRIDE};
    for (uint32_t slot = 0U; slot < senderMaskBufferNum_; ++slot) {
        DataCopy(wire[(slot * MASK_TILE_BYTES + SPLIT_BLOCK_DATA_SIZE) / sizeof(uint64_t)], commFlagTensor_, flags);
        AscendC::SetFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(slot));
    }
    DispatchSync<HardEvent::V_MTE3, true>();
    return LocalTensor<uint8_t>(TPosition::VECCALC, batchOffset, 3U * ROCE_WQEBB_BYTES);
}

template <RoceDispatchTypeClass>
template <bool SendMask, bool SendToken>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::SubmitServerBatch(
    uint32_t server, GM_ADDR source, LocalTensor<uint8_t> storage)
{
    const uint32_t localServer = static_cast<uint32_t>(serverId_);
    GM_ADDR base = GetRoceDispatchAddr(GetRoceBaseByServerId(localServer));
    GM_ADDR remote = GetRoceDispatchAddr(GetRoceBaseByServerId(server));
    if constexpr (SendMask) {
        auto maskBatch = hcomm_.MakeBatchHandle(ctx_.GetRoceHandleByServerId(server, localServer, ROCE_CHAN_MASK),
                                                storage, ROCE_WQEBB_BYTES, remote, base);
        hcomm_.WriteNbi(maskBatch, GetRoceMaskReceiveAddr(remote, localServer), GetRoceMaskSendAddr(base, server),
                        static_cast<uint32_t>(maskSlotBytes_));
        hcomm_.BatchCommit(maskBatch);
    }
    if constexpr (SendToken) {
        const uint32_t tokenBytes = static_cast<uint32_t>(
            SERVER_TOKEN_AREA_OFFSET + static_cast<uint64_t>(activeMaskBsCnt_) * serverRecordAlignLen_);
        auto dataBatch =
            hcomm_.MakeBatchHandle(ctx_.GetRoceHandleByServerId(server, localServer, ROCE_CHAN_TOKEN),
                                   storage[SendMask ? ROCE_WQEBB_BYTES : 0U], ROCE_WQEBB_BYTES, remote, base);
        hcomm_.WriteNbi(dataBatch, GetRoceReceiveAddr(remote, localServer), source, tokenBytes);
        hcomm_.BatchCommit(dataBatch);
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::HcclTokenDispatch()
{
    uint32_t first, end, count;
    SplitToCore(serverNum_, aivUsedCumSum_, aivUsedRemotComm_, first, end, count);
    const uint32_t localServer = static_cast<uint32_t>(serverId_);
    const bool parallelToken =
        serverNum_ == 2U && aivUsedRemotComm_ == 2U && rankSizePerServer_ == 16U && epWorldSize_ == 32U &&
        moeExpertNum_ == 384U && aivNum_ == 56U && aivUsedGather_ == 32U && axisBS_ == 32U && axisMaxBS_ == 32U &&
        axisH_ == 3584U && axisK_ == 8U && serverRecordAlignLen_ == 4096U && !isTokenMaskFlag_ && !isExpertMaskFlag_;
    if (count == 1U && first == localServer) {
        if (parallelToken) {
            // QuantAllTokens drained the local token writes before Process synchronized the AIVs.
            // This AIV owns only the token QP. The peer-server AIV still prepares and sends the masks.
            LocalTensor<uint8_t> storage(TPosition::VECCALC, 0U, 2U * ROCE_WQEBB_BYTES);
            const uint32_t padding =
                (ROCE_WQEBB_BYTES - reinterpret_cast<uintptr_t>(storage.GetPhyAddr()) % ROCE_WQEBB_BYTES) %
                ROCE_WQEBB_BYTES;
            GM_ADDR base = GetRoceDispatchAddr(GetRoceBaseByServerId(localServer));
            SubmitServerBatch<false, true>(localServer ^ 1U, GetRoceReceiveAddr(base, localServer), storage[padding]);
        }
        return;
    }
    const uint32_t cardBlocks = maskCardBytes_ / SERVER_STATE_ALIGN;
    const uint32_t ranksPerServer = static_cast<uint32_t>(rankSizePerServer_);
    uint32_t cardsPerTile = AscendC::Std::max(1U, MASK_TILE_BLOCKS / cardBlocks);
    if (senderMaskBufferNum_ > 1U && ranksPerServer > 1U && ranksPerServer <= cardsPerTile) {
        // Let MTE2 prefetch the second tile while MTE3 writes the first.
        cardsPerTile = Ceil(ranksPerServer, 2U);
    }
    const uint32_t tilesPerCard = Ceil(cardBlocks, MASK_TILE_BLOCKS);
    const uint32_t tiles = Ceil(ranksPerServer, cardsPerTile) * tilesPerCard;
    senderMaskBufferNum_ = AscendC::Std::min(senderMaskBufferNum_, tiles);
    LocalTensor<uint8_t> storage = InitSenderBuffers();
    GM_ADDR base = GetRoceDispatchAddr(GetRoceBaseByServerId(localServer));
    GM_ADDR source = GetRoceReceiveAddr(base, localServer);
    const uint32_t padding =
        (ROCE_WQEBB_BYTES - reinterpret_cast<uintptr_t>(storage.GetPhyAddr()) % ROCE_WQEBB_BYTES) % ROCE_WQEBB_BYTES;
    for (uint32_t server = first; server < end; ++server) {
        if (server == localServer) {
            continue; // CalCumSum forwards the local mask rows.
        }
        PrepareMaskServer(server, cardsPerTile, tilesPerCard, tiles);
        PipeBarrier<PIPE_MTE3>();
        if (parallelToken) {
            SubmitServerBatch<true, false>(server, source, storage[padding]);
        } else {
            SubmitServerBatch<true, true>(server, source, storage[padding]);
        }
    }
    for (uint32_t slot = 0U; slot < senderMaskBufferNum_; ++slot) {
        AscendC::WaitFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(slot));
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::CalServerSplitCore(
    uint32_t serverNum, uint32_t startAivId, uint32_t useAivNum, uint32_t& startServerId, uint32_t& endServerId,
    uint32_t& useAivPerServer, uint32_t& firstAivId)
{
    uint32_t relativeAivId = aivId_ - startAivId; // 相对Id
    useAivPerServer = useAivNum / serverNum;      // 每个server分几个核处理
    if (useAivPerServer > 0) { // 核数>=server数：一个server由多个核协作，当前核只负责其中1个server
        uint32_t remainderAivNum = useAivNum % serverNum;
        if (relativeAivId < remainderAivNum * (useAivPerServer + 1)) { // 落在前remainder个多核桶
            startServerId = relativeAivId / (useAivPerServer + 1);
            useAivPerServer += 1; // 前面的server多分一个核
            firstAivId = startAivId + startServerId * useAivPerServer;
        } else {
            startServerId = (relativeAivId - remainderAivNum) / useAivPerServer;
            firstAivId = startAivId + startServerId * useAivPerServer + remainderAivNum;
        }
        endServerId = startServerId + 1;
    } else { // 核数<server数：一个核负责多个server，按SplitToCore同构对server分片
        CalcSplitRange(serverNum, useAivNum, relativeAivId, startServerId, endServerId, useAivPerServer);
        useAivPerServer = 1; // 组内仅当前核，整段token都由本核处理
        firstAivId = aivId_;
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitPrefetchBuffers(uint32_t offset,
                                                                                              uint32_t depth,
                                                                                              uint32_t slotBytes)
{
    flagPrefetchDepth_ = depth;
    flagSlotWords_ = slotBytes / sizeof(uint64_t);
    flagPrefetchBuf_ = LocalTensor<uint64_t>(TPosition::VECCALC, offset, depth * flagSlotWords_);
    for (uint32_t slot = 0U; slot < depth; ++slot) {
        AscendC::SetFlag<HardEvent::V_MTE2>(static_cast<TEventID>(slot));
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ReleasePrefetchBuffers()
{
    for (uint32_t slot = 0U; slot < flagPrefetchDepth_; ++slot) {
        AscendC::WaitFlag<HardEvent::V_MTE2>(static_cast<TEventID>(slot));
    }
}

template <RoceDispatchTypeClass>
template <uint32_t srcStride>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::SubmitPrefetchedFlag(uint32_t slot,
                                                                                               GM_ADDR address,
                                                                                               uint32_t count)
{
    AscendC::WaitFlag<HardEvent::V_MTE2>(static_cast<TEventID>(slot));
    GlobalTensor<uint64_t> source;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(address));
    source.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    const uint32_t blocks = srcStride == 0U ? 1U : count;
    const uint32_t bytes = srcStride == 0U ? count * sizeof(uint64_t) : sizeof(uint64_t);
    LocalTensor<uint64_t> destination = flagPrefetchBuf_[slot * flagSlotWords_];
    DataCopyPadExtParams<uint64_t> pad{false, 0U, 0U, 0U};
    DataCopyPad<uint64_t, PaddingMode::Compact>(
        destination, source, DataCopyExtParams{static_cast<uint16_t>(blocks), bytes, srcStride, 0U, 0U}, pad);
    AscendC::SetFlag<HardEvent::MTE2_V>(static_cast<TEventID>(slot));
}

template <RoceDispatchTypeClass>
template <uint32_t srcStride>
__aicore__ inline bool MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::TestPrefetchedFlag(uint32_t slot,
                                                                                             GM_ADDR address,
                                                                                             uint32_t count)
{
    AscendC::WaitFlag<HardEvent::MTE2_V>(static_cast<TEventID>(slot));
    LocalTensor<uint64_t> flags = flagPrefetchBuf_[slot * flagSlotWords_];
    const bool ready = CheckFlagBySequence(flags, count);
    AscendC::SetFlag<HardEvent::V_MTE2>(static_cast<TEventID>(slot));
    if (!ready) {
        SubmitPrefetchedFlag<srcStride>(slot, address, count);
    }
    return ready;
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::IssueQuantInput(uint32_t token, uint32_t slot,
                                                                                          bool reuse)
{
    LocalTensor<XInType> input = inputBuf_.ReinterpretCast<XInType>()[slot * Align32(hAlignSize_) / sizeof(XInType)];
    ReadTokenData(token, input, reuse);
    AscendC::SetFlag<HardEvent::MTE2_V>(static_cast<TEventID>(slot));
    LocalTensor<XCommInType> plain = tokenDataBuf_[slot * serverRecordAlignLen_ / sizeof(XCommInType)];
    const uint64_t routeOffset = static_cast<uint64_t>(token) * axisK_;
    DataCopyPad(plain.template ReinterpretCast<int32_t>()[serverExpertIdsOffset_], expertIdsGMTensor_[routeOffset],
                DataCopyExtParams{1U, static_cast<uint32_t>(axisK_ * sizeof(int32_t)), 0U, 0U, 0U},
                DataCopyPadExtParams<int32_t>{false, 0U, 0U, 0U});
    DataCopyPad(plain.template ReinterpretCast<float>()[serverExpertScalesOffset_], expertScalesGMTensor_[routeOffset],
                DataCopyExtParams{1U, static_cast<uint32_t>(axisK_ * sizeof(float)), 0U, 0U, 0U},
                DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
    if (isExpertMaskFlag_) {
        DataCopyPad(quantExpertMaskBuf_[slot * Align32(axisK_)], xActiveMaskGMTensor_[routeOffset],
                    DataCopyExtParams{1U, axisK_, 0U, 0U, 0U}, DataCopyPadExtParams<bool>{false, 0U, 0U, 0U});
    }
    if constexpr (QuantMode == UNQUANT && IsSmoothScaleExist) {
        DataCopyPadExtParams<uint8_t> pad{true, 0U, 0U, 0U};
        DataCopyExtParams copy{1U, scaleInBytes_, 0U, 0U, 0U};
        LocalTensor<uint8_t> scale = plain.template ReinterpretCast<uint8_t>()[Align32(hOutSize_)];
        DataCopyPad(scale,
                    scalesGMTensor_.template ReinterpretCast<uint8_t>()[static_cast<uint64_t>(token) * scaleInBytes_],
                    copy, pad);
    }
    AscendC::SetFlag<HardEvent::MTE2_V>(static_cast<TEventID>(slot + quantBufferNum_));
}

template <RoceDispatchTypeClass>
__aicore__ inline bool MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::IssueGatherInput(
    GM_ADDR source, uint32_t index, uint32_t total, uint32_t first, uint32_t stride, bool local)
{
    const uint32_t slot = index % gatherInputBufferNum_;
    GM_ADDR token = source + static_cast<uint64_t>(first + index * stride) * serverRecordAlignLen_;
    if (!local && !TestPrefetchedFlag(slot, token + SPLIT_BLOCK_DATA_SIZE, serverRecordBlockCnt_)) {
        return false;
    }
    if (index >= gatherInputBufferNum_) {
        DispatchSync<HardEvent::S_MTE2, true>(static_cast<TEventID>(slot));
    }
    LocalTensor<XCommInType> input =
        inputBuf_.ReinterpretCast<XCommInType>()[slot * serverRecordAlignLen_ / sizeof(XCommInType)];
    ReadDataFromWindows<XCommInType, true>(token, serverRecordBlockCnt_, input);
    AscendC::SetFlag<HardEvent::MTE2_S>(static_cast<TEventID>(slot));
    const uint32_t next = index + gatherInputBufferNum_;
    if (!local && next < total) {
        GM_ADDR flags = source + static_cast<uint64_t>(first + next * stride) * serverRecordAlignLen_;
        SubmitPrefetchedFlag(slot, flags + SPLIT_BLOCK_DATA_SIZE, serverRecordBlockCnt_);
    }
    return true;
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitQuantBuffers()
{
    PipeBarrier<PIPE_ALL>();
    const uint32_t inputBytes = quantBufferNum_ * Align32(hAlignSize_);
    const uint32_t recordBytes = quantBufferNum_ * serverRecordAlignLen_;
    const uint32_t packetOffset = inputBytes + recordBytes;
    const uint32_t maskOffset = packetOffset + recordBytes;
    const uint32_t maskBytes = quantBufferNum_ * Align32(axisK_);
    uint32_t flagOffset = maskOffset + maskBytes;
    inputBuf_ = LocalTensor<uint8_t>(TPosition::VECCALC, 0U, inputBytes);
    tokenDataBuf_ = LocalTensor<XCommInType>(TPosition::VECCALC, inputBytes, recordBytes / sizeof(XCommInType));
    quantPacketBuf_ = LocalTensor<XCommInType>(TPosition::VECCALC, packetOffset, recordBytes / sizeof(XCommInType));
    quantExpertMaskBuf_ = LocalTensor<bool>(TPosition::VECCALC, maskOffset, maskBytes / sizeof(bool));
    if (isExpertMaskFlag_) {
        const uint32_t maskScratchBytes = Align32(axisK_ * sizeof(half)) + Align32(axisK_ * sizeof(int32_t));
        quantExpertMaskScratchBuf_ = LocalTensor<uint8_t>(TPosition::VECCALC, flagOffset, maskScratchBytes);
        flagOffset += maskScratchBytes;
    }
    if constexpr (QuantMode == MX_QUANT || QuantMode == MX_QUANT_CLIP || !Std::IsSame<ExpandXOutType, XType>::value) {
        // Only the vector pipe uses this scratch. Input and record slots rotate independently.
        const uint32_t scratchBytes = Align32(axisH_ * sizeof(float));
        quantInst_.floatLocalTemp_ = LocalTensor<float>(TPosition::VECCALC, flagOffset, scratchBytes / sizeof(float));
        flagOffset += scratchBytes;
    }
    for (uint32_t slot = 0U; slot < quantBufferNum_; ++slot) {
        AscendC::SetFlag<HardEvent::MTE3_V>(static_cast<TEventID>(slot));
    }
    const uint32_t flagBytes = Ceil(serverRecordBlockCnt_ * UB_ALIGN, SIZE_ALIGN_256) * SIZE_ALIGN_256;
    commFlagTensor_ = LocalTensor<uint64_t>(TPosition::VECCALC, flagOffset, flagBytes / sizeof(uint64_t));
    Duplicate(commFlagTensor_, opSequence_, flagBytes / sizeof(uint64_t));
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ReadTokenData(uint32_t tokenIndex,
                                                                                        LocalTensor<XInType>& tokenData,
                                                                                        bool reuse)
{
    if constexpr (QuantMode == MX_QUANT || QuantMode == MX_QUANT_CLIP) {
        QuantCleanTensor(tokenData);
    } else if (reuse) {
        DispatchSync<HardEvent::V_MTE2, true>();
    }
    if constexpr (Std::IsSame<XInType, fp8_e5m2_t>::value || Std::IsSame<XInType, fp8_e4m3fn_t>::value ||
                  Std::IsSame<XInType, hifloat8_t>::value) {
        DataCopyPadParams pad{true, 0U, 0U, 0U};
        DataCopyParams copy{1U, static_cast<uint16_t>(copyInAxisH_ * sizeof(XInType)), 0U, 0U};
        DataCopyPad(tokenData, xGMTensor_[static_cast<uint64_t>(tokenIndex) * copyInAxisH_], copy, pad);
    } else {
        DataCopyPadExtParams<XInType> pad{true, 0U, 0U, 0U};
        DataCopyExtParams copy{1U, static_cast<uint32_t>(copyInAxisH_ * sizeof(XInType)), 0U, 0U, 0U};
        DataCopyPad(tokenData, xGMTensor_[static_cast<uint64_t>(tokenIndex) * copyInAxisH_], copy, pad);
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::QuantToken(
    LocalTensor<XInType>& xInTensor, LocalTensor<XCommInType>& xOutTensor, uint32_t slot)
{
    xOutTensor = tokenDataBuf_[slot * serverRecordAlignLen_ / sizeof(XCommInType)];
    if constexpr (QuantMode == MX_QUANT) {
        quantInst_.QuantDynamicMx(xOutTensor, xInTensor);
    } else if constexpr (QuantMode == MX_QUANT_CLIP) {
        quantInst_.QuantDynamicMxClip(xOutTensor, xInTensor);
    } else if constexpr (!Std::IsSame<ExpandXOutType, XType>::value) {
        LocalTensor<float> floatLocalTemp = quantInst_.floatLocalTemp_;
        Cast(floatLocalTemp, xInTensor, RoundMode::CAST_NONE, copyInAxisH_);
        Cast(xOutTensor, floatLocalTemp, RoundMode::CAST_ROUND, copyInAxisH_);
    } else {
        DataCopy(xOutTensor, xInTensor, Align32(copyInAxisH_ * sizeof(XInType)) / sizeof(XCommInType));
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::WriteToken(
    uint32_t tokenIndex, LocalTensor<XCommInType>& xOutTensor, uint32_t slot)
{
    GM_ADDR sourceSlot =
        GetRoceReceiveAddr(GetRoceDispatchAddr(GetRoceBaseByServerId(static_cast<uint32_t>(serverId_))),
                           static_cast<uint32_t>(serverId_)) +
        SERVER_TOKEN_AREA_OFFSET + static_cast<uint64_t>(tokenIndex) * serverRecordAlignLen_;
    AscendC::WaitFlag<HardEvent::MTE3_V>(static_cast<TEventID>(slot));
    LocalTensor<XCommInType> flagged = quantPacketBuf_[slot * serverRecordAlignLen_ / sizeof(XCommInType)];
    WriteDataToWinOut<XCommInType, true>(xOutTensor, flagged, sourceSlot, serverRecordBlockCnt_);
    AscendC::SetFlag<HardEvent::MTE3_V>(static_cast<TEventID>(slot));
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::FinishQuantMetadata(
    LocalTensor<XCommInType>& output, uint32_t token, uint32_t slot)
{
    const uint64_t route = (static_cast<uint64_t>(token) << 32U) | epRankId_;
    LocalTensor<uint64_t> header = output.template ReinterpretCast<uint64_t>()[serverTripleOffset_ / 2U];
    Duplicate(header, route, UB_ALIGN / sizeof(uint64_t));
    AscendC::WaitFlag<HardEvent::MTE2_V>(static_cast<TEventID>(slot + quantBufferNum_));
    if (isExpertMaskFlag_) {
        LocalTensor<half> halfMask = quantExpertMaskScratchBuf_.ReinterpretCast<half>();
        LocalTensor<int32_t> intMask =
            quantExpertMaskScratchBuf_.ReinterpretCast<int32_t>()[Align32(axisK_ * sizeof(half)) / sizeof(int32_t)];
        ApplyExpertMask(output.template ReinterpretCast<int32_t>()[serverExpertIdsOffset_],
                        quantExpertMaskBuf_[slot * Align32(axisK_)], halfMask, intMask, axisK_);
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::QuantAllTokens()
{
    if (aivId_ + 1U == aivNum_) {
        PublishLocalServerHeader();
    }
    const uint32_t count = aivId_ < activeMaskBsCnt_ ? Ceil(activeMaskBsCnt_ - aivId_, aivNum_) : 0U;
    quantBufferNum_ = AscendC::Std::min(quantBufferNum_, count);
    if (count == 0U) {
        return;
    }
    InitQuantBuffers();
    for (uint32_t slot = 0U; slot < quantBufferNum_; ++slot) {
        IssueQuantInput(aivId_ + slot * aivNum_, slot, false);
    }
    for (uint32_t item = 0U; item < count; ++item) {
        const uint32_t slot = item % quantBufferNum_;
        const uint32_t token = aivId_ + item * aivNum_;
        AscendC::WaitFlag<HardEvent::MTE2_V>(static_cast<TEventID>(slot));
        LocalTensor<XInType> input =
            inputBuf_.ReinterpretCast<XInType>()[slot * Align32(hAlignSize_) / sizeof(XInType)];
        LocalTensor<XCommInType> output;
        QuantToken(input, output, slot);
        FinishQuantMetadata(output, token, slot);
        WriteToken(token, output, slot);
        if (item + quantBufferNum_ < count) {
            IssueQuantInput(token + quantBufferNum_ * aivNum_, slot, true);
        }
    }
    for (uint32_t slot = 0U; slot < quantBufferNum_; ++slot) {
        AscendC::WaitFlag<HardEvent::MTE3_V>(static_cast<TEventID>(slot));
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline LocalTensor<uint32_t> MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitGatherTokenBuffer()
{
    const uint32_t inputBytes = gatherInputBufferNum_ * serverRecordAlignLen_;
    const uint32_t tokenBytes = gatherInputBufferNum_ * hCommuSize_;
    const uint32_t packetOffset = inputBytes + tokenBytes;
    const uint32_t packetBytes = gatherPacketBufferNum_ * hCommuSize_;
    const uint32_t flagOffset = packetOffset + packetBytes;
    const uint32_t flagBytes = Ceil(maxBlockCnt_ * UB_ALIGN, SIZE_ALIGN_256) * SIZE_ALIGN_256;
    const uint32_t prefetchOffset = flagOffset + flagBytes;
    const uint32_t flagCheckSize = GetFlagCheckBufferSize(serverRecordBlockCnt_);
    const uint32_t bitmapOffset = prefetchOffset + gatherInputBufferNum_ * flagCheckSize;
    const uint32_t minGroupCores = AscendC::Std::max(1U, aivUsedGather_ / (serverNum_ - 1U));
    gatherBs32Pair_ = axisBS_ == 32U && axisMaxBS_ == 32U && axisH_ == 3584U && axisK_ == 8U && epWorldSize_ == 32U &&
                      serverNum_ == 2U && aivUsedGather_ == 32U && gatherInputBufferNum_ >= 2U &&
                      serverRecordAlignLen_ == 4096U && !isTokenMaskFlag_ && !isExpertMaskFlag_;
    const uint32_t bitmapBytes = Ceil(combineBitmapTokenNum_, minGroupCores) * UB_ALIGN;

    inputBuf_ = LocalTensor<uint8_t>(TPosition::VECCALC, 0U, inputBytes);
    tokenDataBuf_ = LocalTensor<XCommInType>(TPosition::VECCALC, inputBytes, tokenBytes / sizeof(XCommInType));
    gatherPacketBuf_ = LocalTensor<XCommInType>(TPosition::VECCALC, packetOffset, packetBytes / sizeof(XCommInType));
    gatherPacketSlot_ = 0U;
    for (uint32_t slot = 0U; slot < gatherPacketBufferNum_; ++slot) {
        SetFlag<HardEvent::MTE3_V>(static_cast<TEventID>(slot));
    }
    InitPrefetchBuffers(prefetchOffset, gatherInputBufferNum_, flagCheckSize);
    commFlagTensor_ = LocalTensor<uint64_t>(TPosition::VECCALC, flagOffset, flagBytes / sizeof(uint64_t));
    combineBitmapTensor_ = LocalTensor<uint32_t>(TPosition::VECCALC, bitmapOffset, bitmapBytes / sizeof(uint32_t));
    fastGatherPack_ = axisBS_ == 32U && axisH_ == 3584U && axisK_ == 8U && epWorldSize_ == 32U && serverNum_ == 2U &&
                      sizeof(XCommInType) == 1U && blockCntPerTokenToExpert_ == 8U &&
                      tokenQuantAlign_ == 3712 / sizeof(uint32_t) && expertScaleAlign_ == 3744 / sizeof(uint32_t) &&
                      gatherPacketBufferNum_ <= EVENT_ID7;
    if (!gatherBs32Pair_ || !fastGatherPack_) {
        Duplicate<uint64_t>(commFlagTensor_, opSequence_, flagBytes / sizeof(uint64_t));
    }
    if (fastGatherPack_ && !gatherBs32Pair_) {
        const DataCopyParams flags{8U, FLAG_COPY_BLOCK, 0U, INSERT_FLAG_STRIDE};
        auto packets = gatherPacketBuf_.template ReinterpretCast<uint64_t>();
        for (uint32_t slot = 0U; slot < gatherPacketBufferNum_; ++slot) {
            SetFlag<HardEvent::MTE3_S>(static_cast<TEventID>(slot));
            DataCopy(packets[(slot * hCommuSize_ + SPLIT_BLOCK_DATA_SIZE) / sizeof(uint64_t)], commFlagTensor_, flags);
        }
    }
    return LocalTensor<uint32_t>(TPosition::VECCALC, bitmapOffset + bitmapBytes,
                                 GetFlagCheckBufferSize(1U) / sizeof(uint32_t));
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::PrefetchGatherHeader(uint32_t server)
{
    GM_ADDR header = GetRoceReceiveAddr(GetRoceDispatchAddr(GetRoceBaseByServerId(serverId_)), server);
    SubmitPrefetchedFlag<0U>(0U, header + SPLIT_BLOCK_DATA_SIZE, 1U);
}

template <RoceDispatchTypeClass>
__aicore__ inline uint32_t MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::WaitStatusFlag(
    uint32_t serverIdx, LocalTensor<uint32_t>& tokenCntTensor)
{
    if (serverIdx == static_cast<uint32_t>(serverId_)) {
        return activeMaskBsCnt_;
    }
    GlobalTensor<uint32_t> statusCntGlobal;
    GM_ADDR header =
        GetRoceReceiveAddr(GetRoceDispatchAddr(GetRoceBaseByServerId(static_cast<uint32_t>(serverId_))), serverIdx);
    statusCntGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(header + SERVER_ACTIVE_BS_OFFSET));
    while (!TestPrefetchedFlag<0U>(0U, header + SPLIT_BLOCK_DATA_SIZE, 1U)) {
    }
    DataCopyPad(tokenCntTensor, statusCntGlobal, DataCopyExtParams{1U, sizeof(uint32_t), 0U, 0U, 0U},
                DataCopyPadExtParams<uint32_t>{false, 0U, 0U, 0U});
    DispatchSync<HardEvent::MTE2_S, true>();
    return tokenCntTensor.GetValue(0);
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::FillKAndScale(
    LocalTensor<XOutType>& xOutTensor, uint32_t k, float expertScale)
{
    LocalTensor<int32_t> xOutTint32 = xOutTensor.template ReinterpretCast<int32_t>();
    LocalTensor<float> xOutTfloat = xOutTensor.template ReinterpretCast<float>();
    // 覆写 k/scale 前，等待首次 UB 搬运及上一专家的 Vector 读取完成。
    DispatchSync<HardEvent::V_S, true>();
    xOutTint32(tokenQuantAlign_ + 2) = k;
    xOutTfloat(expertScaleAlign_) = expertScale;
    DispatchSync<HardEvent::S_V, true>();
}

template <RoceDispatchTypeClass>
template <typename T, bool disableL2>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::WriteDataToWinOut(LocalTensor<T>& xOutTensor,
                                                                                            LocalTensor<T>& xTempTensor,
                                                                                            GM_ADDR rankGM,
                                                                                            uint32_t blockCnt)
{
    DataCopyParams insertDataParams = {static_cast<uint16_t>(blockCnt), COMM_COPY_BLOCK, 0U, INSERT_DATA_STRIDE};
    DataCopyParams insertFlagParams = {static_cast<uint16_t>(blockCnt), FLAG_COPY_BLOCK, 0U, INSERT_FLAG_STRIDE};
    LocalTensor<uint64_t> xFlagTensor = xTempTensor.template ReinterpretCast<uint64_t>();
    // A5 的 UB 到 UB 搬运走 V 管线。
    DataCopy(xTempTensor, xOutTensor, insertDataParams);
    DataCopy(xFlagTensor[SPLIT_BLOCK_DATA_SIZE / sizeof(uint64_t)], commFlagTensor_, insertFlagParams);
    DispatchSync<HardEvent::V_MTE3, true>();
    uint32_t copyCount = blockCnt * SERVER_STATE_ALIGN / sizeof(T);
    GlobalTensor<T> dataDstWinGMTensor;
    dataDstWinGMTensor.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(rankGM));
    if constexpr (disableL2) {
        dataDstWinGMTensor.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    DataCopy(dataDstWinGMTensor, xTempTensor, copyCount);
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ProcessToken(
    LocalTensor<XCommInType>& xInTensor, GM_ADDR rankGM, uint32_t topKIndex, float expertScale, uint32_t sourceRank,
    uint32_t tokenId)
{
    const auto event = static_cast<TEventID>(gatherPacketSlot_);
    AscendC::WaitFlag<HardEvent::MTE3_V>(event);
    LocalTensor<XCommInType> flagged = gatherPacketBuf_[gatherPacketSlot_ * hCommuSize_ / sizeof(XCommInType)];
    if (fastGatherPack_) {
        constexpr uint32_t fullBlocks = GATHER_WIRE_PREFIX_BLOCKS;
        constexpr uint32_t prefixBytes = fullBlocks * SERVER_STATE_ALIGN;
        constexpr uint32_t payloadTailBytes = 3712U - fullBlocks * SPLIT_BLOCK_DATA_SIZE;
        constexpr uint32_t triple = (prefixBytes + payloadTailBytes) / sizeof(uint32_t);
        constexpr uint32_t weight = triple + UB_ALIGN / sizeof(uint32_t);
        if (gatherBs32Pair_) {
            // The two fixed pair input slots keep the source record and its eight epoch flags.
            // V writes disjoint output regions. The tail patches only the expert route and weight.
            constexpr uint32_t topKLane = payloadTailBytes / sizeof(uint32_t) + 2U - GATHER_VECTOR_WORDS;
            constexpr uint32_t weightLane = (payloadTailBytes + UB_ALIGN) / sizeof(uint32_t) - GATHER_VECTOR_WORDS;
            DataCopy(flagged, xInTensor, prefixBytes);
            LocalTensor<XCommInType> targetTail = flagged[prefixBytes];
            LocalTensor<XCommInType> sourceTail = xInTensor[prefixBytes];
            VF_CALL<CopyGatherWireTailVf>(reinterpret_cast<__local_mem__ uint32_t*>(targetTail.GetPhyAddr()),
                                          reinterpret_cast<__local_mem__ uint32_t*>(sourceTail.GetPhyAddr()), topKLane,
                                          weightLane, topKIndex, expertScale);
        } else {
            // V writes the quantized data and scales. S owns the disjoint per-route metadata.
            const DataCopyParams payload{fullBlocks, COMM_COPY_BLOCK, 0U, INSERT_DATA_STRIDE};
            DataCopy(flagged, xInTensor, payload);
            DataCopy(flagged[prefixBytes], xInTensor[fullBlocks * SPLIT_BLOCK_DATA_SIZE], payloadTailBytes);
            AscendC::WaitFlag<HardEvent::MTE3_S>(event);
            auto route = flagged.template ReinterpretCast<uint32_t>();
            route.SetValue(triple, sourceRank);
            route.SetValue(triple + 1U, tokenId);
            route.SetValue(triple + 2U, topKIndex);
            flagged.template ReinterpretCast<float>().SetValue(weight, expertScale);
            DispatchSync<HardEvent::S_MTE3, true>();
        }
        DispatchSync<HardEvent::V_MTE3, true>();
        GlobalTensor<XCommInType> target;
        target.SetGlobalBuffer(reinterpret_cast<__gm__ XCommInType*>(rankGM));
        target.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        DataCopy(target, flagged, hCommuSize_ / sizeof(XCommInType));
        if (!gatherBs32Pair_) {
            SetFlag<HardEvent::MTE3_S>(event);
        }
    } else {
        FillKAndScale(xInTensor, topKIndex, expertScale);
        WriteDataToWinOut<XCommInType, true>(xInTensor, flagged, rankGM, blockCntPerTokenToExpert_);
    }
    SetFlag<HardEvent::MTE3_V>(event);
    if (++gatherPacketSlot_ == gatherPacketBufferNum_) {
        gatherPacketSlot_ = 0U;
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline bool MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::IsInSameServer(uint32_t targetRankId)
{
    return targetRankId / rankSizePerServer_ == serverId_;
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::QuantCleanTensor(
    LocalTensor<XInType>& tokenData)
{
    LocalTensor<uint8_t> singleByteTok = tokenData.template ReinterpretCast<uint8_t>();
    Duplicate(singleByteTok, QUANT_PADDING_VALUE, hAlignSize_);
    DispatchSync<HardEvent::V_MTE2, true>();
}

template <RoceDispatchTypeClass>
__aicore__ inline uint64_t MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::GetCombineServerInfoOffset(
    uint32_t serverIdx) const
{
    return static_cast<uint64_t>(serverIdx) * (combineBitmapTokenNum_ + UB_ALIGN / sizeof(uint32_t));
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::StoreTokenBitmap(uint32_t serverIdx,
                                                                                           uint32_t tokenId,
                                                                                           uint32_t bitmap,
                                                                                           uint32_t tokenStride)
{
    const uint64_t offset = GetCombineServerInfoOffset(serverIdx) + UB_ALIGN / sizeof(uint32_t) + tokenId;
    if (gatherBs32Pair_) {
        // Each lane owns one word per source server. Combine starts after this kernel ends.
        AscendC::WriteGmByPassDCache(combineServerInfoGMTensor_.GetPhyAddr(offset), bitmap);
        return;
    }
    const uint32_t source = tokenId / tokenStride * (UB_ALIGN / sizeof(uint32_t));
    combineBitmapTensor_.SetValue(source, bitmap);
    DispatchSync<HardEvent::S_MTE3, true>();
    DataCopyPad(combineServerInfoGMTensor_[offset], combineBitmapTensor_[source],
                DataCopyExtParams{1U, uint32_t(sizeof(uint32_t)), 0U, 0U, 0U});
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::SendToExpert(
    LocalTensor<XCommInType>& recvTmpTensor, uint32_t serverIdx, uint32_t tokenStride, uint32_t bufferIndex)
{
    if (gatherBs32Pair_ && rankSizePerServer_ == 16U && moeExpertNum_ == 384U) {
        SendToExpertRoutes<true>(recvTmpTensor, serverIdx, tokenStride, bufferIndex);
    } else {
        SendToExpertRoutes<false>(recvTmpTensor, serverIdx, tokenStride, bufferIndex);
    }
}

template <RoceDispatchTypeClass>
template <bool FixedLayout>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::SendToExpertRoutes(
    LocalTensor<XCommInType>& recvTmpTensor, uint32_t serverIdx, uint32_t tokenStride, uint32_t bufferIndex)
{
    LocalTensor<XCommInType> tokenData;
    LocalTensor<uint32_t> routing = recvTmpTensor.template ReinterpretCast<uint32_t>();
    LocalTensor<float> weights = recvTmpTensor.template ReinterpretCast<float>();
    const bool forwardWire = gatherBs32Pair_ && fastGatherPack_;
    const uint32_t flagWords = forwardWire ? GATHER_WIRE_FLAG_WORDS : 0U;
    const uint32_t sourceRank = routing.GetValue(serverTripleOffset_ + flagWords);
    const uint32_t tokenId = routing.GetValue(serverTripleOffset_ + flagWords + 1U);
    const uint32_t expertsPerRank = FixedLayout ? 12U : moeExpertNumPerRank_;
    const uint32_t routes = FixedLayout ? 8U : axisK_;
    uint32_t bitmap = 0U;
    for (uint32_t k = 0U; k < routes; ++k) {
        const uint32_t expertId = routing.GetValue(serverExpertIdsOffset_ + flagWords + k);
        uint32_t targetRank;
        uint32_t localExpert;
        if constexpr (FixedLayout) {
            // Each server owns one continuous range of 16 ranks with 12 experts each.
            const uint32_t inServer = expertId - startRankId_ * 12U;
            if (inServer >= 16U * 12U) {
                continue;
            }
            const uint32_t rankInServer = inServer / 12U;
            targetRank = startRankId_ + rankInServer;
            localExpert = inServer - rankInServer * 12U;
        } else {
            if (expertId >= moeExpertNum_) {
                continue;
            }
            targetRank = expertId / expertsPerRank;
            if (!IsInSameServer(targetRank)) {
                continue;
            }
            localExpert = expertId % expertsPerRank;
        }
        if (bitmap == 0U) {
            if (forwardWire) {
                tokenData = recvTmpTensor;
            } else {
                tokenData = tokenDataBuf_[bufferIndex * hCommuSize_ / sizeof(XCommInType)];
                DataCopy(tokenData, recvTmpTensor, hScaleIdxSize_ / sizeof(XCommInType));
            }
        }
        bitmap |= 1U << k;
        const uint64_t pair = static_cast<uint64_t>(sourceRank) * expertsPerRank + localExpert;
        GM_ADDR target = GetWindAddrByRankId(targetRank) + (pair * axisMaxBS_ + tokenId) * expertTokenStride_;
        ProcessToken(tokenData, target, k, weights.GetValue(serverExpertScalesOffset_ + flagWords + k), sourceRank,
                     tokenId);
    }
    StoreTokenBitmap(serverIdx, tokenId, bitmap, tokenStride);
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::WaitToken(uint32_t tokenCnt,
                                                                                    uint32_t serverIdx,
                                                                                    uint32_t startTokenIdx,
                                                                                    uint32_t tokenStride)
{
    GM_ADDR source =
        GetRoceReceiveAddr(GetRoceDispatchAddr(GetRoceBaseByServerId(serverId_)), serverIdx) + SERVER_TOKEN_AREA_OFFSET;
    const bool local = serverIdx == static_cast<uint32_t>(serverId_);
    for (uint32_t item = 0U; !local && item < AscendC::Std::min(tokenCnt, gatherInputBufferNum_); ++item) {
        GM_ADDR token = source + static_cast<uint64_t>(startTokenIdx + item * tokenStride) * serverRecordAlignLen_;
        SubmitPrefetchedFlag(item, token + SPLIT_BLOCK_DATA_SIZE, serverRecordBlockCnt_);
    }
    uint32_t issued = 0U;
    for (uint32_t done = 0U; done < tokenCnt; ++done) {
        do {
            while (issued < tokenCnt && issued < done + gatherInputBufferNum_ &&
                   IssueGatherInput(source, issued, tokenCnt, startTokenIdx, tokenStride, local)) {
                ++issued;
            }
        } while (issued == done);
        const uint32_t slot = done % gatherInputBufferNum_;
        AscendC::WaitFlag<HardEvent::MTE2_S>(static_cast<TEventID>(slot));
        LocalTensor<XCommInType> input =
            inputBuf_.ReinterpretCast<XCommInType>()[slot * serverRecordAlignLen_ / sizeof(XCommInType)];
        SendToExpert(input, serverIdx, tokenStride, slot);
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::GatherServerTokens(
    uint32_t serverIdx, uint32_t firstAivId, uint32_t useAivPerServer, LocalTensor<uint32_t>& serverFlagTensor)
{
    const uint32_t tokenCount = WaitStatusFlag(serverIdx, serverFlagTensor);
    const uint32_t firstToken = aivId_ - firstAivId;
    if (firstToken == 0U) {
        AscendC::WriteGmByPassDCache(combineServerInfoGMTensor_.GetPhyAddr(GetCombineServerInfoOffset(serverIdx)),
                                     ROCE_ASSIST_TOKEN_COUNT_TAG ^ tokenCount);
    }
    const uint32_t count = firstToken < tokenCount ? Ceil(tokenCount - firstToken, useAivPerServer) : 0U;
    WaitToken(count, serverIdx, firstToken, useAivPerServer);
}

template <RoceDispatchTypeClass>
__aicore__ inline uint32_t MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ReadGatherActiveTokens(GM_ADDR header)
{
    auto* epoch = reinterpret_cast<__gm__ uint64_t*>(header + SPLIT_BLOCK_DATA_SIZE);
    if (AscendC::ReadGmByPassDCache(epoch) != opSequence_) {
        return ~uint32_t{0};
    }
    return AscendC::ReadGmByPassDCache(reinterpret_cast<__gm__ uint32_t*>(header + SERVER_ACTIVE_BS_OFFSET));
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::IssueGatherPairInput(GM_ADDR address,
                                                                                               uint32_t slot)
{
    auto input = inputBuf_.template ReinterpretCast<XCommInType>()[slot * serverRecordAlignLen_ / sizeof(XCommInType)];
    if (fastGatherPack_) {
        GlobalTensor<XCommInType> source;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ XCommInType*>(address));
        source.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        DataCopy(input, source, serverRecordAlignLen_ / sizeof(XCommInType));
    } else {
        ReadDataFromWindows<XCommInType, true>(address, serverRecordBlockCnt_, input);
    }
    AscendC::SetFlag<HardEvent::MTE2_S>(static_cast<TEventID>(slot));
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ConsumeGatherPairInput(uint32_t server,
                                                                                                 uint32_t slot)
{
    AscendC::WaitFlag<HardEvent::MTE2_S>(static_cast<TEventID>(slot));
    auto input = inputBuf_.template ReinterpretCast<XCommInType>()[slot * serverRecordAlignLen_ / sizeof(XCommInType)];
    SendToExpert(input, server, aivUsedGather_, slot);
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::GatherBs32Pair(uint32_t lane)
{
    constexpr uint32_t unset = ~uint32_t{0};
    const uint32_t local = static_cast<uint32_t>(serverId_);
    const uint32_t peer = local ^ 1U;
    GM_ADDR base = GetRoceDispatchAddr(GetRoceBaseByServerId(local));
    GM_ADDR localHeader = GetRoceReceiveAddr(base, local);
    GM_ADDR peerHeader = GetRoceReceiveAddr(base, peer);
    const auto tokenOffset = SERVER_TOKEN_AREA_OFFSET + static_cast<uint64_t>(lane) * serverRecordAlignLen_;
    GM_ADDR peerToken = peerHeader + tokenOffset;
    GM_ADDR peerFlags = peerToken + SPLIT_BLOCK_DATA_SIZE;
    IssueGatherPairInput(localHeader + tokenOffset, 0U);
    uint32_t peerCount = ReadGatherActiveTokens(peerHeader);
    const bool prefetched = peerCount != unset && lane < peerCount;
    if (prefetched) {
        SubmitPrefetchedFlag(1U, peerFlags, serverRecordBlockCnt_);
    }
    const bool remoteReady = prefetched && TestPrefetchedFlag(1U, peerFlags, serverRecordBlockCnt_);
    if (remoteReady) {
        IssueGatherPairInput(peerToken, 1U);
        ConsumeGatherPairInput(peer, 1U);
    }
    ConsumeGatherPairInput(local, 0U);
    while (peerCount == unset) {
        peerCount = ReadGatherActiveTokens(peerHeader);
    }
    if (!remoteReady && lane < peerCount) {
        if (!prefetched) {
            SubmitPrefetchedFlag(1U, peerFlags, serverRecordBlockCnt_);
        }
        while (!TestPrefetchedFlag(1U, peerFlags, serverRecordBlockCnt_)) {
        }
        IssueGatherPairInput(peerToken, 1U);
        ConsumeGatherPairInput(peer, 1U);
    }
    if (lane == 0U) {
        AscendC::WriteGmByPassDCache(combineServerInfoGMTensor_.GetPhyAddr(GetCombineServerInfoOffset(local)),
                                     ROCE_ASSIST_TOKEN_COUNT_TAG ^ activeMaskBsCnt_);
        AscendC::WriteGmByPassDCache(combineServerInfoGMTensor_.GetPhyAddr(GetCombineServerInfoOffset(peer)),
                                     ROCE_ASSIST_TOKEN_COUNT_TAG ^ peerCount);
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::GatherTokenFrRemote()
{
    LocalTensor<uint32_t> serverFlagTensor = InitGatherTokenBuffer();
    const uint32_t firstGather = aivUsedCumSum_ + aivUsedRemotComm_;
    if (gatherBs32Pair_) {
        GatherBs32Pair(aivId_ - firstGather);
    } else {
        uint32_t first, end, groupSize, groupBegin;
        CalServerSplitCore(serverNum_ - 1U, firstGather, aivUsedGather_, first, end, groupSize, groupBegin);
        if (first < end) {
            PrefetchGatherHeader(first < static_cast<uint32_t>(serverId_) ? first : first + 1U);
        }
        GatherServerTokens(serverId_, firstGather, aivUsedGather_, serverFlagTensor);
        DispatchSync<HardEvent::MTE3_S, true>();
        DispatchSync<HardEvent::MTE3_MTE2, true>();
        for (uint32_t index = first; index < end; ++index) {
            const uint32_t server = index < static_cast<uint32_t>(serverId_) ? index : index + 1U;
            GatherServerTokens(server, groupBegin, groupSize, serverFlagTensor);
            if (index + 1U < end) {
                PrefetchGatherHeader(index + 1U < static_cast<uint32_t>(serverId_) ? index + 1U : index + 2U);
            }
            DispatchSync<HardEvent::MTE3_S, true>();
            DispatchSync<HardEvent::MTE3_MTE2, true>();
        }
    }
    ReleasePrefetchBuffers();
    for (uint32_t slot = 0U; slot < gatherPacketBufferNum_; ++slot) {
        AscendC::WaitFlag<HardEvent::MTE3_V>(static_cast<TEventID>(slot));
        if (fastGatherPack_ && !gatherBs32Pair_) {
            AscendC::WaitFlag<HardEvent::MTE3_S>(static_cast<TEventID>(slot));
        }
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline bool MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::IssueCopyPair(uint32_t& pair, uint32_t end,
                                                                                        uint32_t slot)
{
    while (pair < end) {
        const uint32_t current = pair++;
        const uint32_t previous = current == 0U ? 0U : sendCntTensor_.GetValue(current - 1U - copyPrefixStart_);
        if (sendCntTensor_.GetValue(current - copyPrefixStart_) == previous) {
            continue;
        }
        const uint32_t rowBytes = UB_ALIGN + maskBytes_;
        GM_ADDR card = windowGM_ + maskAreaOffset_ + static_cast<uint64_t>(current % epWorldSize_) * maskCardBytes_;
        LocalTensor<uint8_t> mask = localCopyMaskBuf_[slot * rowBytes];
        ReadMaskRows(card, current / epWorldSize_ * rowBytes, rowBytes, mask);
        AscendC::SetFlag<HardEvent::MTE2_S>(static_cast<TEventID>(slot));
        copyPairs_[slot] = current;
        return true;
    }
    return false;
}

template <RoceDispatchTypeClass>
__aicore__ inline GM_ADDR MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::GetCopyPairBase(uint32_t pair)
{
    const uint32_t rank = epWorldSize_ == 32U ? pair & 31U : pair % epWorldSize_;
    const uint32_t localExpert = epWorldSize_ == 32U ? pair >> 5U : pair / epWorldSize_;
    const uint64_t expert = static_cast<uint64_t>(rank) * moeExpertNumPerRank_ + localExpert;
    return windowGM_ + expert * axisMaxBS_ * expertTokenStride_;
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::SubmitCopyFlag(GM_ADDR sourceBase,
                                                                                         uint32_t ordinal,
                                                                                         uint32_t destination,
                                                                                         uint32_t slot)
{
    GM_ADDR source = sourceBase + static_cast<uint64_t>(pendingTokenIds_.GetValue(ordinal)) * expertTokenStride_;
    copyTokenSources_[slot] = source;
    copyFlagPositions_[slot] = destination + ordinal;
    copyFlagActive_[slot] = true;
    SubmitPrefetchedFlag(slot, source + SPLIT_BLOCK_DATA_SIZE, blockCntPerTokenToExpert_);
}

template <RoceDispatchTypeClass>
__aicore__ inline bool MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::IssueCopyToken(uint32_t slot,
                                                                                         uint32_t queueSlot)
{
    if (!copyFlagActive_[slot]) {
        return false;
    }
    GM_ADDR source = copyTokenSources_[slot];
    if (!TestPrefetchedFlag(slot, source + SPLIT_BLOCK_DATA_SIZE, blockCntPerTokenToExpert_)) {
        return false;
    }
    AscendC::WaitFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(queueSlot));
    const uint32_t slotBytes = blockCntPerTokenToExpert_ * SPLIT_BLOCK_DATA_SIZE;
    LocalTensor<XOutType> token = copyTokenBuf_[queueSlot * slotBytes / sizeof(XOutType)];
    ReadDataFromWindows<XOutType, true>(source, blockCntPerTokenToExpert_, token);
    AscendC::SetFlag<HardEvent::MTE2_MTE3>(static_cast<TEventID>(queueSlot));
    copyPayloadPositions_[queueSlot] = copyFlagPositions_[slot];
    copyFlagActive_[slot] = false;
    return true;
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::LoadNextCopyPair(RoceCopyCursor& cursor,
                                                                                           uint32_t end)
{
    const uint32_t slot = cursor.pairsRead++ % copyBufferNum_;
    cursor.pair = copyPairs_[slot];
    cursor.destination = cursor.pair == 0U ? 0U : sendCntTensor_.GetValue(cursor.pair - 1U - copyPrefixStart_);
    cursor.count = sendCntTensor_.GetValue(cursor.pair - copyPrefixStart_) - cursor.destination;
    cursor.ordinal = 0U;
    cursor.sourceBase = GetCopyPairBase(cursor.pair);
    BuildCopyTokenIds(slot);
    IssueCopyPair(cursor.nextPair, end, slot);
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::PrefetchCopyTokens(RoceCopyCursor& cursor,
                                                                                             uint32_t end,
                                                                                             uint32_t active,
                                                                                             uint32_t slots)
{
    for (uint32_t slot = 0U; slot < slots; ++slot) {
        if (copyFlagActive_[slot]) {
            continue;
        }
        if (cursor.ordinal == cursor.count) {
            if (cursor.pairsRead == active) {
                break;
            }
            LoadNextCopyPair(cursor, end);
        }
        SubmitCopyFlag(cursor.sourceBase, cursor.ordinal++, cursor.destination, slot);
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::PrefetchCurrentCopyTokens(
    RoceCopyCursor& cursor, uint32_t slots)
{
    for (uint32_t slot = 0U; slot < slots && cursor.ordinal < cursor.count; ++slot) {
        if (!copyFlagActive_[slot]) {
            SubmitCopyFlag(cursor.sourceBase, cursor.ordinal++, cursor.destination, slot);
        }
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::CopyExpertPairs(uint32_t first, uint32_t end,
                                                                                          uint32_t active,
                                                                                          uint32_t tokens)
{
    uint32_t next = first;
    for (uint32_t slot = 0U; slot < AscendC::Std::min(active, copyBufferNum_); ++slot) {
        IssueCopyPair(next, end, slot);
    }
    RoceCopyCursor cursor{next, 0U, 0U, 0U, 0U, 0U};
    WaitAndFormatOutput(cursor, end, active, tokens);
}

template <RoceDispatchTypeClass>
__aicore__ inline uint32_t MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitLocalCopyBuffer(uint32_t firstPair,
                                                                                                  uint32_t endPair)
{
    PipeBarrier<PIPE_ALL>();
    copyPrefixStart_ =
        (firstPair == 0U ? 0U : firstPair - 1U) / (UB_ALIGN / sizeof(int32_t)) * (UB_ALIGN / sizeof(int32_t));
    const uint32_t prefixOffset = GetFlagCheckBufferSize(aivUsedCumSum_);
    const uint32_t prefixBytes = Align32((endPair - copyPrefixStart_) * sizeof(int32_t));
    const uint32_t pendingOffset = prefixOffset + prefixBytes;
    const uint32_t routeBytes = Align32(axisMaxBS_ * axisK_ * sizeof(uint32_t));
    const uint32_t pendingBytes = copyBufferNum_ * routeBytes;
    const uint32_t indexOffset = pendingOffset + pendingBytes;
    const uint32_t maskOffset = indexOffset + routeBytes;
    const uint32_t maskBytes = copyBufferNum_ * (UB_ALIGN + maskBytes_);
    const uint32_t tokenOffset = maskOffset + maskBytes;
    const uint32_t tokenBytes = copyBufferNum_ * blockCntPerTokenToExpert_ * SPLIT_BLOCK_DATA_SIZE;

    copyStatusTensor_ = LocalTensor<uint64_t>(TPosition::VECCALC, 0U, prefixOffset / sizeof(uint64_t));
    sendCntTensor_ = LocalTensor<int32_t>(TPosition::VECCALC, prefixOffset, prefixBytes / sizeof(int32_t));
    pendingTokenBuf_ = LocalTensor<uint32_t>(TPosition::VECCALC, pendingOffset, pendingBytes / sizeof(uint32_t));
    localCopyIndexBuf_ = LocalTensor<uint32_t>(TPosition::VECCALC, indexOffset, routeBytes / sizeof(uint32_t));
    localCopyMaskBuf_ = LocalTensor<uint8_t>(TPosition::VECCALC, maskOffset, maskBytes);
    copyTokenBuf_ = LocalTensor<XOutType>(TPosition::VECCALC, tokenOffset, tokenBytes / sizeof(XOutType));
    pendingTokenIds_ = pendingTokenBuf_;
    return tokenOffset + tokenBytes;
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::WaitCumSumFlag(uint32_t firstPair,
                                                                                         uint32_t endPair)
{
    GM_ADDR flagAddr =
        statusDataSpaceGm_ + CUMSUM_FLAG_OFFSET + static_cast<uint64_t>(aivId_) * aivUsedCumSum_ * UB_ALIGN;
    // Output offsets use the predecessor prefix as well as every assigned pair.
    // A count core publishes only after its complete mask rows and prefixes are visible.
    // Core 0 still completes expertTokenNums before the kernel can finish.
    const uint32_t predecessor = firstPair == 0U ? 0U : firstPair - 1U;
    uint32_t firstCore;
    uint32_t endCore;
    if (axisMaxBS_ == 32U && axisK_ == 8U && epWorldSize_ == 32U && moeExpertNum_ == 384U && aivUsedCumSum_ == 4U) {
        // Four equal 96-entry slices. Include the predecessor's owner at each boundary.
        constexpr uint32_t entriesPerCore = 384U / 4U;
        firstCore = predecessor / entriesPerCore;
        endCore = (endPair - 1U) / entriesPerCore + 1U;
    } else {
        firstCore = aivUsedCumSum_;
        endCore = 0U;
        for (uint32_t core = 0U; core < aivUsedCumSum_; ++core) {
            uint32_t first, end, count;
            CalcSplitRange(rscvStatusNum_, aivUsedCumSum_, core, first, end, count);
            if (count != 0U && first < endPair && end > predecessor) {
                firstCore = AscendC::Std::min(firstCore, core);
                endCore = core + 1U;
            }
        }
    }
    flagAddr += static_cast<uint64_t>(firstCore) * UB_ALIGN;
    WaitFlag<true>(flagAddr, copyStatusTensor_, UB_ALIGN - sizeof(uint64_t), endCore - firstCore);
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::CopyOut(LocalTensor<XOutType> tokenTensor,
                                                                                  uint32_t dstPosition,
                                                                                  uint32_t tokenCount)
{
    GlobalTensor<XOutType> expandXOutGlobal;
    expandXOutGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ XOutType*>(expandXOutGM_) +
                                     static_cast<uint64_t>(dstPosition) * copyOutAxisH_);
    expandXOutGlobal.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopyExtParams scalesCopyParams{
        uint16_t(tokenCount), static_cast<uint32_t>(scaleOutBytes_),
        static_cast<uint32_t>((blockCntPerTokenToExpert_ * SPLIT_BLOCK_DATA_SIZE - scaleOutBytes_) / UB_ALIGN), 0U, 0U};
    DataCopyExtParams tokenCopyParams{
        uint16_t(tokenCount), hOutSize_,
        static_cast<uint32_t>((blockCntPerTokenToExpert_ * SPLIT_BLOCK_DATA_SIZE - hOutSize_) / UB_ALIGN), 0U, 0U};
    DataCopyExtParams expandIdxCopyParams{
        uint16_t(tokenCount), EXPAND_IDX_INFO * sizeof(int32_t),
        static_cast<uint32_t>((blockCntPerTokenToExpert_ * SPLIT_BLOCK_DATA_SIZE) / UB_ALIGN - 1), 0U, 0U};
    DataCopyExtParams dataCopyexpandScaleParams{
        uint16_t(tokenCount), sizeof(float),
        static_cast<uint32_t>((blockCntPerTokenToExpert_ * SPLIT_BLOCK_DATA_SIZE) / UB_ALIGN - 1), 0U, 0U};

    LocalTensor<int32_t> tokenInt32Tensor = tokenTensor.template ReinterpretCast<int32_t>();
    quantInst_.CopyScalesToOut(dstPosition, scaleOutBytes_, tokenTensor, scalesCopyParams);
    DataCopyPad(expandXOutGlobal, tokenTensor, tokenCopyParams);
    DataCopyPad(expandIdxGMTensor_[static_cast<uint64_t>(dstPosition) * EXPAND_IDX_INFO],
                tokenInt32Tensor[tokenQuantAlign_], expandIdxCopyParams);
    LocalTensor<float> tokenFloatTensor = tokenTensor.template ReinterpretCast<float>();
    DataCopyPad(expandScalesOutGMTensor_[dstPosition], tokenFloatTensor[expertScaleAlign_],
                dataCopyexpandScaleParams); // 拷贝expert专家系数
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitCopyTokenIndices()
{
    LocalTensor<uint32_t>& tokenIds = localCopyIndexBuf_;
    const uint32_t routes = axisMaxBS_ * axisK_;
    CreateVecIndex(tokenIds.ReinterpretCast<int32_t>(), int32_t(0), routes);
    if (axisK_ == 8U) {
        ShiftRight(tokenIds, tokenIds, 3U, routes);
    } else {
        Duplicate(pendingTokenIds_, axisK_, routes);
        Div(tokenIds, tokenIds, pendingTokenIds_, routes);
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::BuildCopyTokenIds(uint32_t slot)
{
    const uint32_t rowBytes = UB_ALIGN + maskBytes_;
    AscendC::WaitFlag<HardEvent::MTE2_S>(static_cast<TEventID>(slot));
    LocalTensor<uint32_t> words = localCopyMaskBuf_[slot * rowBytes].ReinterpretCast<uint32_t>();
    pendingTokenIds_ = pendingTokenBuf_[slot * Align32(axisMaxBS_ * axisK_ * sizeof(uint32_t)) / sizeof(uint32_t)];
    LocalTensor<uint32_t>& tokenIds = localCopyIndexBuf_;
    const uint32_t routes = words.GetValue(0U) * axisK_;
    uint64_t selected = 0U;
    DispatchSync<HardEvent::S_V, true>();
    GatherMask(pendingTokenIds_, tokenIds, words[UB_ALIGN / sizeof(uint32_t)], true, routes, {1, 1, 0, 0}, selected);
    DispatchSync<HardEvent::V_S, true>();
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::WaitAndFormatOutput(RoceCopyCursor& cursor,
                                                                                              uint32_t end,
                                                                                              uint32_t active,
                                                                                              uint32_t tokenCount)
{
    const uint32_t slots = AscendC::Std::min(tokenCount, copyBufferNum_);
    for (uint32_t slot = 0U; slot < slots; ++slot) {
        copyFlagActive_[slot] = false;
        AscendC::SetFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(slot));
    }
    PrefetchCopyTokens(cursor, end, active, slots);
    uint32_t issued = 0U;
    uint32_t done = 0U;
    while (done < tokenCount) {
        do {
            for (uint32_t slot = 0U; slot < slots && issued < done + copyBufferNum_; ++slot) {
                if (IssueCopyToken(slot, issued % copyBufferNum_)) {
                    ++issued;
                }
            }
            if (issued == done) {
                PrefetchCopyTokens(cursor, end, active, slots);
            }
        } while (issued == done);
        const uint32_t slot = done % copyBufferNum_;
        // Coalesce only consecutive payload slots with consecutive output positions.
        // Stop at the physical UB ring boundary and keep every slot's event balanced.
        const uint32_t available = AscendC::Std::min(issued - done, copyBufferNum_ - slot);
        uint32_t run = 1U;
        while (run < available && copyPayloadPositions_[slot + run] == copyPayloadPositions_[slot] + run) {
            ++run;
        }
        for (uint32_t offset = 0U; offset < run; ++offset) {
            AscendC::WaitFlag<HardEvent::MTE2_MTE3>(static_cast<TEventID>(slot + offset));
        }
        const uint32_t slotBytes = blockCntPerTokenToExpert_ * SPLIT_BLOCK_DATA_SIZE;
        LocalTensor<XOutType> token = copyTokenBuf_[slot * slotBytes / sizeof(XOutType)];
        CopyOut(token, copyPayloadPositions_[slot], run);
        for (uint32_t offset = 0U; offset < run; ++offset) {
            AscendC::SetFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(slot + offset));
        }
        done += run;
        // Refill flags while MTE3 drains payloads, without waiting for another pair's mask.
        PrefetchCurrentCopyTokens(cursor, slots);
        // Only wait for another pair's mask when no ready payload remains in the FIFO.
        if (issued == done) {
            PrefetchCopyTokens(cursor, end, active, slots);
        }
    }
    for (uint32_t slot = 0U; slot < slots; ++slot) {
        AscendC::WaitFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(slot));
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::LocalWindowCopy()
{
    uint32_t startProcessId, endProcessId, processNum;
    CalcSplitRange(rscvStatusNum_, aivNum_, aivId_, startProcessId, endProcessId, processNum);
    if (processNum == 0) {
        return;
    }
    const uint32_t prefetchOffset = InitLocalCopyBuffer(startProcessId, endProcessId);
    WaitCumSumFlag(startProcessId, endProcessId);
    GlobalTensor<int32_t> workspaceGlobal;
    workspaceGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sendCountsOutGM_));
    workspaceGlobal.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopyExtParams copy{1U, static_cast<uint32_t>((endProcessId - copyPrefixStart_) * sizeof(int32_t)), 0U, 0U, 0U};
    DataCopyPadExtParams<int32_t> pad{false, 0U, 0U, 0U};
    DataCopyPad(sendCntTensor_, workspaceGlobal[copyPrefixStart_], copy, pad);
    DispatchSync<HardEvent::MTE2_S, true>();
    const uint32_t initial = startProcessId == 0U ?
                                 0U :
                                 static_cast<uint32_t>(sendCntTensor_.GetValue(startProcessId - 1U - copyPrefixStart_));
    uint32_t previous = initial;
    uint32_t active = 0U;
    for (uint32_t index = startProcessId; index < endProcessId; ++index) {
        const uint32_t current = static_cast<uint32_t>(sendCntTensor_.GetValue(index - copyPrefixStart_));
        active += current != previous;
        previous = current;
    }
    const uint32_t tokens = previous - initial;
    if (active != 0U) {
        InitCopyTokenIndices();
    }
    InitPrefetchBuffers(prefetchOffset, copyBufferNum_, GetFlagCheckBufferSize(blockCntPerTokenToExpert_));
    CopyExpertPairs(startProcessId, endProcessId, active, tokens);
    PipeBarrier<PIPE_ALL>();
    ReleasePrefetchBuffers();
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::Process()
{
    if ASCEND_IS_AIV {
        CalTokenMask();
        CalExpertSendMask();
        QuantAllTokens();
        SyncAll<true>();
        AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(1);
        const uint32_t firstCopyOnly = aivUsedCumSum_ + aivUsedRemotComm_ + aivUsedGather_;
        if (aivId_ < aivUsedCumSum_) {
            CalCumSum();
        } else if (aivId_ < aivUsedCumSum_ + aivUsedRemotComm_) {
            HcclTokenDispatch();
        } else if (aivId_ < firstCopyOnly) {
            GatherTokenFrRemote();
        } else if (dedicatedMaskForward_ && aivId_ - firstCopyOnly < aivUsedCumSum_) {
            ForwardMasksOnCopyCore(aivId_ - firstCopyOnly);
        }
        LocalWindowCopy();
    }
}

} // namespace Mc2Kernel
#endif // defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#endif // MOE_DISTRIBUTE_DISPATCH_V2_A5_ROCE_H
