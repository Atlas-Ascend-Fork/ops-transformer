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
 * \file moe_distribute_combine_v2_a5_roce.h
 * \brief
 */
#ifndef MOE_DISTRIBUTE_COMBINE_V2_A5_ROCE_H
#define MOE_DISTRIBUTE_COMBINE_V2_A5_ROCE_H

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
// This RoCE implementation requires the Ascend 950 Hcomm APIs.
#include <cstdint>
#if ASC_DEVKIT_MAJOR >= 9
#include "basic_api/kernel_basic_intf.h"
#include "basic_api/kernel_operator_scalar_intf.h"
#include "basic_api/reg_compute/kernel_reg_compute_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "adv_api/reduce/sum.h"
#include "adv_api/hcomm/hcomm.h"
#include "utils/std/algorithm.h"
#include "../moe_distribute_combine_v2_tiling.h"
#include "../moe_distribute_combine_v2_quant.h"
#include "../../../common/op_kernel/mc2_kernel_context.h"
#include "../../../moe_distribute_dispatch_v2/op_kernel/moe_distribute_v2_base.h"

namespace MoeDistributeCombineV2RoceImpl {
using namespace AscendC;
using namespace Mc2Kernel;
using namespace Mc2Aclnn;
using namespace MoeDistributeV2Base;

// Matches the first word of the A5 RoCE Dispatch assist header.
static constexpr uint32_t ROCE_ASSIST_TOKEN_COUNT_TAG = 0xA5500000U;
static constexpr Reg::CastTrait RECEIVE_WIDEN_CAST = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                      Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
static constexpr UrmaWqeEntry SENDER_WRITE_CFG = {
    .odr = 5,
    .fence = 0,
    .se = 0,
    .cqe = 0,
    .inlineEn = 0,
};
static constexpr UrmaWqeEntry SENDER_LAST_WRITE_CFG = {
    .odr = 5,
    .fence = 0,
    .se = 0,
    .cqe = 1,
    .inlineEn = 0,
};

#define RoceCombineTypeClass \
    typename ExpandXType, typename XType, typename ExpandIdxType, uint8_t QuantMode, bool HasAddRmsNorm
#define RoceCombineTypeFunc ExpandXType, XType, ExpandIdxType, QuantMode, HasAddRmsNorm

template <RoceCombineTypeClass>
class MoeDistributeCombineV2Roce {
public:
    __aicore__ inline void Init(GM_ADDR mc2Context, GM_ADDR expandX, GM_ADDR expertIds, GM_ADDR expandIdx,
                                GM_ADDR epSendCount, GM_ADDR residualX, GM_ADDR gamma, GM_ADDR expertScales,
                                GM_ADDR expandScales, GM_ADDR xActiveMask, GM_ADDR sharedExpertX, GM_ADDR elasticInfo,
                                GM_ADDR oriX, GM_ADDR constExpertAlpha1, GM_ADDR constExpertAlpha2,
                                GM_ADDR constExpertV, GM_ADDR performanceInfo, GM_ADDR yOut, GM_ADDR rstdOut,
                                GM_ADDR XOut, GM_ADDR workspaceGM, const MoeDistributeCombineV2Info* combineV2Info);
    __aicore__ inline void Process();

private:
    struct TokenCoreAssignment {
        uint32_t groupStart;
        uint32_t groupStride;
        uint32_t lane;
        uint32_t laneCount;
    };

    struct ScatterRange {
        uint32_t begin;
        uint32_t end;
    };

    __aicore__ inline GM_ADDR GetWinAddrByRankId(const int32_t rankId);
    __aicore__ inline uint32_t GetSharedExpertRank(uint32_t sourceRank, uint32_t sharedId);
    __aicore__ inline GM_ADDR GetInterServerReceiveAddr(uint32_t computeServer, uint32_t token, uint32_t topk);
    __aicore__ inline GM_ADDR GetInterServerPlane(GM_ADDR base, uint32_t server) const;
    __aicore__ inline void InitTilingAttrs(const MoeDistributeCombineV2Info* combineV2Info);
    __aicore__ inline void InitCommContext(GM_ADDR mc2Context);
    __aicore__ inline void AddRmsNormAddCompute(uint32_t tokenIndex, uint32_t tokenOffset, uint32_t numCol,
                                                LocalTensor<float>& x1TmpFloatLocal,
                                                LocalTensor<float>& x2TmpFloatLocal,
                                                LocalTensor<float>& addOutTmpFloatLocal,
                                                const DataCopyExtParams& copyExtParams,
                                                const DataCopyPadExtParams<XType>& copyPadExtParams);
    __aicore__ inline void AddRmsNormRmsNormCompute(uint32_t tokenIndex, uint32_t tokenOffset, uint32_t numCol,
                                                    LocalTensor<float>& xFp32, LocalTensor<float>& sqx,
                                                    LocalTensor<XType>& gammaLocal,
                                                    const DataCopyExtParams& copyExtParams);
    __aicore__ inline void InitScatterLayout();
    __aicore__ inline void InitInterServerLayout();
    __aicore__ inline void InitCommQuantBuffers(uint32_t& ubOffset);
    __aicore__ inline void InitScatterBuffers(uint32_t ubOffset);
    __aicore__ inline void InitInputEvents(uint32_t count);
    __aicore__ inline void InitScatterCardBuffers(uint32_t cardCount, uint32_t& ubOffset);
    __aicore__ inline void LoadScatterPrefixes();
    __aicore__ inline uint32_t ScatterSourceBucket(uint32_t task, bool remote);
    __aicore__ inline bool PrefetchScatterRows(ScatterRange remoteTasks, ScatterRange localTasks, uint32_t ubOffset);
    __aicore__ inline void IssueScatterRow(GM_ADDR base, uint32_t row, uint32_t token, uint32_t topk, uint32_t weight);
    __aicore__ inline ScatterRange GetScatterRowRange(uint32_t expert, uint32_t sourceRank);
    __aicore__ inline GM_ADDR GetScatterCardBase(uint32_t windowRank, uint32_t sourceServer);
    __aicore__ inline void LoadScatterCardCache(uint32_t cacheSlot, uint32_t row, uint32_t rowCount);
    __aicore__ inline void CopyScatterInput(uint32_t row, uint32_t bufferIndex);
    __aicore__ inline void PackPayloadBlocks(LocalTensor<float> packet, LocalTensor<float> source, uint8_t blockCount);
    __aicore__ inline void PackScatterToken(uint32_t bufferIndex, uint32_t packetIndex,
                                            LocalTensor<float>& broadcastWeights, uint32_t weightIndex);
    __aicore__ inline void SendScatterToken(uint32_t bufferIndex, GM_ADDR destination);
    __aicore__ inline void FlushScatterPending();
    __aicore__ inline void FinishScatterPipeline();
    __aicore__ inline void SendScatterCardRows(uint32_t cacheSlot, GM_ADDR base, uint32_t rowBegin,
                                               uint32_t cacheOffset, uint32_t rowCount);
    __aicore__ inline void SendScatterCardChunk(uint32_t cacheSlot, GM_ADDR base, ScatterRange rows, uint32_t rowOffset,
                                                uint32_t maxRows, bool& active, uint32_t ubOffset);
    __aicore__ inline void ScatterRemoteExpert(uint32_t expert, ScatterRange tasks, bool& active, uint32_t ubOffset);
    __aicore__ inline void IssueLocalRowRange(uint32_t first, uint32_t last, uint32_t server);
    __aicore__ inline void ScatterLocalExpert(uint32_t expert, ScatterRange tasks, bool& active, uint32_t ubOffset);
    __aicore__ inline uint32_t FindScatterBucket(uint32_t row, uint32_t buckets);
    __aicore__ inline ScatterRange GetScatterCoreRange(uint32_t count);
    __aicore__ inline uint32_t CountLocalScatterBuckets(uint32_t end);
    __aicore__ inline bool LocalScatterReusesInputs(ScatterRange tasks);
    __aicore__ inline void ScatterSourceServers(ScatterRange tasks, bool remote, bool& active, uint32_t ubOffset);
    __aicore__ inline void ScatterTokenToLocal();
    __aicore__ inline void InitReceiveFlagBuffers(uint32_t blockCount, uint32_t& ubOffset);
    __aicore__ inline void InitReceiveBuffers(uint32_t blockCount, uint32_t& ubOffset, bool clearResult = true,
                                              uint32_t sumBufferCount = 1U);
    __aicore__ inline void InitGatherBuffers(uint32_t mapCount, uint32_t& ubOffset);
    __aicore__ inline void InitReceiveFlagPrefetch(uint32_t tokenCount, uint32_t blockCount, uint32_t& ubOffset);
    __aicore__ inline void LoadReceiveFlags(GM_ADDR address, LocalTensor<uint64_t> flags, uint32_t blocks);
    __aicore__ inline bool MatchReceiveFlags(LocalTensor<uint64_t> flags, uint32_t slot, uint32_t offset,
                                             uint32_t blocks);
    template <bool Final>
    __aicore__ inline void PrefetchReceiveFlags(uint32_t token, uint32_t slot);
    template <bool Final>
    __aicore__ inline uint32_t ConsumeReceiveFlags(uint32_t slot);
    __aicore__ inline void FinishReceiveFlagPrefetch();
    template <bool Final>
    __aicore__ inline bool ProcessReadyToken(uint32_t token, uint32_t readyMask, uint32_t& resultSlot);
    template <bool Final>
    __aicore__ inline void ProcessPrefetchedTokens(LocalTensor<uint32_t>& pending, uint32_t pendingCount);
    template <bool UseVector = true>
    __aicore__ inline bool IsReceiveSlotReady(GM_ADDR slotAddress, uint32_t blockCount);
    __aicore__ inline void LoadReceivePayload(GM_ADDR address, LocalTensor<ExpandXType> input, uint32_t blocks);
    template <bool IsIntraServer>
    __aicore__ inline void CopyReceiveInput(GM_ADDR slotAddress, uint32_t bufferIndex);
    template <bool IsIntraServer, bool Initialize = false>
    __aicore__ inline void AccumulateReceiveInput(uint32_t bufferIndex, float expertScale = 1.0f);
    template <bool IsIntraServer, bool Initialize>
    __aicore__ inline void AccumulateRawInput(LocalTensor<ExpandXType>& input, float expertScale);
    template <bool Initialize, typename ValueType>
    __aicore__ inline void AccumulateWeightedInput(LocalTensor<ValueType>& values, LocalTensor<ExpandXType>& packet);
    __aicore__ inline uint64_t GetServerCommInfoOffset(uint32_t serverId) const;
    __aicore__ inline uint32_t GetSourceTokenCount(uint32_t serverId);
    __aicore__ inline void LoadGatherExpectedMasks(uint32_t mapCount);
    __aicore__ inline bool LoadPairedGatherMasks(uint64_t offset);
    __aicore__ inline uint32_t BuildGatherReceivePlan(uint32_t mapCount, uint32_t& ubOffset,
                                                      uint32_t pendingBitmapBytes = 0U);
    __aicore__ inline uint32_t GetGatherTokenId(uint32_t mapIndex);
    __aicore__ inline GM_ADDR GetGatherTokenAddr(uint32_t mapIndex);
    __aicore__ inline void AccumulateGatherInput(uint32_t bufferIndex, bool firstInput);
    template <bool Initialize>
    __aicore__ inline void AccumulateReadyPair(uint32_t first, uint32_t second);
    __aicore__ inline void ConsumeGatherInputs(uint32_t& consumed, bool& firstInput, bool pair);
    __aicore__ inline uint64_t GetGatherPartialOffset(uint32_t mapIndex);
    __aicore__ inline void PrepareGatherPartial(uint32_t mapIndex, bool resume);
    __aicore__ inline void SaveGatherPartial(uint32_t mapIndex);
    __aicore__ inline bool AccumulateReadyGatherToken(uint32_t mapIndex, uint32_t& packetSlot, uint32_t readyMask);
    __aicore__ inline void FinishGatherToken(uint32_t mapIndex, uint32_t remaining, uint32_t& packetSlot);
    __aicore__ inline void CastGatherPacket(LocalTensor<float> packet);
    __aicore__ inline void WriteGatherResult(uint32_t sourceServer, uint32_t token, uint32_t bufferIndex);
    __aicore__ inline void FlushGatherReady();
    __aicore__ inline void PublishLocalTokenReady(uint32_t serverId, uint32_t token);
    __aicore__ inline void ForwardTokenPacket(uint64_t slotOffsetBytes, uint32_t bufferIndex, uint32_t token,
                                              bool tokenReady);
    __aicore__ inline bool ForwardReadyTokenRoutes(uint32_t mapIndex, uint32_t& packetSlot);
    __aicore__ inline void GatherReadyTokens(uint32_t pendingCount);
    __aicore__ inline void InitSenderFlagBuffers(uint32_t& ubOffset);
    __aicore__ inline void LoadSenderFlags(uint32_t serverId);
    __aicore__ inline void CompareSenderFlags();
    __aicore__ inline void InitSenderPendingBitmap(uint32_t pendingCount, bool splitTokens);
    __aicore__ inline void InitSenderFirstPairs(uint32_t pendingCount);
    __aicore__ inline void WriteSenderPacket(BatchHandle<ChannelHandle>& batch, GM_ADDR destination, GM_ADDR source,
                                             bool lastPacket);
    __aicore__ inline void SendTokenRoutes(BatchHandle<ChannelHandle>& batch, GM_ADDR remoteReceive, uint32_t serverId,
                                           uint32_t token, uint32_t& batchCount, uint32_t remainingTokens);
    __aicore__ inline uint32_t SendReadySnapshot(BatchHandle<ChannelHandle>& batch, GM_ADDR remoteReceive,
                                                 uint32_t serverId, uint32_t pendingCount);
    __aicore__ inline void SendReadyTokens(BatchHandle<ChannelHandle>& batch, GM_ADDR remoteReceive, uint32_t serverId,
                                           uint32_t pendingCount);
    __aicore__ inline bool IsSenderGroupReady(uint32_t begin, uint32_t count, bool waitForLastToken);
    __aicore__ inline void WriteSenderGroup(BatchHandle<ChannelHandle>& batch, GM_ADDR remoteReceive, uint32_t serverId,
                                            uint32_t begin, uint32_t count, bool lastGroup);
    __aicore__ inline uint32_t SendReadyGroups(BatchHandle<ChannelHandle>& batch, GM_ADDR remoteReceive,
                                               uint32_t serverId, uint32_t pendingCount);
    __aicore__ inline void ScatterTokenToServer(uint32_t serverId, uint32_t channelIndex = 0U,
                                                bool splitTokens = false);
    __aicore__ inline void ScatterTokensToRemote();
    __aicore__ inline TokenCoreAssignment GetTokenCoreAssignment(uint32_t core, uint32_t cores, uint32_t groups);
    __aicore__ inline void GatherServerTokens(uint32_t serverId);
    __aicore__ inline void GatherTokenFromLocal();
    __aicore__ inline void InitFinalQuantBuffers(uint32_t& ubOffset);
    __aicore__ inline void InitLocalExpertBuffers(uint32_t tokenCount, uint32_t& ubOffset);
    __aicore__ inline void InitFinalBuffers(uint32_t tokenCount, uint32_t& ubOffset);
    __aicore__ inline void LoadFinalRoutes(uint32_t tokenCount, LocalTensor<ExpandIdxType>& experts,
                                           LocalTensor<bool>& activeMask);
    __aicore__ inline uint32_t IncludeFinalReceiveSlot(uint32_t token, uint32_t slot, uint32_t server,
                                                       LocalTensor<int32_t>& lastTokenByServer);
    __aicore__ inline uint32_t BuildTokenReceiveMask(uint32_t token, LocalTensor<bool>& activeMask,
                                                     LocalTensor<int32_t>& lastTokenByServer, bool& needsOutput);
    __aicore__ inline void BuildFinalServerIds(uint32_t routeCount, uint32_t ubOffset);
    __aicore__ inline uint32_t BuildFinalReceivePlan(uint32_t tokenCount, uint32_t ubOffset);
    __aicore__ inline uint32_t GetFinalComputeServer(uint32_t token, uint32_t topk);
    __aicore__ inline GM_ADDR GetFinalReceiveAddr(uint32_t token, uint32_t topk);
    __aicore__ inline void BuildLocalPartial(uint32_t token, uint32_t localMask);
    __aicore__ inline void AccumulateLocalPartial();
    __aicore__ inline void AccumulateFinalReceiveInput(uint32_t bufferIndex, bool localPartial, float weight);
    __aicore__ inline void ReduceFinalReceiveSlots(uint32_t token, uint32_t remainingMask);
    __aicore__ inline LocalTensor<float> GetReceiveFloatScratch();
    template <typename InputType>
    __aicore__ inline void LoadFinalVector(GlobalTensor<InputType>& source, uint64_t row,
                                           LocalTensor<float>& destination);
    __aicore__ inline float CalConstExpertAlpha(GlobalTensor<ExpandXType>& parameters, uint32_t constId);
    __aicore__ inline void ProcessConstantExpert(uint32_t constId, float weight);
    __aicore__ inline void AddLocalExpertContribution(uint32_t token, uint32_t topk);
    __aicore__ inline void ReduceFinalToken(uint32_t token);
    __aicore__ inline bool TryWriteFinalBf16Pair(uint32_t token, uint32_t outputSlot);
    __aicore__ inline void SubmitFinalOutput(uint32_t token, uint32_t bufferIndex, LocalTensor<XType> output);
    __aicore__ inline void WriteFinalOutput(uint32_t token, uint32_t bufferIndex);
    __aicore__ inline void CombineReadyTokens(uint32_t pendingCount);
    __aicore__ inline void ReceiveAndCombine();

    GlobalTensor<ExpandXType> expandXGM_;
    GlobalTensor<ExpandXType> oriXGM_;
    GlobalTensor<ExpandXType> constExpertAlpha1GM_;
    GlobalTensor<ExpandXType> constExpertAlpha2GM_;
    GlobalTensor<ExpandXType> constExpertVGM_;
    GlobalTensor<ExpandIdxType> expertIdsGM_;
    GlobalTensor<ExpandIdxType> expandIdxGM_;
    GlobalTensor<int32_t> epSendCountGM_;
    GlobalTensor<int32_t> elasticInfoGM_;
    GlobalTensor<uint32_t> serverCommInfoGM_;
    GlobalTensor<float> expertScalesGM_;
    GlobalTensor<float> expandScalesGM_;
    GlobalTensor<float> gatherPartialsGM_;
    GlobalTensor<uint64_t> localTokenReadyGM_;
    GlobalTensor<bool> xActiveMaskGM_;
    GlobalTensor<XType> gammaGM_;
    GlobalTensor<XType> sharedExpertXGM_;
    GlobalTensor<XType> expandOutGlobal_;
    GlobalTensor<XType> residualXGM_;
    GlobalTensor<XType> yOutGlobal_;
    GlobalTensor<float> rstdOutGlobal_;
    LocalTensor<uint8_t> scatterInputBuf_;
    LocalTensor<uint64_t> scatterPackedBuf_;
    LocalTensor<int32_t> scatterPrefixBuf_;
    LocalTensor<int32_t> scatterRowsBuf_;
    LocalTensor<int32_t> scatterTokenIdsBuf_;
    LocalTensor<float> scatterWeightsBuf_;
    LocalTensor<float> scatterBroadcastWeightsBuf_;
    LocalTensor<int32_t> scatterIndexOffsetsBuf_;
    LocalTensor<uint8_t> commQuantResultBuf_;
    LocalTensor<uint8_t> receiveInputBuf_;
    LocalTensor<float> receiveSumBuf_;
    LocalTensor<float> receiveSum_;
    LocalTensor<uint8_t> receiveResultBuf_;
    LocalTensor<float> receiveDequantFloatBuf_;
    LocalTensor<uint64_t> gatherPackedBuf_;
    LocalTensor<uint32_t> gatherExpectedMasksBuf_;
    LocalTensor<uint32_t> gatherWaitMasksBuf_;
    LocalTensor<uint32_t> gatherPendingTokensBuf_;
    LocalTensor<uint64_t> receiveFlagsBuf_;
    LocalTensor<uint8_t> receiveFlagCompareBuf_;
    LocalTensor<uint32_t> receiveReadyFlagsBuf_;
    LocalTensor<uint64_t> receivePrefetchFlagsBuf_;
    LocalTensor<int32_t> finalServerIdsBuf_;
    LocalTensor<uint32_t> finalExpectedMasksBuf_;
    LocalTensor<uint32_t> finalLocalMasksBuf_;
    LocalTensor<uint32_t> finalWaitMasksBuf_;
    LocalTensor<uint32_t> finalPendingTokensBuf_;
    LocalTensor<float> finalExpertScalesBuf_;
    LocalTensor<ExpandIdxType> finalExpertIdsBuf_;
    LocalTensor<uint32_t> finalSpecialMasksBuf_;
    LocalTensor<float> oriXFloatBuf_;
    LocalTensor<float> constMix_;
    LocalTensor<XType> finalOutputBuf_;
    LocalTensor<XType> tokenBuf_;
    LocalTensor<XType> rowTmpFloatBuf_;
    LocalTensor<float> reduceFp32Buf_;
    __gm__ Mc2MoeContext* mc2Context_{nullptr};
    GM_ADDR statusDataSpaceGm_{nullptr};
    GM_ADDR epWindowGM_{nullptr};
    GM_ADDR interServerSendGM_{nullptr};
    GM_ADDR interServerReceiveGM_{nullptr};
    MoeDistributeCombineQuant<ExpandXType, ExpandXType, ExpandIdxType, QuantMode, HasAddRmsNorm> commQuant_;
    Hcomm<CommProtocol::COMM_PROTOCOL_ROCE> hcomm_;

    static constexpr uint32_t INPUT_COMPARE_ROWS_PER_REPEAT = ALIGNED_LEN_256 / sizeof(int32_t);
    static constexpr uint32_t TOKEN_BITMAPS_PER_BLOCK = UB_ALIGN / sizeof(uint32_t);
    static constexpr uint32_t SENDER_TOKENS_PER_WORD = BITS_PER_BYTE * sizeof(uint64_t);
    static constexpr uint32_t WINDOW_BANK_NUM = 2U;
    static constexpr uint32_t GATHER_SUM_BUFFER_NUM = 2U;
    static constexpr uint32_t MAX_PIPELINE_BUFFERS = 8U;
    static constexpr uint32_t PAYLOAD_BLOCK_BYTES = 512U;
    static constexpr uint32_t PAYLOAD_DATA_BYTES = PAYLOAD_BLOCK_BYTES - UB_ALIGN;
    static constexpr uint32_t FP32_ELEMENTS_PER_REPEAT = AscendC::ONE_REPEAT_BYTE_SIZE / sizeof(float);
    static constexpr uint32_t WEIGHTS_PER_REPEAT = UB_ALIGN / sizeof(float);
    static constexpr uint32_t SCATTER_CACHE_ROWS = 8U;
    static constexpr uint32_t SCATTER_REMOTE_ROW_STEP = 2U;
    static constexpr uint32_t SCATTER_LOCAL_GROUP_CARDS = 4U;
    static_assert(SCATTER_CACHE_ROWS % SCATTER_REMOTE_ROW_STEP == 0U);
    static constexpr uint32_t FLOAT_OVERFLOW_CTRL_BIT = 60U;
    static constexpr uint32_t MAX_INTER_SERVER_SEND_AIV_NUM = 8U;
    static constexpr uint32_t ROCE_WQEBB_BYTES = 64U;
    static constexpr uint32_t ROCE_HCOMM_UB_BYTES = 512U;
    static constexpr uint32_t SENDER_GROUP_COUNT_MIN = 3U;
    static constexpr uint32_t SENDER_MAX_GROUP_TOKENS = 16U;
    static constexpr TEventID GATHER_PARTIAL_EVENT_BASE = 6U;
    static constexpr TEventID METADATA_EVENT = EVENT_ID0;
    static constexpr TEventID READ_SLOT_EVENT_BASE = EVENT_ID1;
    uint32_t receiveFlagTokens_[MAX_PIPELINE_BUFFERS];
    uint32_t receiveFlagMasks_[MAX_PIPELINE_BUFFERS];
    uint32_t receiveFlagBufferNum_{0U};
    uint32_t receiveFlagStride_{0U};
    uint32_t receiveCompareSlotBytes_{0U};

    uint32_t serverNum_{0};
    uint64_t roceCombineOffset_{0};
    uint64_t interServerSendBytes_{0};
    uint32_t maxBs_{0};
    uint32_t alignedTokenNumPerRank_{0};
    uint64_t opSequence_{0};
    uint32_t aivId_{0};
    uint32_t epRankId_{0};
    uint32_t epWorldSize_{0};
    uint32_t rankSizePerServer_{0};
    uint32_t axisBS_{0};
    uint32_t axisH_{0};
    uint32_t axisK_{0};
    uint32_t commSlotNum_{0};
    uint32_t globalBS_{0};
    uint32_t aivNum_{0};
    uint32_t sendAivNum_{0};
    uint32_t forwardAivNum_{0};
    uint32_t interServerSendAivNum_{0};
    uint32_t gatherAivNum_{0};
    uint32_t interServerDataBytes_{0};
    uint32_t scatterWeightOffsetBytes_{0};
    uint32_t scatterInputStrideBytes_{0};
    uint32_t scatterPackedWeightOffsetBytes_{0};
    uint32_t scatterIssuedCount_{0};
    uint32_t scatterCompletedCount_{0};
    uint32_t scatterIssueDepth_{1U};
    bool spreadLocalScatter_{false};
    bool enableEarlyFinalLocal_{false};
    bool earlyFinalLocalPrepared_{false};
    uint32_t scatterPacketSlot_{0};
    uint32_t scatterBroadcastSlot_{0};
    uint32_t prefetchedRowBegin_{0U};
    bool hasPrefetchedRows_{false};
    uint32_t scatterPendingWeightIndex_[MAX_PIPELINE_BUFFERS];
    GM_ADDR scatterPendingAddress_[MAX_PIPELINE_BUFFERS];
    uint32_t scatterBlockCount_{0};
    uint32_t scatterTokenStrideBytes_{0};
    uint32_t commQuantFloatBytes_{0};
    uint32_t receiveInputStrideBytes_{0};
    uint32_t receiveFloatBytes_{0};
    uint32_t scatterPacketBufferNum_{0};
    uint32_t scatterInputBufferNum_{0};
    uint32_t gatherPacketBufferNum_{0};
    uint32_t gatherInputBufferNum_{0};
    uint32_t finalOutputBufferNum_{0};
    uint32_t finalInputBufferNum_{0};
    uint32_t receiveInputBufferNum_{0};
    uint32_t receiveInputSlot_{0};
    uint32_t receiveFlagCompareCount_{0};
    uint32_t interServerBlockCount_{0};
    uint32_t interServerTokenStrideBytes_{0};
    uint32_t roceBatchCapacity_{0U};
    uint32_t senderTokenCount_{0U};
    uint32_t senderTokensPerGroup_{0U};
    uint32_t senderSplitGroupEnds_{0U};
    uint32_t senderFirstPairCount_{0U};
    uint32_t senderFirstPairMasks_[4];
    uint32_t senderFirstPairBounds_[4];
    uint32_t gatherServerId_{0};
    uint32_t gatherTokenStart_{0};
    uint32_t gatherTokenStride_{1U};
    uint32_t gatherServerTokenCount_{0U};
    uint32_t gatherPeerLane_{0U};
    uint32_t gatherSwappedWaves_{0U};
    uint32_t gatherSumBufferIndex_{0U};
    bool gatherPartialsResident_{false};
    uint32_t pendingReadyToken_{0U};
    bool hasPendingReady_{false};
    uint32_t finalTokenBegin_{0};
    uint32_t finalOutputStrideBytes_{0};
    uint8_t scatterInputRightPadding_{0};
    uint32_t moeExpertNum_{0};
    uint32_t moeExpertPerRankNum_{0};
    uint32_t sharedExpertNum_{0};
    uint32_t sharedExpertRankNum_{0};
    uint32_t zeroExpertNum_{0};
    uint32_t copyExpertNum_{0};
    uint32_t constExpertNum_{0};
    uint32_t dataState_{0};
    uint64_t totalWinSizeEp_{0};
    uint64_t winDataSizeOffsetEp_{0};
    float armAvgFactor_{0.0};
    float epsilon_{0.0};
    bool hasExpertScales_{false};
    bool enablePreReduce_{true};
    bool sendExpertScales_{false};
    bool quantizeScatter_{false};
    bool isTokenMask_{false};
    bool isExpertMask_{false};
    bool hasSharedExpertX_{false};
    bool hasLocalExpertCompute_{false};
    bool loadFinalExpertScales_{false};
};

template <RoceCombineTypeClass>
__aicore__ inline GM_ADDR MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::GetWinAddrByRankId(const int32_t rankId)
{
    return (GM_ADDR)mc2Context_->epHcclBuffer_[rankId] + STATE_SIZE + winDataSizeOffsetEp_;
}

template <RoceCombineTypeClass>
__aicore__ inline uint32_t MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::GetSharedExpertRank(uint32_t sourceRank,
                                                                                                uint32_t sharedId)
{
    const uint32_t ranksPerSharedExpert = sharedExpertRankNum_ / sharedExpertNum_;
    return sharedId * ranksPerSharedExpert + sourceRank % ranksPerSharedExpert;
}

template <RoceCombineTypeClass>
__aicore__ inline GM_ADDR MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::GetInterServerReceiveAddr(
    uint32_t computeServer, uint32_t token, uint32_t topk)
{
    if (computeServer == epRankId_ / rankSizePerServer_) {
        const uint64_t slot = (static_cast<uint64_t>(computeServer) * maxBs_ + token) * commSlotNum_ + topk;
        return epWindowGM_ + slot * scatterTokenStrideBytes_;
    }
    const uint64_t receiveSlot = enablePreReduce_ ? static_cast<uint64_t>(computeServer) * maxBs_ + token :
                                                    static_cast<uint64_t>(token) * commSlotNum_ + topk;
    return interServerReceiveGM_ + receiveSlot * interServerTokenStrideBytes_;
}

template <RoceCombineTypeClass>
__aicore__ inline GM_ADDR MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::GetInterServerPlane(GM_ADDR base,
                                                                                               uint32_t server) const
{
    return base + static_cast<uint64_t>(server) * maxBs_ * interServerTokenStrideBytes_;
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::InitTilingAttrs(
    const MoeDistributeCombineV2Info* combineV2Info)
{
    axisBS_ = combineV2Info->bs;
    axisH_ = combineV2Info->h;
    axisK_ = combineV2Info->k;
    globalBS_ = combineV2Info->globalBs;
    aivNum_ = combineV2Info->aivNum;
    sendAivNum_ = aivNum_ / 2U;
    forwardAivNum_ = aivNum_ - sendAivNum_;
    epRankId_ = combineV2Info->epRankId;
    epWorldSize_ = combineV2Info->epWorldSize;
    maxBs_ = globalBS_ / epWorldSize_;
    alignedTokenNumPerRank_ = Ceil(maxBs_, TOKEN_BITMAPS_PER_BLOCK) * TOKEN_BITMAPS_PER_BLOCK;
    moeExpertNum_ = combineV2Info->moeExpertNum;
    moeExpertPerRankNum_ = combineV2Info->moeExpertPerRankNum;
    sharedExpertNum_ = combineV2Info->sharedExpertNum;
    sharedExpertRankNum_ = combineV2Info->sharedExpertRankNum;
    commSlotNum_ = axisK_ + (sharedExpertRankNum_ > 0U ? sharedExpertNum_ : 0U);
    zeroExpertNum_ = combineV2Info->zeroExpertNum;
    copyExpertNum_ = combineV2Info->copyExpertNum;
    constExpertNum_ = combineV2Info->constExpertNum;
    hasLocalExpertCompute_ = copyExpertNum_ > 0U || constExpertNum_ > 0U;
    hasSharedExpertX_ = combineV2Info->hasSharedExpertX;
    totalWinSizeEp_ = combineV2Info->totalWinSizeEp;
    scatterPacketBufferNum_ = combineV2Info->roceScatterBufferNum;
    scatterInputBufferNum_ = combineV2Info->roceScatterInputBufferNum;
    gatherPacketBufferNum_ = combineV2Info->roceGatherBufferNum;
    gatherInputBufferNum_ = combineV2Info->roceGatherInputBufferNum;
    finalOutputBufferNum_ = combineV2Info->bufferNum;
    finalInputBufferNum_ = combineV2Info->roceFinalInputBufferNum;
    roceCombineOffset_ = combineV2Info->roceCombineOffset;
    hasExpertScales_ = combineV2Info->hasExpertScales;
    enablePreReduce_ = combineV2Info->enablePreReduce;
    sendExpertScales_ = enablePreReduce_ && hasExpertScales_;
    quantizeScatter_ = QuantMode > UNQUANT && !enablePreReduce_;
    loadFinalExpertScales_ = hasExpertScales_ && (!enablePreReduce_ || hasLocalExpertCompute_);
    isTokenMask_ = combineV2Info->isTokenMask;
    isExpertMask_ = combineV2Info->isExpertMask;
    if constexpr (HasAddRmsNorm) {
        armAvgFactor_ = combineV2Info->armAvgFactor;
        epsilon_ = combineV2Info->epsilon;
    }
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::InitCommContext(GM_ADDR mc2Context)
{
    mc2Context_ = (__gm__ Mc2MoeContext*)mc2Context;
    const uint32_t epRankIdHccl = mc2Context_->epRankId;
    rankSizePerServer_ = mc2Context_->rankSizePerServer;
    serverNum_ = epWorldSize_ / rankSizePerServer_;
    interServerSendAivNum_ = AscendC::Std::min(serverNum_, MAX_INTER_SERVER_SEND_AIV_NUM);
    gatherAivNum_ = forwardAivNum_ - interServerSendAivNum_;
    if (enablePreReduce_ && QuantMode == UNQUANT && AscendC::Std::IsSame<ExpandXType, bfloat16_t>::value &&
        axisBS_ == 32U && maxBs_ == 32U && axisH_ == 3584U && epWorldSize_ == 32U && serverNum_ == 2U &&
        aivNum_ == 56U) {
        // Give each remote token its own Gather core. Scatter still owns all buckets.
        gatherAivNum_ = maxBs_;
        forwardAivNum_ = gatherAivNum_ + interServerSendAivNum_;
        sendAivNum_ = aivNum_ - forwardAivNum_;
    }
    statusDataSpaceGm_ = (GM_ADDR)mc2Context_->epHcclBuffer_[epRankIdHccl];
    GlobalTensor<uint32_t> selfDataStatusGMTensor;
    selfDataStatusGMTensor.SetGlobalBuffer(
        (__gm__ uint32_t*)(statusDataSpaceGm_ + COMBINE_STATE_WIN_OFFSET + aivId_ * WIN_ADDR_ALIGN));
    if (epRankId_ == epRankIdHccl) {
        static_assert(ZERONE_STATE_POS == 0U && OPOSITION_POS == 1U && TILING_EPRANKID_POS == 2U && MOE_NUM_POS == 3U &&
                      TILING_WORLDSIZE_POS == 4U && GLOBALBS_POS == 5U && OP_CNT_POSUL == 3U);
        __gm__ uint64_t* words =
            reinterpret_cast<__gm__ uint64_t*>(statusDataSpaceGm_ + COMBINE_STATE_WIN_OFFSET + aivId_ * WIN_ADDR_ALIGN);
        dataState_ = static_cast<uint32_t>(AscendC::ReadGmByPassDCache(words));
        opSequence_ = AscendC::ReadGmByPassDCache(words + OP_CNT_POSUL) + 1ULL;
        const uint64_t next = (uint64_t{1} << 32U) | static_cast<uint64_t>(dataState_ == 0U);
        AscendC::WriteGmByPassDCache(words, next);
        AscendC::WriteGmByPassDCache(words + 1U, (static_cast<uint64_t>(moeExpertNum_) << 32U) | epRankId_);
        AscendC::WriteGmByPassDCache(words + 2U, (static_cast<uint64_t>(globalBS_) << 32U) | epWorldSize_);
        AscendC::WriteGmByPassDCache(words + OP_CNT_POSUL, opSequence_);
        return;
    }
    LocalTensor<uint32_t> dataState(TPosition::VECCALC, 0U, UB_ALIGN / sizeof(uint32_t));
    dataState_ = InitWinState<true>(selfDataStatusGMTensor, epRankIdHccl, epWorldSize_, epRankId_, moeExpertNum_,
                                    epWorldSize_, globalBS_, dataState);
    DispatchSync<HardEvent::MTE3_S, true>();
    opSequence_ = dataState.ReinterpretCast<uint64_t>().GetValue(OP_CNT_POSUL);
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::Init(
    GM_ADDR mc2Context, GM_ADDR expandX, GM_ADDR expertIds, GM_ADDR expandIdx, GM_ADDR epSendCount, GM_ADDR residualX,
    GM_ADDR gamma, GM_ADDR expertScales, GM_ADDR expandScales, GM_ADDR xActiveMask, GM_ADDR sharedExpertX,
    GM_ADDR elasticInfo, GM_ADDR oriX, GM_ADDR constExpertAlpha1, GM_ADDR constExpertAlpha2, GM_ADDR constExpertV,
    GM_ADDR performanceInfo, GM_ADDR yOut, GM_ADDR rstdOut, GM_ADDR XOut, GM_ADDR workspaceGM,
    const MoeDistributeCombineV2Info* combineV2Info)
{
    aivId_ = GetBlockIdx();
    if constexpr (HasAddRmsNorm) {
        residualXGM_.SetGlobalBuffer((__gm__ XType*)residualX);
        gammaGM_.SetGlobalBuffer((__gm__ XType*)gamma);
        yOutGlobal_.SetGlobalBuffer((__gm__ XType*)yOut);
        rstdOutGlobal_.SetGlobalBuffer((__gm__ float*)rstdOut);
    }
    expandXGM_.SetGlobalBuffer((__gm__ ExpandXType*)expandX);
    expertIdsGM_.SetGlobalBuffer((__gm__ ExpandIdxType*)expertIds);
    expandIdxGM_.SetGlobalBuffer((__gm__ ExpandIdxType*)expandIdx);
    epSendCountGM_.SetGlobalBuffer((__gm__ int32_t*)epSendCount);
    expertScalesGM_.SetGlobalBuffer((__gm__ float*)expertScales);
    expandScalesGM_.SetGlobalBuffer((__gm__ float*)expandScales);
    xActiveMaskGM_.SetGlobalBuffer((__gm__ bool*)xActiveMask);
    sharedExpertXGM_.SetGlobalBuffer((__gm__ XType*)sharedExpertX);
    elasticInfoGM_.SetGlobalBuffer((__gm__ int32_t*)elasticInfo);
    oriXGM_.SetGlobalBuffer((__gm__ ExpandXType*)oriX);
    constExpertAlpha1GM_.SetGlobalBuffer((__gm__ ExpandXType*)constExpertAlpha1);
    constExpertAlpha2GM_.SetGlobalBuffer((__gm__ ExpandXType*)constExpertAlpha2);
    constExpertVGM_.SetGlobalBuffer((__gm__ ExpandXType*)constExpertV);
    expandOutGlobal_.SetGlobalBuffer((__gm__ XType*)XOut);
    gatherPartialsGM_.SetGlobalBuffer((__gm__ float*)workspaceGM);
    InitTilingAttrs(combineV2Info);
    InitCommContext(mc2Context);
    const uint64_t assistBitmapOffsetBytes =
        static_cast<uint64_t>(combineV2Info->a) * EXPAND_IDX_INFO * sizeof(int32_t);
    serverCommInfoGM_.SetGlobalBuffer((__gm__ uint32_t*)(expandIdx + assistBitmapOffsetBytes));
    winDataSizeOffsetEp_ = static_cast<uint64_t>(dataState_) * (totalWinSizeEp_ / 2UL);
    epWindowGM_ = GetWinAddrByRankId(epRankId_);
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::AddRmsNormAddCompute(
    uint32_t tokenIndex, uint32_t tokenOffset, uint32_t numCol, LocalTensor<float>& x1TmpFloatLocal,
    LocalTensor<float>& x2TmpFloatLocal, LocalTensor<float>& addOutTmpFloatLocal,
    const DataCopyExtParams& copyExtParams, const DataCopyPadExtParams<XType>& copyPadExtParams)
{
    LocalTensor<XType> x2 = tokenBuf_;
    DispatchSync<AscendC::HardEvent::V_MTE2, true>();
    DataCopyPad(x2, residualXGM_[static_cast<uint64_t>(tokenIndex) * axisH_ + tokenOffset], copyExtParams,
                copyPadExtParams);
    DispatchSync<AscendC::HardEvent::MTE2_V, true>();
    Cast(x2TmpFloatLocal, x2, AscendC::RoundMode::CAST_NONE, numCol);
    AscendC::Add(addOutTmpFloatLocal, x1TmpFloatLocal, x2TmpFloatLocal, numCol);
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::AddRmsNormRmsNormCompute(
    uint32_t tokenIndex, uint32_t tokenOffset, uint32_t numCol, LocalTensor<float>& xFp32, LocalTensor<float>& sqx,
    LocalTensor<XType>& gammaLocal, const DataCopyExtParams& copyExtParams)
{
    LocalTensor<float> reduceBufLocal = reduceFp32Buf_;
    Mul(sqx, xFp32, xFp32, numCol);
    Muls(sqx, sqx, armAvgFactor_, numCol);
    ReduceSum(sqx, sqx, reduceBufLocal, numCol);
    Adds(sqx, sqx, epsilon_, 1);
    Sqrt(sqx, sqx, 1);
    Duplicate(reduceBufLocal, ONE, 1);
    Div(reduceBufLocal, reduceBufLocal, sqx, 1);

    DispatchSync<AscendC::HardEvent::V_MTE3, true>();
    DataCopyParams copyParams;
    copyParams.blockLen = sizeof(uint32_t);
    copyParams.blockCount = 1;
    DataCopyPad(rstdOutGlobal_[static_cast<uint64_t>(tokenIndex) + tokenOffset], reduceBufLocal, copyParams);

    DispatchSync<AscendC::HardEvent::V_S, true>();
    float rstdValue = reduceBufLocal.GetValue(0);
    DispatchSync<AscendC::HardEvent::S_V, true>();
    Muls(xFp32, xFp32, rstdValue, numCol);
    LocalTensor<XType> yLocal = rowTmpFloatBuf_;
    Cast(yLocal, xFp32, RoundMode::CAST_RINT, numCol);
    Cast(xFp32, yLocal, RoundMode::CAST_NONE, numCol);
    Cast(sqx, gammaLocal, RoundMode::CAST_NONE, numCol);
    Mul(xFp32, xFp32, sqx, numCol);
    Cast(yLocal, xFp32, RoundMode::CAST_RINT, numCol);

    DispatchSync<AscendC::HardEvent::V_MTE3, true>();
    DataCopyPad(yOutGlobal_[static_cast<uint64_t>(tokenIndex) * axisH_ + tokenOffset], yLocal, copyExtParams);
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::InitScatterLayout()
{
    uint32_t inputAlign32Bytes = Ceil(axisH_ * sizeof(ExpandXType), UB_ALIGN) * UB_ALIGN;
    scatterInputRightPadding_ = static_cast<uint8_t>(inputAlign32Bytes / sizeof(ExpandXType) - axisH_);
    scatterInputStrideBytes_ = inputAlign32Bytes;
    interServerDataBytes_ = axisH_ * sizeof(ExpandXType);
    if constexpr (QuantMode > UNQUANT) {
        commQuantFloatBytes_ = Ceil(axisH_ * sizeof(float), ALIGNED_LEN * INT8_DIVIVE) * ALIGNED_LEN * INT8_DIVIVE;
        uint32_t scaleNum = 0U;
        uint32_t scaleAlignBytes = 0U;
        uint32_t tokenScaleCount = 0U;
        commQuant_.QuantInit(scaleNum, inputAlign32Bytes, scatterInputStrideBytes_, scaleAlignBytes,
                             commQuantFloatBytes_, tokenScaleCount, axisH_);
        interServerDataBytes_ = tokenScaleCount * sizeof(ExpandXType);
    }
    const uint32_t tokenDataBytes = quantizeScatter_ ? interServerDataBytes_ : axisH_ * sizeof(ExpandXType);
    const uint32_t weightOffsetBytes = Ceil(tokenDataBytes, UB_ALIGN) * UB_ALIGN;
    scatterWeightOffsetBytes_ = weightOffsetBytes;
    scatterPackedWeightOffsetBytes_ = weightOffsetBytes + weightOffsetBytes / PAYLOAD_DATA_BYTES * UB_ALIGN;
    const uint32_t recordBytes = sendExpertScales_ ? weightOffsetBytes + sizeof(float) : tokenDataBytes;
    scatterBlockCount_ = Ceil(recordBytes, PAYLOAD_DATA_BYTES);
    scatterTokenStrideBytes_ = scatterBlockCount_ * PAYLOAD_BLOCK_BYTES;
    if (!quantizeScatter_) {
        scatterInputStrideBytes_ = AscendC::Std::max(scatterInputStrideBytes_, scatterBlockCount_ * PAYLOAD_DATA_BYTES);
    }
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::InitInterServerLayout()
{
    InitScatterLayout();
    interServerBlockCount_ = Ceil(interServerDataBytes_, PAYLOAD_DATA_BYTES);
    interServerTokenStrideBytes_ = interServerBlockCount_ * PAYLOAD_BLOCK_BYTES;
    const uint32_t localServer = epRankId_ / rankSizePerServer_;
    interServerSendGM_ = reinterpret_cast<GM_ADDR>(mc2Context_->roceHcclBuffer_[localServer]) +
                         static_cast<uint64_t>(dataState_) * (mc2Context_->roceBufferSize / WINDOW_BANK_NUM) +
                         roceCombineOffset_;
    const uint32_t slotsPerToken = enablePreReduce_ ? 1U : commSlotNum_;
    interServerSendBytes_ = static_cast<uint64_t>(serverNum_) * maxBs_ * slotsPerToken * interServerTokenStrideBytes_;
    interServerReceiveGM_ = interServerSendGM_ + interServerSendBytes_;
    const uint32_t receiveGroups = enablePreReduce_ ? serverNum_ : commSlotNum_;
    const uint64_t receiveBytes = static_cast<uint64_t>(maxBs_) * receiveGroups * interServerTokenStrideBytes_;
    localTokenReadyGM_.SetGlobalBuffer((__gm__ uint64_t*)(interServerReceiveGM_ + receiveBytes));
    localTokenReadyGM_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::InitCommQuantBuffers(uint32_t& ubOffset)
{
    if constexpr (QuantMode > UNQUANT) {
        LocalTensor<float> floatWork(TPosition::VECCALC, ubOffset, commQuantFloatBytes_ / sizeof(float));
        ubOffset += commQuantFloatBytes_;
        if constexpr (QuantMode == INT8_COMM_QUANT) {
            // Preserve signed input until division and keep the reduction tail zero.
            const uint32_t floatCount = commQuantFloatBytes_ / sizeof(float);
            LocalTensor<float> absolute(TPosition::VECCALC, ubOffset, floatCount);
            ubOffset += commQuantFloatBytes_;
            LocalTensor<float> maximum(TPosition::VECCALC, ubOffset, commQuant_.quantScaleNum_);
            ubOffset += commQuant_.quantScaleNum_ * sizeof(float);
            LocalTensor<float> broadcastScale(TPosition::VECCALC, ubOffset, floatCount);
            ubOffset += commQuantFloatBytes_;
            Duplicate(absolute, 0.0f, floatCount);
            commQuant_.SetQuantInitParams(floatWork, absolute.ReinterpretCast<half>(), absolute, maximum,
                                          broadcastScale);
        } else {
            commQuant_.SetQuantInitParams(floatWork, floatWork.ReinterpretCast<half>(), floatWork, floatWork,
                                          floatWork);
        }
        const uint32_t quantResultBytes = Ceil(interServerDataBytes_, PAYLOAD_DATA_BYTES) * PAYLOAD_DATA_BYTES;
        commQuantResultBuf_ = LocalTensor<uint8_t>(TPosition::VECCALC, ubOffset, quantResultBytes);
        ubOffset += quantResultBytes;
        Duplicate(commQuantResultBuf_, static_cast<uint8_t>(0), quantResultBytes);
    }
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::InitInputEvents(uint32_t count)
{
    for (uint32_t slot = 0U; slot < count; ++slot) {
        SetFlag<HardEvent::V_MTE2>(slot + READ_SLOT_EVENT_BASE);
    }
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::InitScatterBuffers(uint32_t ubOffset)
{
    AscendC::SetCtrlSpr<FLOAT_OVERFLOW_CTRL_BIT, FLOAT_OVERFLOW_CTRL_BIT>(0);
    if (quantizeScatter_) {
        if constexpr (QuantMode == MXFP8_E5M2_COMM_QUANT || QuantMode == MXFP8_E4M3_COMM_QUANT) {
            scatterInputStrideBytes_ = Align256(axisH_) * sizeof(ExpandXType);
        }
        InitCommQuantBuffers(ubOffset);
    }
    const uint32_t inputBufferBytes = scatterInputBufferNum_ * scatterInputStrideBytes_;
    const uint32_t packedBufferBytes = scatterPacketBufferNum_ * scatterTokenStrideBytes_;
    scatterInputBuf_ = LocalTensor<uint8_t>(TPosition::VECCALC, ubOffset, inputBufferBytes);
    ubOffset += inputBufferBytes;
    scatterPackedBuf_ = LocalTensor<uint64_t>(TPosition::VECCALC, ubOffset, packedBufferBytes / sizeof(uint64_t));
    // 每次只更新有效数据；输入及量化结果的尾部保持零，包内 flag 始终为本轮轮次号。
    Duplicate(scatterInputBuf_, static_cast<uint8_t>(0), inputBufferBytes);
    Duplicate(scatterPackedBuf_, opSequence_, packedBufferBytes / sizeof(uint64_t));
    LocalTensor<int32_t> offsets = scatterIndexOffsetsBuf_;
    CreateVecIndex(offsets, int32_t(0), SCATTER_CACHE_ROWS);
    Muls(offsets, offsets, int32_t(EXPAND_IDX_INFO * sizeof(int32_t)), SCATTER_CACHE_ROWS);
    Adds(offsets, offsets, int32_t(sizeof(int32_t)), SCATTER_CACHE_ROWS);
    scatterIssuedCount_ = 0U;
    scatterCompletedCount_ = 0U;
    scatterPacketSlot_ = 0U;
    scatterBroadcastSlot_ = 0U;
    InitInputEvents(scatterInputBufferNum_);
    for (uint32_t bufferIndex = 0U; bufferIndex < scatterPacketBufferNum_; ++bufferIndex) {
        SetFlag<HardEvent::MTE3_V>(bufferIndex);
    }
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::InitScatterCardBuffers(uint32_t cardCount,
                                                                                               uint32_t& ubOffset)
{
    const uint32_t cacheWords = cardCount * SCATTER_CACHE_ROWS;
    const uint32_t prefixBytes = Align32(moeExpertPerRankNum_ * epWorldSize_ * sizeof(int32_t));
    scatterPrefixBuf_ = LocalTensor<int32_t>(TPosition::VECCALC, ubOffset, prefixBytes / sizeof(int32_t));
    ubOffset += prefixBytes;
    const uint32_t rowsBytes = cacheWords * EXPAND_IDX_INFO * sizeof(int32_t);
    scatterRowsBuf_ = LocalTensor<int32_t>(TPosition::VECCALC, ubOffset, rowsBytes / sizeof(int32_t));
    ubOffset += rowsBytes;
    const uint32_t tokenIdBytes = cacheWords * sizeof(int32_t);
    const uint32_t indexBytes = SCATTER_CACHE_ROWS * sizeof(int32_t);
    scatterIndexOffsetsBuf_ = LocalTensor<int32_t>(TPosition::VECCALC, ubOffset, indexBytes / sizeof(int32_t));
    ubOffset += indexBytes;
    if (sendExpertScales_) {
        const uint32_t weightBytes = cacheWords * sizeof(float);
        scatterWeightsBuf_ = LocalTensor<float>(TPosition::VECCALC, ubOffset, weightBytes / sizeof(float));
        ubOffset += weightBytes;
        const uint32_t broadcastBytes = scatterInputBufferNum_ * SCATTER_CACHE_ROWS * UB_ALIGN;
        // A prefetched triplet supplies the token ID directly. Its weights can occupy the idle ID storage.
        scatterBroadcastWeightsBuf_ =
            LocalTensor<float>(TPosition::VECCALC, ubOffset, (broadcastBytes + tokenIdBytes) / sizeof(float));
        ubOffset += broadcastBytes;
    }
    scatterTokenIdsBuf_ = LocalTensor<int32_t>(TPosition::VECCALC, ubOffset, tokenIdBytes / sizeof(int32_t));
    ubOffset += tokenIdBytes;
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::LoadScatterPrefixes()
{
    const uint32_t prefixBytes = moeExpertPerRankNum_ * epWorldSize_ * sizeof(int32_t);
    DataCopyPad(scatterPrefixBuf_, epSendCountGM_, DataCopyExtParams{1U, prefixBytes, 0U, 0U, 0U},
                DataCopyPadExtParams<int32_t>{false, 0U, 0U, 0});
    DispatchSync<HardEvent::MTE2_S, true>();
}

template <RoceCombineTypeClass>
__aicore__ inline typename MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::ScatterRange
MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::GetScatterRowRange(uint32_t expert, uint32_t sourceRank)
{
    const uint32_t bucket = expert * epWorldSize_ + sourceRank;
    const uint32_t begin = bucket == 0U ? 0U : static_cast<uint32_t>(scatterPrefixBuf_.GetValue(bucket - 1U));
    return {begin, static_cast<uint32_t>(scatterPrefixBuf_.GetValue(bucket))};
}

template <RoceCombineTypeClass>
__aicore__ inline GM_ADDR MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::GetScatterCardBase(uint32_t windowRank,
                                                                                              uint32_t sourceServer)
{
    const uint64_t serverBytes = static_cast<uint64_t>(maxBs_) * commSlotNum_ * scatterTokenStrideBytes_;
    return GetWinAddrByRankId(windowRank) + sourceServer * serverBytes;
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::LoadScatterCardCache(uint32_t cacheSlot,
                                                                                             uint32_t row,
                                                                                             uint32_t rowCount)
{
    FlushScatterPending();
    LocalTensor<int32_t> rows = scatterRowsBuf_[cacheSlot * SCATTER_CACHE_ROWS * EXPAND_IDX_INFO];
    DispatchSync<HardEvent::S_MTE2, true>();
    SetFlag<HardEvent::V_MTE2>(METADATA_EVENT);
    WaitFlag<HardEvent::V_MTE2>(METADATA_EVENT);
    DataCopyPad(rows, expandIdxGM_[static_cast<uint64_t>(row) * EXPAND_IDX_INFO],
                DataCopyExtParams{1U, rowCount * EXPAND_IDX_INFO * uint32_t(sizeof(int32_t)), 0U, 0U, 0U},
                DataCopyPadExtParams<int32_t>{false, 0U, 0U, 0});
    if (sendExpertScales_) {
        LocalTensor<float> weights = scatterWeightsBuf_[cacheSlot * SCATTER_CACHE_ROWS];
        if (epRankId_ < sharedExpertRankNum_) {
            Duplicate(weights, 1.0f, SCATTER_CACHE_ROWS);
        } else {
            DataCopyPad(weights, expandScalesGM_[row],
                        DataCopyExtParams{1U, rowCount * uint32_t(sizeof(float)), 0U, 0U, 0U},
                        DataCopyPadExtParams<float>{false, 0U, 0U, 0.0f});
        }
    }
    SetFlag<HardEvent::MTE2_V>(METADATA_EVENT);
    WaitFlag<HardEvent::MTE2_V>(METADATA_EVENT);
    LocalTensor<int32_t> tokens = scatterTokenIdsBuf_[cacheSlot * SCATTER_CACHE_ROWS];
    Gather(tokens, rows, scatterIndexOffsetsBuf_.ReinterpretCast<uint32_t>(), 0U, rowCount);
    DispatchSync<HardEvent::V_S, true>();
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::CopyScatterInput(uint32_t row,
                                                                                         uint32_t bufferIndex)
{
    WaitFlag<HardEvent::V_MTE2>(bufferIndex + READ_SLOT_EVENT_BASE);
    LocalTensor<ExpandXType> input =
        scatterInputBuf_.ReinterpretCast<ExpandXType>()[bufferIndex * scatterInputStrideBytes_ / sizeof(ExpandXType)];
    DataCopyPad(input, expandXGM_[static_cast<uint64_t>(row) * axisH_],
                DataCopyExtParams{1U, axisH_ * static_cast<uint32_t>(sizeof(ExpandXType)), 0U, 0U, 0U},
                DataCopyPadExtParams<ExpandXType>{true, 0U, scatterInputRightPadding_, 0});
    SetFlag<HardEvent::MTE2_V>(bufferIndex + READ_SLOT_EVENT_BASE);
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::PackPayloadBlocks(LocalTensor<float> packet,
                                                                                          LocalTensor<float> source,
                                                                                          uint8_t blockCount)
{
    constexpr uint32_t payloadWords = PAYLOAD_DATA_BYTES / sizeof(float);
    constexpr uint8_t contiguousBlockStride = 1U;
    // Source payloads are contiguous. Each destination block reserves its last UB block for status.
    const CopyRepeatParams strides{contiguousBlockStride, contiguousBlockStride, PAYLOAD_BLOCK_BYTES / UB_ALIGN,
                                   PAYLOAD_DATA_BYTES / UB_ALIGN};
    Copy(packet, source, FP32_ELEMENTS_PER_REPEAT, blockCount, strides);
    Copy(packet[FP32_ELEMENTS_PER_REPEAT], source[FP32_ELEMENTS_PER_REPEAT], payloadWords - FP32_ELEMENTS_PER_REPEAT,
         blockCount, strides);
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::PackScatterToken(
    uint32_t bufferIndex, uint32_t packetIndex, LocalTensor<float>& broadcastWeights, uint32_t weightIndex)
{
    WaitFlag<HardEvent::MTE2_V>(bufferIndex + READ_SLOT_EVENT_BASE);
    LocalTensor<ExpandXType> input =
        scatterInputBuf_.ReinterpretCast<ExpandXType>()[bufferIndex * scatterInputStrideBytes_ / sizeof(ExpandXType)];
    LocalTensor<float> source = input.template ReinterpretCast<float>();
    if (quantizeScatter_) {
        LocalTensor<ExpandXType> quantResult = commQuantResultBuf_.ReinterpretCast<ExpandXType>();
        commQuant_.QuantProcess(quantResult, input);
        source = quantResult.template ReinterpretCast<float>();
        SetFlag<HardEvent::V_MTE2>(bufferIndex + READ_SLOT_EVENT_BASE);
    }
    WaitFlag<HardEvent::MTE3_V>(packetIndex);
    LocalTensor<float> packet =
        scatterPackedBuf_.ReinterpretCast<float>()[packetIndex * scatterTokenStrideBytes_ / sizeof(float)];
    PackPayloadBlocks(packet, source, static_cast<uint8_t>(scatterBlockCount_));
    if (!quantizeScatter_) {
        SetFlag<HardEvent::V_MTE2>(bufferIndex + READ_SLOT_EVENT_BASE);
    }
    if (sendExpertScales_) {
        Copy(packet[scatterPackedWeightOffsetBytes_ / sizeof(float)],
             broadcastWeights[weightIndex * WEIGHTS_PER_REPEAT], 1UL, 1U, {1, 1, 8, 8});
    }
    SetFlag<HardEvent::V_MTE3>(packetIndex);
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::SendScatterToken(uint32_t bufferIndex,
                                                                                         GM_ADDR destination)
{
    WaitFlag<HardEvent::V_MTE3>(bufferIndex);
    LocalTensor<float> packet =
        scatterPackedBuf_.ReinterpretCast<float>()[bufferIndex * scatterTokenStrideBytes_ / sizeof(float)];
    GlobalTensor<float> remote;
    remote.SetGlobalBuffer((__gm__ float*)destination);
    DataCopy(remote, packet, scatterTokenStrideBytes_ / sizeof(float));
    SetFlag<HardEvent::MTE3_V>(bufferIndex);
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::FlushScatterPending()
{
    if (scatterCompletedCount_ != scatterIssuedCount_) {
        const uint32_t bufferIndex = scatterCompletedCount_ % scatterInputBufferNum_;
        LocalTensor<float> broadcastWeights;
        if (sendExpertScales_) {
            broadcastWeights = scatterBroadcastWeightsBuf_;
        }
        PackScatterToken(bufferIndex, scatterPacketSlot_, broadcastWeights, scatterPendingWeightIndex_[bufferIndex]);
        SendScatterToken(scatterPacketSlot_, scatterPendingAddress_[bufferIndex]);
        if (++scatterPacketSlot_ == scatterPacketBufferNum_) {
            scatterPacketSlot_ = 0U;
        }
        ++scatterCompletedCount_;
    }
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::FinishScatterPipeline()
{
    while (scatterCompletedCount_ != scatterIssuedCount_) {
        FlushScatterPending();
    }
    for (uint32_t bufferIndex = 0U; bufferIndex < scatterInputBufferNum_; ++bufferIndex) {
        WaitFlag<HardEvent::V_MTE2>(bufferIndex + READ_SLOT_EVENT_BASE);
    }
    for (uint32_t bufferIndex = 0U; bufferIndex < scatterPacketBufferNum_; ++bufferIndex) {
        WaitFlag<HardEvent::MTE3_V>(bufferIndex);
    }
    DispatchSync<HardEvent::MTE3_MTE2, true>();
}

template <RoceCombineTypeClass>
__aicore__ inline uint32_t MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::ScatterSourceBucket(uint32_t task,
                                                                                                bool remote)
{
    const uint32_t localBegin = epRankId_ / rankSizePerServer_ * rankSizePerServer_;
    const uint32_t cards = remote ? epWorldSize_ - rankSizePerServer_ : rankSizePerServer_;
    const uint32_t card = task % cards;
    const uint32_t source = remote ? card + (card >= localBegin ? rankSizePerServer_ : 0U) : localBegin + card;
    return task / cards * epWorldSize_ + source;
}

template <RoceCombineTypeClass>
__aicore__ inline bool MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::PrefetchScatterRows(ScatterRange remoteTasks,
                                                                                            ScatterRange localTasks,
                                                                                            uint32_t ubOffset)
{
    uint32_t first = moeExpertPerRankNum_ * epWorldSize_;
    uint32_t last = 0U;
    if (remoteTasks.begin < remoteTasks.end) {
        first = ScatterSourceBucket(remoteTasks.begin, true);
        last = ScatterSourceBucket(remoteTasks.end - 1U, true);
    }
    if (localTasks.begin < localTasks.end) {
        first = AscendC::Std::min(first, ScatterSourceBucket(localTasks.begin, false));
        last = AscendC::Std::max(last, ScatterSourceBucket(localTasks.end - 1U, false));
    }
    if (first > last) {
        return false;
    }
    const uint32_t begin = first == 0U ? 0U : static_cast<uint32_t>(scatterPrefixBuf_.GetValue(first - 1U));
    const uint32_t count = static_cast<uint32_t>(scatterPrefixBuf_.GetValue(last)) - begin;
    const uint32_t cardSlots = AscendC::Std::max(epWorldSize_ - rankSizePerServer_, rankSizePerServer_);
    const uint32_t repeats = Ceil(count, WEIGHTS_PER_REPEAT);
    const uint32_t broadcastRows =
        scatterInputBufferNum_ * SCATTER_CACHE_ROWS + cardSlots * SCATTER_CACHE_ROWS * sizeof(int32_t) / UB_ALIGN;
    if (count == 0U || count > cardSlots * SCATTER_CACHE_ROWS || repeats > 255U ||
        (sendExpertScales_ && repeats * WEIGHTS_PER_REPEAT > broadcastRows)) {
        return false;
    }
    InitScatterBuffers(ubOffset);
    DataCopyPad(scatterRowsBuf_, expandIdxGM_[static_cast<uint64_t>(begin) * EXPAND_IDX_INFO],
                DataCopyExtParams{1U, count * EXPAND_IDX_INFO * uint32_t(sizeof(int32_t)), 0U, 0U, 0U},
                DataCopyPadExtParams<int32_t>{false, 0U, 0U, 0});
    if (sendExpertScales_) {
        if (epRankId_ < sharedExpertRankNum_) {
            Duplicate(scatterWeightsBuf_, 1.0f, repeats * WEIGHTS_PER_REPEAT);
        } else {
            DataCopyPad(scatterWeightsBuf_, expandScalesGM_[begin],
                        DataCopyExtParams{1U, count * uint32_t(sizeof(float)), 0U, 0U, 0U},
                        DataCopyPadExtParams<float>{false, 0U, 0U, 0.0f});
            DispatchSync<HardEvent::MTE2_V, true>();
        }
        Brcb(scatterBroadcastWeightsBuf_, scatterWeightsBuf_, static_cast<uint8_t>(repeats), {1, 8});
    }
    DispatchSync<HardEvent::MTE2_S, true>();
    prefetchedRowBegin_ = begin;
    hasPrefetchedRows_ = true;
    return true;
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::SendScatterCardRows(
    uint32_t cacheSlot, GM_ADDR base, uint32_t rowBegin, uint32_t cacheOffset, uint32_t rowCount)
{
    const uint32_t weightBase = scatterBroadcastSlot_ * SCATTER_CACHE_ROWS;
    if (sendExpertScales_) {
        Brcb(scatterBroadcastWeightsBuf_[weightBase * WEIGHTS_PER_REPEAT],
             scatterWeightsBuf_[cacheSlot * SCATTER_CACHE_ROWS],
             static_cast<uint8_t>(SCATTER_CACHE_ROWS / WEIGHTS_PER_REPEAT), {1, 8});
    }
    LocalTensor<int32_t> rows = scatterRowsBuf_[cacheSlot * SCATTER_CACHE_ROWS * EXPAND_IDX_INFO];
    LocalTensor<int32_t> tokens = scatterTokenIdsBuf_[cacheSlot * SCATTER_CACHE_ROWS];
    for (uint32_t row = 0U; row < rowCount; ++row) {
        const uint32_t index = cacheOffset + row;
        const uint32_t token = static_cast<uint32_t>(tokens.GetValue(index));
        const uint32_t topk = static_cast<uint32_t>(rows.GetValue(index * EXPAND_IDX_INFO + 2U));
        IssueScatterRow(base, rowBegin + row, token, topk, weightBase + index);
    }
    scatterBroadcastSlot_ = (scatterBroadcastSlot_ + 1U) % scatterInputBufferNum_;
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::IssueScatterRow(GM_ADDR base, uint32_t row,
                                                                                        uint32_t token, uint32_t topk,
                                                                                        uint32_t weight)
{
    const uint64_t slot = static_cast<uint64_t>(token) * commSlotNum_ + topk;
    const uint32_t bufferIndex = scatterIssuedCount_ % scatterInputBufferNum_;
    CopyScatterInput(row, bufferIndex);
    scatterPendingAddress_[bufferIndex] = base + slot * scatterTokenStrideBytes_;
    scatterPendingWeightIndex_[bufferIndex] = weight;
    ++scatterIssuedCount_;
    if (scatterIssuedCount_ - scatterCompletedCount_ >= scatterIssueDepth_) {
        FlushScatterPending();
    }
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::SendScatterCardChunk(
    uint32_t cacheSlot, GM_ADDR base, ScatterRange rows, uint32_t rowOffset, uint32_t maxRows, bool& active,
    uint32_t ubOffset)
{
    if (!active) {
        InitScatterBuffers(ubOffset);
        active = true;
    }
    const uint32_t row = rows.begin + rowOffset;
    const uint32_t remaining = rows.end - row;
    if (hasPrefetchedRows_) {
        const uint32_t stop = row + AscendC::Std::min(maxRows, remaining);
        for (uint32_t cursor = row; cursor < stop; ++cursor) {
            const uint32_t index = cursor - prefetchedRowBegin_;
            const uint32_t token = scatterRowsBuf_.GetValue(index * EXPAND_IDX_INFO + 1U);
            const uint32_t topk = scatterRowsBuf_.GetValue(index * EXPAND_IDX_INFO + 2U);
            IssueScatterRow(base, cursor, token, topk, index);
        }
        return;
    }
    const uint32_t cacheOffset = rowOffset % SCATTER_CACHE_ROWS;
    if (cacheOffset == 0U) {
        LoadScatterCardCache(cacheSlot, row, AscendC::Std::min(SCATTER_CACHE_ROWS, remaining));
    }
    SendScatterCardRows(cacheSlot, base, row, cacheOffset, AscendC::Std::min(maxRows, remaining));
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::ScatterRemoteExpert(uint32_t expert,
                                                                                            ScatterRange tasks,
                                                                                            bool& active,
                                                                                            uint32_t ubOffset)
{
    const uint32_t localServer = epRankId_ / rankSizePerServer_;
    const uint32_t localRankBegin = localServer * rankSizePerServer_;
    bool hasMore = true;
    for (uint32_t rowOffset = 0U; hasMore; rowOffset += SCATTER_REMOTE_ROW_STEP) {
        hasMore = false;
        for (uint32_t task = tasks.begin; task < tasks.end; ++task) {
            const uint32_t sourceRank = task < localRankBegin ? task : task + rankSizePerServer_;
            const ScatterRange rows = GetScatterRowRange(expert, sourceRank);
            const uint32_t rowCount = rows.end - rows.begin;
            if (rowOffset >= rowCount) {
                continue;
            }
            GM_ADDR base =
                GetScatterCardBase(localRankBegin + sourceRank % rankSizePerServer_, sourceRank / rankSizePerServer_);
            SendScatterCardChunk(task - tasks.begin, base, rows, rowOffset, SCATTER_REMOTE_ROW_STEP, active, ubOffset);
            hasMore = hasMore || rowCount - rowOffset > SCATTER_REMOTE_ROW_STEP;
        }
    }
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::IssueLocalRowRange(uint32_t first,
                                                                                           uint32_t last,
                                                                                           uint32_t server)
{
    const uint32_t begin = first == 0U ? 0U : static_cast<uint32_t>(scatterPrefixBuf_.GetValue(first - 1U));
    const uint32_t end = static_cast<uint32_t>(scatterPrefixBuf_.GetValue(last - 1U));
    uint32_t previous = epWorldSize_;
    GM_ADDR base = nullptr;
    for (uint32_t row = begin; row < end; ++row) {
        const uint32_t index = row - prefetchedRowBegin_;
        const uint32_t triplet = index * EXPAND_IDX_INFO;
        const uint32_t rank = scatterRowsBuf_.GetValue(triplet);
        if (rank != previous) {
            base = GetScatterCardBase(rank, server);
            previous = rank;
        }
        const uint32_t token = scatterRowsBuf_.GetValue(triplet + 1U);
        const uint32_t topk = scatterRowsBuf_.GetValue(triplet + 2U);
        IssueScatterRow(base, row, token, topk, index);
    }
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::ScatterLocalExpert(uint32_t expert,
                                                                                           ScatterRange tasks,
                                                                                           bool& active,
                                                                                           uint32_t ubOffset)
{
    const uint32_t localServer = epRankId_ / rankSizePerServer_;
    const uint32_t localRankBegin = localServer * rankSizePerServer_;
    const uint32_t groupBegin = tasks.begin / SCATTER_LOCAL_GROUP_CARDS * SCATTER_LOCAL_GROUP_CARDS;
    const uint32_t ownPosition = (epRankId_ - localRankBegin) % SCATTER_LOCAL_GROUP_CARDS;
    uint32_t next = spreadLocalScatter_ ? AscendC::Std::max(tasks.begin, groupBegin + ownPosition) : tasks.begin;
    if (hasPrefetchedRows_) {
        const uint32_t first = expert * epWorldSize_ + localRankBegin;
        const uint32_t pivot = next < tasks.end ? next : tasks.begin;
        IssueLocalRowRange(first + pivot, first + tasks.end, localServer);
        if (pivot != tasks.begin) {
            IssueLocalRowRange(first + tasks.begin, first + pivot, localServer);
        }
        return;
    }
    for (uint32_t left = tasks.end - tasks.begin; left != 0U; --left) {
        if (next >= tasks.end) {
            next = tasks.begin;
        }
        const uint32_t rank = localRankBegin + next++;
        const ScatterRange rows = GetScatterRowRange(expert, rank);
        if (rows.begin == rows.end) {
            continue;
        }
        GM_ADDR base = GetScatterCardBase(rank, localServer);
        for (uint32_t rowOffset = 0U; rowOffset < rows.end - rows.begin; rowOffset += SCATTER_CACHE_ROWS) {
            SendScatterCardChunk(0U, base, rows, rowOffset, SCATTER_CACHE_ROWS, active, ubOffset);
        }
    }
}

template <RoceCombineTypeClass>
__aicore__ inline uint32_t MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::FindScatterBucket(uint32_t row,
                                                                                              uint32_t buckets)
{
    uint32_t begin = 0U;
    while (begin < buckets) {
        const uint32_t mid = begin + (buckets - begin) / 2U;
        if (static_cast<uint32_t>(scatterPrefixBuf_.GetValue(mid)) <= row) {
            begin = mid + 1U;
        } else {
            buckets = mid;
        }
    }
    return begin;
}

template <RoceCombineTypeClass>
__aicore__ inline typename MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::ScatterRange
MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::GetScatterCoreRange(uint32_t count)
{
    const uint64_t total = count;
    return {static_cast<uint32_t>(total * aivId_ / sendAivNum_),
            static_cast<uint32_t>(total * (aivId_ + 1U) / sendAivNum_)};
}

template <RoceCombineTypeClass>
__aicore__ inline uint32_t MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::CountLocalScatterBuckets(uint32_t end)
{
    const uint32_t localBegin = epRankId_ / rankSizePerServer_ * rankSizePerServer_;
    const uint32_t rank = end % epWorldSize_;
    const uint32_t local = AscendC::Std::min(AscendC::Std::max(rank, localBegin) - localBegin, rankSizePerServer_);
    return end / epWorldSize_ * rankSizePerServer_ + local;
}

template <RoceCombineTypeClass>
__aicore__ inline bool MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::LocalScatterReusesInputs(ScatterRange tasks)
{
    const uint32_t firstRank = epRankId_ / rankSizePerServer_ * rankSizePerServer_;
    uint32_t rows = 0U;
    while (tasks.begin < tasks.end) {
        const uint32_t expert = tasks.begin / rankSizePerServer_;
        const uint32_t card = tasks.begin % rankSizePerServer_;
        const uint32_t count = AscendC::Std::min(tasks.end - tasks.begin, rankSizePerServer_ - card);
        const uint32_t first = expert * epWorldSize_ + firstRank + card;
        const uint32_t begin = first == 0U ? 0U : static_cast<uint32_t>(scatterPrefixBuf_.GetValue(first - 1U));
        rows += static_cast<uint32_t>(scatterPrefixBuf_.GetValue(first + count - 1U)) - begin;
        if (rows > scatterInputBufferNum_) {
            return true;
        }
        tasks.begin += count;
    }
    return false;
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::ScatterSourceServers(ScatterRange tasks,
                                                                                             bool remote, bool& active,
                                                                                             uint32_t ubOffset)
{
    const uint32_t sourceCards = remote ? epWorldSize_ - rankSizePerServer_ : rankSizePerServer_;
    const uint32_t groupCards = remote ? sourceCards : SCATTER_LOCAL_GROUP_CARDS;
    const uint32_t localRank = epRankId_ % rankSizePerServer_;
    uint32_t groupBegin = spreadLocalScatter_ ? localRank / SCATTER_LOCAL_GROUP_CARDS * SCATTER_LOCAL_GROUP_CARDS : 0U;
    for (uint32_t offset = 0U; offset < sourceCards; offset += groupCards) {
        for (uint32_t begin = tasks.begin; begin < tasks.end;) {
            const uint32_t expert = begin / sourceCards;
            const uint32_t expertBase = expert * sourceCards;
            const uint32_t end = AscendC::Std::min(tasks.end, expertBase + sourceCards);
            const ScatterRange cards = {AscendC::Std::max(groupBegin, begin - expertBase),
                                        AscendC::Std::min(groupBegin + groupCards, end - expertBase)};
            begin = end;
            if (cards.begin < cards.end) {
                if (remote) {
                    ScatterRemoteExpert(expert, cards, active, ubOffset);
                } else {
                    ScatterLocalExpert(expert, cards, active, ubOffset);
                }
                if (!spreadLocalScatter_) {
                    FlushScatterPending();
                }
            }
        }
        groupBegin += groupCards;
        if (groupBegin >= sourceCards) {
            groupBegin = 0U;
        }
    }
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::ScatterTokenToLocal()
{
    InitScatterLayout();
    const uint32_t remoteCards = epWorldSize_ - rankSizePerServer_;
    uint32_t ubOffset = 0U;
    const uint32_t bucketCount = moeExpertPerRankNum_ * epWorldSize_;
    if (bucketCount == 0U) {
        return;
    }
    InitScatterCardBuffers(AscendC::Std::max(remoteCards, rankSizePerServer_), ubOffset);
    LoadScatterPrefixes();
    ScatterRange remoteTasks;
    ScatterRange localTasks;
    if (enablePreReduce_) {
        // Each phase has its own dense (expert, source card) task space.
        remoteTasks = GetScatterCoreRange(moeExpertPerRankNum_ * remoteCards);
        localTasks = GetScatterCoreRange(moeExpertPerRankNum_ * rankSizePerServer_);
    } else {
        const uint32_t rowCount = static_cast<uint32_t>(scatterPrefixBuf_.GetValue(bucketCount - 1U));
        const ScatterRange rows = GetScatterCoreRange(rowCount);
        const ScatterRange buckets = {FindScatterBucket(rows.begin, bucketCount),
                                      FindScatterBucket(rows.end, bucketCount)};
        // Each prefix of the full bucket table contains local buckets and the remaining remote buckets.
        localTasks = {CountLocalScatterBuckets(buckets.begin), CountLocalScatterBuckets(buckets.end)};
        remoteTasks = {buckets.begin - localTasks.begin, buckets.end - localTasks.end};
    }
    bool active = enablePreReduce_ && PrefetchScatterRows(remoteTasks, localTasks, ubOffset);
    scatterIssueDepth_ = AscendC::Std::min(2U, scatterInputBufferNum_);
    ScatterSourceServers(remoteTasks, true, active, ubOffset);
    spreadLocalScatter_ = hasPrefetchedRows_ && LocalScatterReusesInputs(localTasks);
    if (spreadLocalScatter_) {
        scatterIssueDepth_ = scatterInputBufferNum_;
    }
    ScatterSourceServers(localTasks, false, active, ubOffset);
    if (active) {
        FinishScatterPipeline();
    }
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::InitReceiveFlagBuffers(uint32_t blockCount,
                                                                                               uint32_t& ubOffset)
{
    const uint32_t flagsBytes = Ceil(blockCount * sizeof(uint64_t), ALIGNED_LEN_256) * ALIGNED_LEN_256;
    receiveFlagCompareCount_ = flagsBytes / sizeof(uint64_t);
    const uint32_t flagCompareBytes = Ceil(receiveFlagCompareCount_ / BITS_PER_BYTE, UB_ALIGN) * UB_ALIGN;
    const uint32_t selectedFlagsBytes = Ceil(blockCount * sizeof(uint32_t), UB_ALIGN) * UB_ALIGN;
    receiveFlagsBuf_ = LocalTensor<uint64_t>(TPosition::VECCALC, ubOffset, flagsBytes / sizeof(uint64_t));
    ubOffset += flagsBytes;
    receiveFlagCompareBuf_ = LocalTensor<uint8_t>(TPosition::VECCALC, ubOffset, flagCompareBytes);
    ubOffset += flagCompareBytes;
    receiveReadyFlagsBuf_ = LocalTensor<uint32_t>(TPosition::VECCALC, ubOffset, selectedFlagsBytes / sizeof(uint32_t));
    ubOffset += selectedFlagsBytes;
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::InitReceiveBuffers(uint32_t blockCount,
                                                                                           uint32_t& ubOffset,
                                                                                           bool clearResult,
                                                                                           uint32_t sumBufferCount)
{
    AscendC::SetCtrlSpr<FLOAT_OVERFLOW_CTRL_BIT, FLOAT_OVERFLOW_CTRL_BIT>(0);
    InitReceiveFlagBuffers(blockCount, ubOffset);
    receiveInputStrideBytes_ = blockCount * PAYLOAD_DATA_BYTES;
    receiveFloatBytes_ = Ceil(axisH_ * sizeof(float), ALIGNED_LEN_256 * INT8_DIVIVE) * ALIGNED_LEN_256 * INT8_DIVIVE;
    const uint32_t inputBytes = receiveInputBufferNum_ * receiveInputStrideBytes_;
    uint32_t resultBytes = AscendC::Std::max(interServerBlockCount_ * PAYLOAD_DATA_BYTES, scatterInputStrideBytes_);
    if constexpr (QuantMode == MXFP8_E5M2_COMM_QUANT || QuantMode == MXFP8_E4M3_COMM_QUANT) {
        if (enablePreReduce_) {
            const uint32_t mxInputBytes = Align256(axisH_) * sizeof(ExpandXType);
            resultBytes = AscendC::Std::max(resultBytes, mxInputBytes);
        }
    }
    receiveInputBuf_ = LocalTensor<uint8_t>(TPosition::VECCALC, ubOffset, inputBytes);
    ubOffset += inputBytes;
    const uint32_t sumBytes = sumBufferCount * receiveFloatBytes_;
    receiveSumBuf_ = LocalTensor<float>(TPosition::VECCALC, ubOffset, sumBytes / sizeof(float));
    ubOffset += sumBytes;
    receiveSum_ = receiveSumBuf_;
    receiveResultBuf_ = LocalTensor<uint8_t>(TPosition::VECCALC, ubOffset, resultBytes);
    ubOffset += resultBytes;
    if constexpr (QuantMode == UNQUANT) {
        receiveDequantFloatBuf_ = LocalTensor<float>(TPosition::VECCALC, ubOffset, receiveFloatBytes_ / sizeof(float));
        ubOffset += receiveFloatBytes_;
    }
    if (clearResult) {
        Duplicate(receiveResultBuf_, static_cast<uint8_t>(0), resultBytes);
    }
    receiveInputSlot_ = 0U;
    InitInputEvents(receiveInputBufferNum_);
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::InitReceiveFlagPrefetch(uint32_t tokenCount,
                                                                                                uint32_t blockCount,
                                                                                                uint32_t& ubOffset)
{
    receiveFlagBufferNum_ = AscendC::Std::min(receiveInputBufferNum_, tokenCount);
    receiveFlagStride_ = Ceil(blockCount * sizeof(uint64_t), UB_ALIGN) * UB_ALIGN / sizeof(uint64_t);
    const uint32_t flagCount = commSlotNum_ * receiveFlagStride_;
    const uint32_t compareBytes = Align32(Ceil(flagCount, BITS_PER_BYTE));
    // Reuse the single-route flag buffer when all packed results fit, with one aligned bitmap per live slot.
    if (receiveFlagStride_ <= 32U && (receiveFlagStride_ & (receiveFlagStride_ - 1U)) == 0U && flagCount % 32U == 0U &&
        compareBytes * receiveFlagBufferNum_ <= receiveFlagCompareCount_ * sizeof(uint64_t)) {
        receiveCompareSlotBytes_ = compareBytes;
    } else {
        receiveCompareSlotBytes_ = 0U;
    }
    const uint32_t prefetchBytes = receiveFlagBufferNum_ * commSlotNum_ * receiveFlagStride_ * sizeof(uint64_t);
    receivePrefetchFlagsBuf_ = LocalTensor<uint64_t>(TPosition::VECCALC, ubOffset, prefetchBytes / sizeof(uint64_t));
    ubOffset += prefetchBytes;
    for (uint32_t slot = 0U; slot < receiveFlagBufferNum_; ++slot) {
        SetFlag<HardEvent::S_MTE2>(slot + READ_SLOT_EVENT_BASE);
    }
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::LoadReceiveFlags(GM_ADDR address,
                                                                                         LocalTensor<uint64_t> flags,
                                                                                         uint32_t blocks)
{
    GlobalTensor<uint64_t> source;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(address + PAYLOAD_DATA_BYTES));
    source.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopyPad<uint64_t, PaddingMode::Compact>(flags, source,
                                                DataCopyExtParams{static_cast<uint16_t>(blocks), sizeof(uint64_t),
                                                                  PAYLOAD_BLOCK_BYTES - sizeof(uint64_t), 0U, 0U},
                                                DataCopyPadExtParams<uint64_t>{false, 0U, 0U, 0U});
}

template <RoceCombineTypeClass>
template <bool Final>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::PrefetchReceiveFlags(uint32_t token,
                                                                                             uint32_t slot)
{
    WaitFlag<HardEvent::S_MTE2>(slot + READ_SLOT_EVENT_BASE);
    LocalTensor<uint32_t> waits = Final ? finalWaitMasksBuf_ : gatherWaitMasksBuf_;
    uint32_t mask = waits.GetValue(token);
    receiveFlagTokens_[slot] = token;
    receiveFlagMasks_[slot] = mask;
    LocalTensor<uint64_t> flags = receivePrefetchFlagsBuf_[slot * commSlotNum_ * receiveFlagStride_];
    while (mask != 0U) {
        const uint32_t bit = static_cast<uint32_t>(ScalarGetSFFValue<1>(static_cast<uint64_t>(mask)));
        mask &= mask - 1U;
        GM_ADDR address;
        uint32_t blocks = scatterBlockCount_;
        if constexpr (Final) {
            const uint32_t server = GetFinalComputeServer(token, bit);
            const uint32_t local = epRankId_ / rankSizePerServer_;
            const uint64_t physicalToken = finalTokenBegin_ + token;
            address = GetInterServerReceiveAddr(server, static_cast<uint32_t>(physicalToken), bit);
            if (server != local) {
                blocks = interServerBlockCount_;
            }
        } else {
            address = GetGatherTokenAddr(token) + static_cast<uint64_t>(bit) * scatterTokenStrideBytes_;
        }
        LoadReceiveFlags(address, flags[bit * receiveFlagStride_], blocks);
    }
    if (receiveCompareSlotBytes_ != 0U) {
        DispatchSync<HardEvent::MTE2_V, true>(METADATA_EVENT);
        LocalTensor<uint8_t> packed = receiveFlagsBuf_.ReinterpretCast<uint8_t>()[slot * receiveCompareSlotBytes_];
        Compares(packed, flags, opSequence_, CMPMODE::EQ, commSlotNum_ * receiveFlagStride_);
        SetFlag<HardEvent::V_S>(slot + READ_SLOT_EVENT_BASE);
    } else {
        SetFlag<HardEvent::MTE2_S>(slot + READ_SLOT_EVENT_BASE);
    }
}

template <RoceCombineTypeClass>
__aicore__ inline bool MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::MatchReceiveFlags(LocalTensor<uint64_t> flags,
                                                                                          uint32_t slot,
                                                                                          uint32_t offset,
                                                                                          uint32_t blocks)
{
    if (receiveCompareSlotBytes_ != 0U) {
        LocalTensor<uint32_t> packed = receiveFlagsBuf_.ReinterpretCast<uint32_t>();
        const uint32_t word = packed.GetValue(slot * receiveCompareSlotBytes_ / sizeof(uint32_t) + offset / 32U);
        const uint32_t expected = static_cast<uint32_t>((uint64_t{1} << blocks) - 1U);
        return ((word >> (offset % 32U)) & expected) == expected;
    }
    for (uint32_t block = 0U; block < blocks; ++block) {
        if (flags.GetValue(offset + block) != opSequence_) {
            return false;
        }
    }
    return true;
}

template <RoceCombineTypeClass>
template <bool Final>
__aicore__ inline uint32_t MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::ConsumeReceiveFlags(uint32_t slot)
{
    if (receiveCompareSlotBytes_ != 0U) {
        WaitFlag<HardEvent::V_S>(slot + READ_SLOT_EVENT_BASE);
    } else {
        WaitFlag<HardEvent::MTE2_S>(slot + READ_SLOT_EVENT_BASE);
    }
    uint32_t ready = 0U;
    uint32_t mask = receiveFlagMasks_[slot];
    LocalTensor<uint64_t> flags = receivePrefetchFlagsBuf_[slot * commSlotNum_ * receiveFlagStride_];
    while (mask != 0U) {
        const uint32_t bit = static_cast<uint32_t>(ScalarGetSFFValue<1>(static_cast<uint64_t>(mask)));
        mask &= mask - 1U;
        const uint32_t offset = bit * receiveFlagStride_;
        uint32_t blocks = scatterBlockCount_;
        if constexpr (Final) {
            if (scatterBlockCount_ != interServerBlockCount_) {
                const bool remote =
                    GetFinalComputeServer(receiveFlagTokens_[slot], bit) != epRankId_ / rankSizePerServer_;
                if (remote) {
                    blocks = interServerBlockCount_;
                }
            }
        }
        if (MatchReceiveFlags(flags, slot, offset, blocks)) {
            ready |= 1U << bit;
        }
    }
    SetFlag<HardEvent::S_MTE2>(slot + READ_SLOT_EVENT_BASE);
    return ready;
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::FinishReceiveFlagPrefetch()
{
    for (uint32_t slot = 0U; slot < receiveFlagBufferNum_; ++slot) {
        WaitFlag<HardEvent::S_MTE2>(slot + READ_SLOT_EVENT_BASE);
    }
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::InitGatherBuffers(uint32_t mapCount,
                                                                                          uint32_t& ubOffset)
{
    if (!enablePreReduce_) {
        InitReceiveFlagBuffers(scatterBlockCount_, ubOffset);
        const uint32_t packedBytes = gatherPacketBufferNum_ * interServerTokenStrideBytes_;
        gatherPackedBuf_ = LocalTensor<uint64_t>(TPosition::VECCALC, ubOffset, packedBytes / sizeof(uint64_t));
        ubOffset += packedBytes;
        for (uint32_t bufferIndex = 0U; bufferIndex < gatherPacketBufferNum_; ++bufferIndex) {
            SetFlag<HardEvent::MTE3_MTE2>(bufferIndex);
        }
        return;
    }
    InitCommQuantBuffers(ubOffset);
    receiveInputBufferNum_ = gatherInputBufferNum_;
    InitReceiveBuffers(scatterBlockCount_, ubOffset, true, GATHER_SUM_BUFFER_NUM);
    gatherSumBufferIndex_ = 0U;
    gatherPartialsResident_ = QuantMode == UNQUANT && mapCount <= GATHER_SUM_BUFFER_NUM;
    const uint32_t packedBytes = gatherPacketBufferNum_ * interServerTokenStrideBytes_;
    gatherPackedBuf_ = LocalTensor<uint64_t>(TPosition::VECCALC, ubOffset, packedBytes / sizeof(uint64_t));
    ubOffset += packedBytes;
    Duplicate(gatherPackedBuf_, opSequence_, packedBytes / sizeof(uint64_t));
    for (uint32_t bufferIndex = 0U; bufferIndex < gatherPacketBufferNum_; ++bufferIndex) {
        SetFlag<HardEvent::MTE3_V>(bufferIndex);
    }
    if (!gatherPartialsResident_) {
        for (uint32_t bufferIndex = 0U; bufferIndex < GATHER_SUM_BUFFER_NUM; ++bufferIndex) {
            const TEventID partialEvent = GATHER_PARTIAL_EVENT_BASE + bufferIndex;
            SetFlag<HardEvent::MTE3_V>(partialEvent);
            SetFlag<HardEvent::MTE3_MTE2>(partialEvent);
        }
    }
    InitReceiveFlagPrefetch(mapCount, scatterBlockCount_, ubOffset);
}

template <RoceCombineTypeClass>
template <bool UseVector>
__aicore__ inline bool MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::IsReceiveSlotReady(GM_ADDR slotAddress,
                                                                                           uint32_t blockCount)
{
    GlobalTensor<uint64_t> flagsGM;
    flagsGM.SetGlobalBuffer((__gm__ uint64_t*)(slotAddress + PAYLOAD_DATA_BYTES));
    flagsGM.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    LocalTensor<uint64_t> flags = receiveFlagsBuf_;
    if constexpr (UseVector) {
        SetFlag<HardEvent::V_MTE2>(METADATA_EVENT);
        WaitFlag<HardEvent::V_MTE2>(METADATA_EVENT);
    }
    DataCopyPad<uint64_t, PaddingMode::Compact>(flags, flagsGM,
                                                DataCopyExtParams{static_cast<uint16_t>(blockCount), sizeof(uint64_t),
                                                                  PAYLOAD_BLOCK_BYTES - sizeof(uint64_t), 0U, 0U},
                                                DataCopyPadExtParams<uint64_t>{false, 0U, 0U, 0U});
    if constexpr (UseVector) {
        SetFlag<HardEvent::MTE2_V>(METADATA_EVENT);
        WaitFlag<HardEvent::MTE2_V>(METADATA_EVENT);
        LocalTensor<uint8_t> compare = receiveFlagCompareBuf_;
        Compares(compare, flags, opSequence_, CMPMODE::EQ, receiveFlagCompareCount_);
        uint64_t readyCount = 0U;
        GatherMask(receiveReadyFlagsBuf_, flags.ReinterpretCast<uint32_t>(), compare.ReinterpretCast<uint32_t>(), true,
                   blockCount, {1, 1, 0, 0}, readyCount);
        DispatchSync<HardEvent::V_S, true>();
        return readyCount == blockCount;
    } else {
        SetFlag<HardEvent::MTE2_S>(METADATA_EVENT);
        WaitFlag<HardEvent::MTE2_S>(METADATA_EVENT);
        for (uint32_t block = 0U; block < blockCount; ++block) {
            if (flags.GetValue(block) != opSequence_) {
                return false;
            }
        }
        return true;
    }
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::LoadReceivePayload(
    GM_ADDR address, LocalTensor<ExpandXType> input, uint32_t blocks)
{
    GlobalTensor<ExpandXType> source;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ ExpandXType*>(address));
    DataCopyPad(input, source, DataCopyExtParams{static_cast<uint16_t>(blocks), PAYLOAD_DATA_BYTES, UB_ALIGN, 0U, 0U},
                DataCopyPadExtParams<ExpandXType>{false, 0U, 0U, 0});
}

template <RoceCombineTypeClass>
template <bool IsIntraServer>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::CopyReceiveInput(GM_ADDR slotAddress,
                                                                                         uint32_t bufferIndex)
{
    WaitFlag<HardEvent::V_MTE2>(bufferIndex + READ_SLOT_EVENT_BASE);
    LocalTensor<ExpandXType> input =
        receiveInputBuf_.ReinterpretCast<ExpandXType>()[bufferIndex * receiveInputStrideBytes_ / sizeof(ExpandXType)];
    LoadReceivePayload(slotAddress, input, IsIntraServer ? scatterBlockCount_ : interServerBlockCount_);
    SetFlag<HardEvent::MTE2_V>(bufferIndex + READ_SLOT_EVENT_BASE);
}

template <RoceCombineTypeClass>
template <bool Initialize, typename ValueType>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::AccumulateWeightedInput(
    LocalTensor<ValueType>& values, LocalTensor<ExpandXType>& packet)
{
    __ubuf__ ValueType* data = (__ubuf__ ValueType*)values.GetPhyAddr();
    __ubuf__ float* sum = (__ubuf__ float*)receiveSum_.GetPhyAddr();
    __ubuf__ float* weight = (__ubuf__ float*)packet.GetPhyAddr() + scatterWeightOffsetBytes_ / sizeof(float);
    const uint32_t elementsPerRepeat = GetVecLen() / sizeof(float);
    const uint16_t repeatTimes = static_cast<uint16_t>(Ceil(axisH_, elementsPerRepeat));
    uint32_t remaining = axisH_;
    __VEC_SCOPE__
    {
        Reg::RegTensor<float> weightReg;
        Reg::RegTensor<float> valueReg;
        Reg::RegTensor<float> sumReg;
        Reg::RegTensor<ExpandXType> inputReg;
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(weightReg, weight);
        for (uint16_t repeat = 0U; repeat < repeatTimes; ++repeat) {
            const uint32_t offset = repeat * elementsPerRepeat;
            Reg::MaskReg mask = Reg::UpdateMask<float>(remaining);
            if constexpr (Std::IsSame<ValueType, float>::value) {
                Reg::LoadAlign(valueReg, data + offset);
            } else {
                Reg::LoadAlign<ExpandXType, Reg::LoadDist::DIST_UNPACK_B16>(inputReg, data + offset);
                Reg::Cast<float, ExpandXType, RECEIVE_WIDEN_CAST>(valueReg, inputReg, mask);
            }
            Reg::Mul(valueReg, valueReg, weightReg, mask);
            if constexpr (Initialize) {
                Reg::Adds(valueReg, valueReg, 0.0f, mask);
            } else {
                Reg::LoadAlign(sumReg, sum + offset);
                Reg::Add(valueReg, sumReg, valueReg, mask);
            }
            Reg::StoreAlign(sum + offset, valueReg, mask);
        }
    }
}

template <RoceCombineTypeClass>
template <bool IsIntraServer, bool Initialize>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::AccumulateRawInput(
    LocalTensor<ExpandXType>& input, float expertScale)
{
    if constexpr (IsIntraServer) {
        constexpr uint32_t lanes = GetVecLen() / sizeof(float);
        if (hasExpertScales_ && Ceil(axisH_, lanes) * lanes * sizeof(ExpandXType) <= receiveInputStrideBytes_) {
            AccumulateWeightedInput<Initialize>(input, input);
            return;
        }
    }
    LocalTensor<float> temporary = Initialize ? receiveSum_ : GetReceiveFloatScratch();
    Cast(temporary, input, RoundMode::CAST_NONE, axisH_);
    if constexpr (IsIntraServer) {
        if (hasExpertScales_) {
            // A narrow last DMA block cannot supply an entire unpacked vector load. FP32 scratch is padded.
            AccumulateWeightedInput<Initialize>(temporary, input);
            return;
        }
    } else if (hasExpertScales_ && !enablePreReduce_) {
        Muls(temporary, temporary, expertScale, axisH_);
    }
    if constexpr (Initialize) {
        Adds(receiveSum_, temporary, 0.0f, axisH_);
    } else {
        Add(receiveSum_, receiveSum_, temporary, axisH_);
    }
}

template <RoceCombineTypeClass>
template <bool IsIntraServer, bool Initialize>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::AccumulateReceiveInput(uint32_t bufferIndex,
                                                                                               float expertScale)
{
    WaitFlag<HardEvent::MTE2_V>(bufferIndex + READ_SLOT_EVENT_BASE);
    LocalTensor<ExpandXType> input =
        receiveInputBuf_.ReinterpretCast<ExpandXType>()[bufferIndex * receiveInputStrideBytes_ / sizeof(ExpandXType)];
    LocalTensor<float> sum = receiveSum_;
    if constexpr (QuantMode > UNQUANT && !IsIntraServer) {
        const uint32_t quantScaleNum = commQuant_.quantScaleNum_;
        LocalTensor<float> temporary = commQuant_.winTpSendCountFloatTensor_;
        LocalTensor<ExpandXType> output = receiveResultBuf_.ReinterpretCast<ExpandXType>();
        if (hasExpertScales_ && !enablePreReduce_) {
            commQuant_.DeQuantProcess(input, output, temporary, sum, expertScale);
        } else {
            commQuant_.DeQuantProcessWithoutExpertScale(input, output, temporary, sum);
        }
        commQuant_.axisH_ = axisH_;
        commQuant_.quantScaleNum_ = quantScaleNum;
    } else {
        AccumulateRawInput<IsIntraServer, Initialize>(input, expertScale);
    }
    SetFlag<HardEvent::V_MTE2>(bufferIndex + READ_SLOT_EVENT_BASE);
}

template <RoceCombineTypeClass>
__aicore__ inline uint64_t MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::GetServerCommInfoOffset(
    uint32_t serverId) const
{
    return static_cast<uint64_t>(serverId) * (alignedTokenNumPerRank_ + UB_ALIGN / sizeof(uint32_t));
}

template <RoceCombineTypeClass>
__aicore__ inline uint32_t MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::GetSourceTokenCount(uint32_t serverId)
{
    const uint32_t header =
        AscendC::ReadGmByPassDCache(serverCommInfoGM_.GetPhyAddr(GetServerCommInfoOffset(serverId)));
    // Assist records without a tagged count rely on zeroed bitmaps up to maxBs_.
    return AscendC::Std::min(header ^ ROCE_ASSIST_TOKEN_COUNT_TAG, maxBs_);
}

template <RoceCombineTypeClass>
__aicore__ inline bool MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::LoadPairedGatherMasks(uint64_t offset)
{
    const uint32_t stride = gatherTokenStride_;
    if (!enablePreReduce_ || stride <= 1U || gatherServerTokenCount_ <= stride) {
        return false;
    }
    const uint32_t half = Ceil(stride, 2U);
    gatherPeerLane_ = gatherTokenStart_ < half ? gatherTokenStart_ + half : gatherTokenStart_ - half;
    const uint32_t left = AscendC::Std::min(gatherTokenStart_, gatherPeerLane_);
    const uint32_t right = AscendC::Std::max(gatherTokenStart_, gatherPeerLane_);
    const uint32_t waves = Ceil(gatherServerTokenCount_ - left, stride);
    // Each temporary map is at least one UB block. Keep both lane snapshots within that capacity.
    if (right >= stride || waves <= 1U || waves > UB_ALIGN / sizeof(uint32_t)) {
        return false;
    }
    const uint32_t rightWaves = Ceil(gatherServerTokenCount_ - right, stride);
    DataCopyExtParams read{static_cast<uint16_t>(waves), sizeof(uint32_t),
                           (stride - 1U) * static_cast<uint32_t>(sizeof(uint32_t)), 0U, 0U};
    DataCopyPadExtParams<uint32_t> pad{false, 0U, 0U, 0U};
    DataCopyPad<uint32_t, PaddingMode::Compact>(gatherExpectedMasksBuf_, serverCommInfoGM_[offset + left], read, pad);
    read.blockCount = static_cast<uint16_t>(rightWaves);
    DataCopyPad<uint32_t, PaddingMode::Compact>(gatherWaitMasksBuf_, serverCommInfoGM_[offset + right], read, pad);
    DispatchSync<HardEvent::MTE2_S, true>(METADATA_EVENT);
    uint32_t leftInputs = 0U;
    uint32_t rightInputs = 0U;
    for (uint32_t wave = waves; wave-- != 0U;) {
        const uint32_t a = gatherExpectedMasksBuf_.GetValue(wave);
        if (wave >= rightWaves) {
            leftInputs += __builtin_popcount(a);
            continue;
        }
        const uint32_t b = gatherWaitMasksBuf_.GetValue(wave);
        const uint32_t na = __builtin_popcount(a);
        const uint32_t nb = __builtin_popcount(b);
        const bool swap = (leftInputs > rightInputs && na > nb) || (leftInputs < rightInputs && na < nb);
        gatherSwappedWaves_ |= static_cast<uint32_t>(swap) << wave;
        leftInputs += swap ? nb : na;
        rightInputs += swap ? na : nb;
        gatherExpectedMasksBuf_.SetValue(wave, ((gatherTokenStart_ == left) != swap) ? a : b);
    }
    return true;
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::LoadGatherExpectedMasks(uint32_t mapCount)
{
    const uint64_t offset = GetServerCommInfoOffset(gatherServerId_) + UB_ALIGN / sizeof(uint32_t);
    SetFlag<HardEvent::V_MTE2>(METADATA_EVENT);
    WaitFlag<HardEvent::V_MTE2>(METADATA_EVENT);
    gatherSwappedWaves_ = 0U;
    if (LoadPairedGatherMasks(offset)) {
        return;
    }
    LocalTensor<uint32_t> expectedMasks = gatherExpectedMasksBuf_;
    if (gatherTokenStride_ == 1U) {
        DataCopyPad(expectedMasks, serverCommInfoGM_[offset + gatherTokenStart_],
                    DataCopyExtParams{1U, mapCount * uint32_t(sizeof(uint32_t)), 0U, 0U, 0U},
                    DataCopyPadExtParams<uint32_t>{false, 0U, 0U, 0U});
    } else {
        DataCopyPad<uint32_t, PaddingMode::Compact>(
            expectedMasks, serverCommInfoGM_[offset + gatherTokenStart_],
            DataCopyExtParams{static_cast<uint16_t>(mapCount), sizeof(uint32_t),
                              (gatherTokenStride_ - 1U) * uint32_t(sizeof(uint32_t)), 0U, 0U},
            DataCopyPadExtParams<uint32_t>{false, 0U, 0U, 0U});
    }
    SetFlag<HardEvent::MTE2_S>(METADATA_EVENT);
    WaitFlag<HardEvent::MTE2_S>(METADATA_EVENT);
}

template <RoceCombineTypeClass>
__aicore__ inline uint32_t MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::BuildGatherReceivePlan(
    uint32_t mapCount, uint32_t& ubOffset, uint32_t pendingBitmapBytes)
{
    const uint32_t mapBytes = Ceil(mapCount * sizeof(uint32_t), UB_ALIGN) * UB_ALIGN;
    const uint32_t expectedMaskBytes = AscendC::Std::max(mapBytes, pendingBitmapBytes);
    gatherExpectedMasksBuf_ = LocalTensor<uint32_t>(TPosition::VECCALC, ubOffset, expectedMaskBytes / sizeof(uint32_t));
    ubOffset += expectedMaskBytes;
    gatherWaitMasksBuf_ = LocalTensor<uint32_t>(TPosition::VECCALC, ubOffset, mapBytes / sizeof(uint32_t));
    ubOffset += mapBytes;
    gatherPendingTokensBuf_ = LocalTensor<uint32_t>(TPosition::VECCALC, ubOffset, mapBytes / sizeof(uint32_t));
    ubOffset += mapBytes;
    LocalTensor<uint32_t> expectedMasks = gatherExpectedMasksBuf_;
    LocalTensor<uint32_t> waitMasks = gatherWaitMasksBuf_;
    LocalTensor<uint32_t> pendingTokens = gatherPendingTokensBuf_;
    LoadGatherExpectedMasks(mapCount);
    if (pendingBitmapBytes != 0U && enablePreReduce_) {
        // The grouped Sender uses sorted token IDs and keeps their valid bits across ready snapshots.
        CreateVecIndex(waitMasks.ReinterpretCast<int32_t>(), int32_t(0), mapCount);
        DispatchSync<HardEvent::MTE2_V, true>(METADATA_EVENT);
        Compares(receiveFlagCompareBuf_, expectedMasks.ReinterpretCast<int32_t>(), int32_t(0), CMPMODE::NE, mapCount);
        uint64_t selected = 0U;
        GatherMask(pendingTokens, waitMasks, receiveFlagCompareBuf_.ReinterpretCast<uint32_t>(), true, mapCount,
                   {1, 1, 0, 0}, selected);
        DispatchSync<HardEvent::V_S, true>();
        LocalTensor<uint64_t> valid = waitMasks.ReinterpretCast<uint64_t>();
        LocalTensor<uint64_t> compact = receiveFlagCompareBuf_.ReinterpretCast<uint64_t>();
        for (uint32_t word = 0U; word < Ceil(mapCount, SENDER_TOKENS_PER_WORD); ++word) {
            valid.SetValue(word, compact.GetValue(word));
        }
        return static_cast<uint32_t>(selected);
    }
    uint32_t pendingCount = 0U;
    for (uint32_t index = 0U; index < mapCount; ++index) {
        const uint32_t mask = expectedMasks.GetValue(index);
        const uint32_t token = GetGatherTokenId(index);
        if (mask != 0U && token < maxBs_) {
            waitMasks.SetValue(index, mask);
            pendingTokens.SetValue(pendingCount++, index);
        }
    }
    return pendingCount;
}

template <RoceCombineTypeClass>
__aicore__ inline uint32_t MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::GetGatherTokenId(uint32_t mapIndex)
{
    const uint32_t lane = gatherSwappedWaves_ != 0U && ((gatherSwappedWaves_ >> mapIndex) & 1U) != 0U ?
                              gatherPeerLane_ :
                              gatherTokenStart_;
    return lane + mapIndex * gatherTokenStride_;
}

template <RoceCombineTypeClass>
__aicore__ inline GM_ADDR MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::GetGatherTokenAddr(uint32_t mapIndex)
{
    const uint32_t token = GetGatherTokenId(mapIndex);
    const uint64_t firstSlot = (static_cast<uint64_t>(gatherServerId_) * maxBs_ + token) * commSlotNum_;
    return epWindowGM_ + firstSlot * scatterTokenStrideBytes_;
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::AccumulateGatherInput(uint32_t bufferIndex,
                                                                                              bool firstInput)
{
    if constexpr (QuantMode == UNQUANT) {
        if (firstInput) {
            AccumulateReceiveInput<true, true>(bufferIndex);
            return;
        }
    }
    AccumulateReceiveInput<true>(bufferIndex);
}

template <RoceCombineTypeClass>
template <bool Initialize>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::AccumulateReadyPair(uint32_t first,
                                                                                            uint32_t second)
{
    WaitFlag<HardEvent::MTE2_V>(first + READ_SLOT_EVENT_BASE);
    WaitFlag<HardEvent::MTE2_V>(second + READ_SLOT_EVENT_BASE);
    __ubuf__ ExpandXType* storage = (__ubuf__ ExpandXType*)receiveInputBuf_.GetPhyAddr();
    __ubuf__ ExpandXType* left = storage + first * (receiveInputStrideBytes_ / sizeof(ExpandXType));
    __ubuf__ ExpandXType* right = storage + second * (receiveInputStrideBytes_ / sizeof(ExpandXType));
    __ubuf__ float* weights = (__ubuf__ float*)receiveInputBuf_.GetPhyAddr();
    __ubuf__ float* leftWeight =
        weights + (first * receiveInputStrideBytes_ + scatterWeightOffsetBytes_) / sizeof(float);
    __ubuf__ float* rightWeight =
        weights + (second * receiveInputStrideBytes_ + scatterWeightOffsetBytes_) / sizeof(float);
    __ubuf__ float* sum = (__ubuf__ float*)receiveSum_.GetPhyAddr();
    const uint32_t lanes = GetVecLen() / sizeof(float);
    const uint16_t repeats = static_cast<uint16_t>(Ceil(axisH_, lanes));
    uint32_t remaining = axisH_;
    __VEC_SCOPE__
    {
        Reg::RegTensor<float> w0, w1, v0, v1, acc;
        Reg::RegTensor<ExpandXType> input0, input1;
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(w0, leftWeight);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(w1, rightWeight);
        for (uint16_t repeat = 0U; repeat < repeats; ++repeat) {
            const uint32_t offset = repeat * lanes;
            Reg::MaskReg mask = Reg::UpdateMask<float>(remaining);
            Reg::LoadAlign<ExpandXType, Reg::LoadDist::DIST_UNPACK_B16>(input0, left + offset);
            Reg::LoadAlign<ExpandXType, Reg::LoadDist::DIST_UNPACK_B16>(input1, right + offset);
            Reg::Cast<float, ExpandXType, RECEIVE_WIDEN_CAST>(v0, input0, mask);
            Reg::Cast<float, ExpandXType, RECEIVE_WIDEN_CAST>(v1, input1, mask);
            Reg::Mul(v0, v0, w0, mask);
            Reg::Mul(v1, v1, w1, mask);
            if constexpr (Initialize) {
                Reg::Adds(acc, v0, 0.0f, mask);
            } else {
                Reg::LoadAlign(acc, sum + offset);
                Reg::Add(acc, acc, v0, mask);
            }
            Reg::Add(acc, acc, v1, mask);
            Reg::StoreAlign(sum + offset, acc, mask);
        }
    }
    SetFlag<HardEvent::V_MTE2>(first + READ_SLOT_EVENT_BASE);
    SetFlag<HardEvent::V_MTE2>(second + READ_SLOT_EVENT_BASE);
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::ConsumeGatherInputs(uint32_t& consumed,
                                                                                            bool& firstInput, bool pair)
{
    const uint32_t slot = (receiveInputSlot_ + consumed++) % receiveInputBufferNum_;
    if constexpr (QuantMode == UNQUANT && sizeof(ExpandXType) == 2U) {
        if (pair) {
            const uint32_t next = (receiveInputSlot_ + consumed++) % receiveInputBufferNum_;
            if (firstInput) {
                AccumulateReadyPair<true>(slot, next);
            } else {
                AccumulateReadyPair<false>(slot, next);
            }
            firstInput = false;
            return;
        }
    }
    AccumulateGatherInput(slot, firstInput);
    firstInput = false;
}

template <RoceCombineTypeClass>
__aicore__ inline uint64_t MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::GetGatherPartialOffset(uint32_t mapIndex)
{
    const uint64_t slot = static_cast<uint64_t>(gatherServerId_) * maxBs_ + GetGatherTokenId(mapIndex);
    return slot * (receiveFloatBytes_ / sizeof(float));
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::PrepareGatherPartial(uint32_t mapIndex,
                                                                                             bool resume)
{
    if (gatherPartialsResident_) {
        // Each map entry keeps a dedicated FP32 tile. Only V reads or writes it.
        receiveSum_ = receiveSumBuf_[mapIndex * receiveFloatBytes_ / sizeof(float)];
        return;
    }
    const TEventID partialEvent = GATHER_PARTIAL_EVENT_BASE + gatherSumBufferIndex_;
    WaitFlag<HardEvent::MTE3_V>(partialEvent);
    WaitFlag<HardEvent::MTE3_MTE2>(partialEvent);
    receiveSum_ = receiveSumBuf_[gatherSumBufferIndex_ * receiveFloatBytes_ / sizeof(float)];
    if (resume) {
        DispatchSync<HardEvent::MTE3_MTE2, true>(EVENT_ID0);
        const uint32_t partialBytes = axisH_ * sizeof(float);
        DataCopyPad(receiveSum_, gatherPartialsGM_[GetGatherPartialOffset(mapIndex)],
                    DataCopyExtParams{1U, partialBytes, 0U, 0U, 0U}, DataCopyPadExtParams<float>{false, 0U, 0U, 0.0f});
    } else if constexpr (QuantMode > UNQUANT) {
        Duplicate(receiveSum_, 0.0f, receiveFloatBytes_ / sizeof(float));
    }
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::SaveGatherPartial(uint32_t mapIndex)
{
    const TEventID partialEvent = GATHER_PARTIAL_EVENT_BASE + gatherSumBufferIndex_;
    SetFlag<HardEvent::V_MTE3>(partialEvent);
    WaitFlag<HardEvent::V_MTE3>(partialEvent);
    const uint32_t partialBytes = axisH_ * sizeof(float);
    DataCopyPad(gatherPartialsGM_[GetGatherPartialOffset(mapIndex)], receiveSum_,
                DataCopyExtParams{1U, partialBytes, 0U, 0U, 0U});
}

template <RoceCombineTypeClass>
__aicore__ inline bool MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::AccumulateReadyGatherToken(uint32_t mapIndex,
                                                                                                   uint32_t& packetSlot,
                                                                                                   uint32_t readyMask)
{
    LocalTensor<uint32_t> waitMasks = gatherWaitMasksBuf_;
    uint32_t remaining = waitMasks.GetValue(mapIndex);
    bool firstInput = remaining == gatherExpectedMasksBuf_.GetValue(mapIndex);
    GM_ADDR tokenAddress = GetGatherTokenAddr(mapIndex);
    uint32_t issuedCount = 0U;
    uint32_t consumedCount = 0U;
    const uint32_t lanes = GetVecLen() / sizeof(float);
    const bool pair = QuantMode == UNQUANT && sizeof(ExpandXType) == 2U && hasExpertScales_ &&
                      receiveInputBufferNum_ >= 2U &&
                      Ceil(axisH_, lanes) * lanes * sizeof(ExpandXType) <= receiveInputStrideBytes_;
    const uint32_t issueDepth = AscendC::Std::min(receiveInputBufferNum_, pair ? 3U : 2U);
    while (remaining != 0U) {
        const uint32_t topk = static_cast<uint32_t>(ScalarGetSFFValue<1>(static_cast<uint64_t>(remaining)));
        GM_ADDR input = tokenAddress + static_cast<uint64_t>(topk) * scatterTokenStrideBytes_;
        if ((readyMask & (1U << topk)) == 0U) {
            break;
        }
        if (issuedCount == 0U) {
            PrepareGatherPartial(mapIndex, !firstInput);
        }
        CopyReceiveInput<true>(input, (receiveInputSlot_ + issuedCount) % receiveInputBufferNum_);
        ++issuedCount;
        if (issuedCount - consumedCount >= issueDepth) {
            ConsumeGatherInputs(consumedCount, firstInput, pair);
        }
        remaining &= remaining - 1U;
    }
    FlushGatherReady();
    if (issuedCount == 0U) {
        return false;
    }
    while (consumedCount != issuedCount) {
        ConsumeGatherInputs(consumedCount, firstInput, pair && issuedCount - consumedCount >= 2U);
    }
    receiveInputSlot_ = (receiveInputSlot_ + issuedCount) % receiveInputBufferNum_;
    FinishGatherToken(mapIndex, remaining, packetSlot);
    return remaining == 0U;
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::FinishGatherToken(uint32_t mapIndex,
                                                                                          uint32_t remaining,
                                                                                          uint32_t& packetSlot)
{
    LocalTensor<uint32_t> waitMasks = gatherWaitMasksBuf_;
    waitMasks.SetValue(mapIndex, remaining);
    if (remaining == 0U) {
        WriteGatherResult(gatherServerId_, GetGatherTokenId(mapIndex), packetSlot);
        if (++packetSlot == gatherPacketBufferNum_) {
            packetSlot = 0U;
        }
    } else if (!gatherPartialsResident_) {
        SaveGatherPartial(mapIndex);
    }
    if (gatherPartialsResident_) {
        return;
    }
    const TEventID partialEvent = GATHER_PARTIAL_EVENT_BASE + gatherSumBufferIndex_;
    SetFlag<HardEvent::MTE3_V>(partialEvent);
    SetFlag<HardEvent::MTE3_MTE2>(partialEvent);
    gatherSumBufferIndex_ = (gatherSumBufferIndex_ + 1U) % GATHER_SUM_BUFFER_NUM;
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::CastGatherPacket(LocalTensor<float> packet)
{
    constexpr uint32_t dataElements = PAYLOAD_DATA_BYTES / sizeof(ExpandXType);
    constexpr uint32_t packetElements = PAYLOAD_BLOCK_BYTES / sizeof(ExpandXType);
    constexpr uint8_t dstStride = PAYLOAD_BLOCK_BYTES / UB_ALIGN;
    constexpr uint8_t srcStride = dataElements * sizeof(float) / UB_ALIGN;
    const uint32_t blocks = axisH_ / dataElements;
    LocalTensor<ExpandXType> out = packet.template ReinterpretCast<ExpandXType>();
    if (blocks != 0U) {
        for (uint32_t pos = 0U; pos < dataElements; pos += FP32_ELEMENTS_PER_REPEAT) {
            const uint64_t mask = AscendC::Std::min(FP32_ELEMENTS_PER_REPEAT, dataElements - pos);
            Cast(out[pos], receiveSum_[pos], RoundMode::CAST_RINT, mask, static_cast<uint8_t>(blocks),
                 {1, 1, dstStride, srcStride});
        }
    }
    const uint32_t begin = blocks * dataElements;
    if (begin < axisH_) {
        LocalTensor<ExpandXType> tail = receiveResultBuf_.ReinterpretCast<ExpandXType>()[begin];
        Cast(tail, receiveSum_[begin], RoundMode::CAST_RINT, axisH_ - begin);
        LocalTensor<float> src = tail.template ReinterpretCast<float>();
        LocalTensor<float> dst = out[blocks * packetElements].template ReinterpretCast<float>();
        PackPayloadBlocks(dst, src, 1U);
    }
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::WriteGatherResult(uint32_t sourceServer,
                                                                                          uint32_t token,
                                                                                          uint32_t bufferIndex)
{
    const TEventID packetEvent = bufferIndex;
    WaitFlag<HardEvent::MTE3_V>(packetEvent);
    LocalTensor<float> packet =
        gatherPackedBuf_.ReinterpretCast<float>()[bufferIndex * interServerTokenStrideBytes_ / sizeof(float)];
    if constexpr (QuantMode == UNQUANT && sizeof(ExpandXType) == 2U) {
        CastGatherPacket(packet);
    } else {
        LocalTensor<ExpandXType> result = receiveResultBuf_.ReinterpretCast<ExpandXType>();
        Cast(result, receiveSum_, RoundMode::CAST_RINT, axisH_);
        LocalTensor<float> source = result.template ReinterpretCast<float>();
        if constexpr (QuantMode > UNQUANT) {
            LocalTensor<ExpandXType> quantResult = commQuantResultBuf_.ReinterpretCast<ExpandXType>();
            commQuant_.QuantProcess(quantResult, result);
            source = quantResult.template ReinterpretCast<float>();
        }
        PackPayloadBlocks(packet, source, static_cast<uint8_t>(interServerBlockCount_));
    }
    SetFlag<HardEvent::V_MTE3>(packetEvent);
    WaitFlag<HardEvent::V_MTE3>(packetEvent);
    GlobalTensor<float> outputGM;
    const uint64_t slot = static_cast<uint64_t>(sourceServer) * maxBs_ + token;
    outputGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(interServerSendGM_ + slot * interServerTokenStrideBytes_));
    DataCopy(outputGM, packet, interServerTokenStrideBytes_ / sizeof(float));
    pendingReadyToken_ = token;
    hasPendingReady_ = true;
    SetFlag<HardEvent::MTE3_S>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(packetEvent);
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::FlushGatherReady()
{
    if (hasPendingReady_) {
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
        const uint64_t slot = static_cast<uint64_t>(gatherServerId_) * alignedTokenNumPerRank_ + pendingReadyToken_;
        AscendC::WriteGmByPassDCache(localTokenReadyGM_.GetPhyAddr(slot), opSequence_);
        hasPendingReady_ = false;
    }
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::PublishLocalTokenReady(uint32_t serverId,
                                                                                               uint32_t token)
{
    const uint64_t slot = static_cast<uint64_t>(serverId) * alignedTokenNumPerRank_ + token;
    // The scalar notification must follow payload completion on MTE3.
    DispatchSync<HardEvent::MTE3_S, true>();
    AscendC::WriteGmByPassDCache(localTokenReadyGM_.GetPhyAddr(slot), opSequence_);
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::ForwardTokenPacket(uint64_t slotOffsetBytes,
                                                                                           uint32_t bufferIndex,
                                                                                           uint32_t token,
                                                                                           bool tokenReady)
{
    WaitFlag<HardEvent::MTE3_MTE2>(bufferIndex);
    LocalTensor<uint8_t> packet =
        gatherPackedBuf_.ReinterpretCast<uint8_t>()[bufferIndex * interServerTokenStrideBytes_];
    GlobalTensor<uint8_t> input;
    input.SetGlobalBuffer((__gm__ uint8_t*)(epWindowGM_ + slotOffsetBytes));
    DataCopy(packet, input, interServerTokenStrideBytes_);
    SetFlag<HardEvent::MTE2_MTE3>(bufferIndex);
    WaitFlag<HardEvent::MTE2_MTE3>(bufferIndex);
    GlobalTensor<uint8_t> output;
    output.SetGlobalBuffer((__gm__ uint8_t*)(interServerSendGM_ + slotOffsetBytes));
    DataCopy(output, packet, interServerTokenStrideBytes_);
    if (tokenReady) {
        PublishLocalTokenReady(gatherServerId_, token);
    }
    SetFlag<HardEvent::MTE3_MTE2>(bufferIndex);
}

template <RoceCombineTypeClass>
__aicore__ inline bool MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::ForwardReadyTokenRoutes(uint32_t mapIndex,
                                                                                                uint32_t& packetSlot)
{
    LocalTensor<uint32_t> waitMasks = gatherWaitMasksBuf_;
    uint32_t waitMask = waitMasks.GetValue(mapIndex);
    uint32_t scanMask = waitMask;
    const uint32_t token = GetGatherTokenId(mapIndex);
    const uint64_t firstSlot = (static_cast<uint64_t>(gatherServerId_) * maxBs_ + token) * commSlotNum_;
    while (scanMask != 0U) {
        const uint32_t topk = static_cast<uint32_t>(ScalarGetSFFValue<1>(static_cast<uint64_t>(scanMask)));
        scanMask &= ~(1U << topk);
        const uint64_t slotOffsetBytes = (firstSlot + topk) * interServerTokenStrideBytes_;
        if (IsReceiveSlotReady(epWindowGM_ + slotOffsetBytes, scatterBlockCount_)) {
            waitMask &= ~(1U << topk);
            ForwardTokenPacket(slotOffsetBytes, packetSlot, token, waitMask == 0U);
            if (++packetSlot == gatherPacketBufferNum_) {
                packetSlot = 0U;
            }
        }
    }
    waitMasks.SetValue(mapIndex, waitMask);
    return waitMask == 0U;
}

template <RoceCombineTypeClass>
template <bool Final>
__aicore__ inline bool MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::ProcessReadyToken(uint32_t token,
                                                                                          uint32_t readyMask,
                                                                                          uint32_t& resultSlot)
{
    if constexpr (!Final) {
        return AccumulateReadyGatherToken(token, resultSlot, readyMask);
    } else {
        LocalTensor<uint32_t> waits = finalWaitMasksBuf_;
        const uint32_t remaining = waits.GetValue(token) & ~readyMask;
        waits.SetValue(token, remaining);
        if (remaining != 0U) {
            if constexpr (QuantMode == UNQUANT && sizeof(ExpandXType) == 2U) {
                if (enableEarlyFinalLocal_ && !earlyFinalLocalPrepared_ && readyMask != 0U) {
                    const uint32_t localMask = finalLocalMasksBuf_.GetValue(token);
                    if (localMask != 0U && (remaining & localMask) == 0U) {
                        // The one Final token owns the partial buffer until its remote packet arrives.
                        BuildLocalPartial(token, localMask);
                        earlyFinalLocalPrepared_ = true;
                    }
                }
            }
            return false;
        }
        if (!TryWriteFinalBf16Pair(token, resultSlot)) {
            ReduceFinalToken(token);
            WriteFinalOutput(token, resultSlot);
        }
        resultSlot = (resultSlot + 1U) % finalOutputBufferNum_;
        return true;
    }
}

template <RoceCombineTypeClass>
template <bool Final>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::ProcessPrefetchedTokens(
    LocalTensor<uint32_t>& pending, uint32_t pendingCount)
{
    uint32_t resultSlot = 0U;
    while (pendingCount != 0U) {
        uint32_t next = 0U;
        uint32_t remaining = 0U;
        const uint32_t depth = AscendC::Std::min(receiveFlagBufferNum_, pendingCount);
        for (; next < depth; ++next) {
            PrefetchReceiveFlags<Final>(pending.GetValue(next), next);
        }
        for (uint32_t done = 0U; done < pendingCount; ++done) {
            const uint32_t slot = done % depth;
            const uint32_t token = receiveFlagTokens_[slot];
            const uint32_t ready = ConsumeReceiveFlags<Final>(slot);
            if (!ProcessReadyToken<Final>(token, ready, resultSlot)) {
                pending.SetValue(remaining++, token);
            }
            if (next < pendingCount) {
                PrefetchReceiveFlags<Final>(pending.GetValue(next++), slot);
            }
        }
        pendingCount = remaining;
    }
    FinishReceiveFlagPrefetch();
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::GatherReadyTokens(uint32_t pendingCount)
{
    LocalTensor<uint32_t> pendingTokens = gatherPendingTokensBuf_;
    if (enablePreReduce_) {
        ProcessPrefetchedTokens<false>(pendingTokens, pendingCount);
        FlushGatherReady();
        return;
    }
    uint32_t cursor = 0U;
    uint32_t packetSlot = 0U;
    while (pendingCount != 0U) {
        const uint32_t mapIndex = pendingTokens.GetValue(cursor);
        if (ForwardReadyTokenRoutes(mapIndex, packetSlot)) {
            pendingTokens.SetValue(cursor, pendingTokens.GetValue(--pendingCount));
        } else {
            ++cursor;
        }
        if (cursor >= pendingCount) {
            cursor = 0U;
        }
    }
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::InitSenderFlagBuffers(uint32_t& ubOffset)
{
    receiveFlagCompareCount_ = alignedTokenNumPerRank_;
    const uint32_t flagsBytes = receiveFlagCompareCount_ * sizeof(uint64_t);
    receiveFlagsBuf_ = LocalTensor<uint64_t>(TPosition::VECCALC, ubOffset, flagsBytes / sizeof(uint64_t));
    ubOffset += flagsBytes;
    const uint32_t compareBytes = Align32(receiveFlagCompareCount_ / BITS_PER_BYTE);
    receiveFlagCompareBuf_ = LocalTensor<uint8_t>(TPosition::VECCALC, ubOffset, compareBytes);
    ubOffset += compareBytes;
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::LoadSenderFlags(uint32_t serverId)
{
    SetFlag<HardEvent::V_MTE2>(METADATA_EVENT);
    WaitFlag<HardEvent::V_MTE2>(METADATA_EVENT);
    LocalTensor<uint64_t> flags = receiveFlagsBuf_;
    const uint64_t offset = static_cast<uint64_t>(serverId) * receiveFlagCompareCount_;
    DataCopy(flags, localTokenReadyGM_[offset], receiveFlagCompareCount_);
    SetFlag<HardEvent::MTE2_V>(METADATA_EVENT);
    WaitFlag<HardEvent::MTE2_V>(METADATA_EVENT);
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::CompareSenderFlags()
{
    DispatchSync<HardEvent::S_V, true>();
    LocalTensor<uint64_t> flags = receiveFlagsBuf_;
    Compares(receiveFlagCompareBuf_, flags, opSequence_, CMPMODE::EQ, receiveFlagCompareCount_);
    DispatchSync<HardEvent::V_S, true>();
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::InitSenderPendingBitmap(uint32_t pendingCount,
                                                                                                bool splitTokens)
{
    LocalTensor<uint64_t> pendingBitmap = gatherExpectedMasksBuf_.ReinterpretCast<uint64_t>();
    const uint32_t wordCount = Ceil(maxBs_, SENDER_TOKENS_PER_WORD);
    for (uint32_t word = 0U; word < wordCount; ++word) {
        pendingBitmap.SetValue(word, enablePreReduce_ ? ~uint64_t{0} : 0UL);
    }
    if (enablePreReduce_) {
        senderTokenCount_ = pendingCount;
        senderSplitGroupEnds_ = 0U;
        senderFirstPairCount_ = 0U;
        const uint32_t maxTokensPerGroup = AscendC::Std::max(1U, pendingCount / SENDER_GROUP_COUNT_MIN);
        const uint32_t groupCount = Ceil(pendingCount, maxTokensPerGroup);
        // Limit how many valid tokens must become ready before the first inter-server write.
        senderTokensPerGroup_ = AscendC::Std::min(SENDER_MAX_GROUP_TOKENS, Ceil(pendingCount, groupCount));
        if constexpr (AscendC::Std::is_same<ExpandXType, bfloat16_t>::value) {
            if (splitTokens && (pendingCount == 15U || pendingCount == 16U)) {
                InitSenderFirstPairs(pendingCount);
            }
        }
        return;
    }
    LocalTensor<uint32_t> pendingTokens = gatherPendingTokensBuf_;
    for (uint32_t index = 0U; index < pendingCount; ++index) {
        const uint32_t token = pendingTokens.GetValue(index);
        const uint32_t word = token / SENDER_TOKENS_PER_WORD;
        const uint64_t bit = uint64_t{1} << (token % SENDER_TOKENS_PER_WORD);
        pendingBitmap.SetValue(word, pendingBitmap.GetValue(word) | bit);
    }
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::InitSenderFirstPairs(uint32_t pendingCount)
{
    // The short group can occupy any position. The others partition the remaining valid IDs.
    const uint8_t bounds15[3][3] = {{2U, 8U, 15U}, {6U, 8U, 15U}, {6U, 13U, 15U}};
    const uint8_t bounds16[4][4] = {{2U, 6U, 11U, 16U}, {4U, 6U, 11U, 16U}, {4U, 9U, 11U, 16U}, {4U, 9U, 14U, 16U}};
    const uint32_t groups = pendingCount == 16U ? 4U : 3U;
    LocalTensor<uint32_t> tokens = gatherPendingTokensBuf_;
    const bool sparse = tokens.GetValue(pendingCount - 1U) - tokens.GetValue(0U) + 1U != pendingCount;
    uint32_t oldBoundaryGaps = 0U;
    if (sparse) {
        for (uint32_t group = 1U; group < groups; ++group) {
            const uint32_t oldEnd = group * senderTokensPerGroup_;
            oldBoundaryGaps += tokens.GetValue(oldEnd) - tokens.GetValue(oldEnd - 1U);
        }
    }
    for (uint32_t pair = 0U; pair < groups; ++pair) {
        uint32_t boundaryGaps = 0U;
        uint32_t bounds = 0U;
        for (uint32_t group = 0U; group < groups; ++group) {
            const uint32_t end = groups == 4U ? bounds16[pair][group] : bounds15[pair][group];
            bounds |= end << (group * BITS_PER_BYTE);
            if (sparse && group + 1U < groups) {
                boundaryGaps += tokens.GetValue(end) - tokens.GetValue(end - 1U);
            }
        }
        if (boundaryGaps < oldBoundaryGaps) {
            continue;
        }
        const uint32_t pairEnd = (bounds >> (pair * BITS_PER_BYTE)) & 0xFFU;
        // Both masks use physical IDs. No candidate increases transport bytes when IDs are sparse.
        senderFirstPairMasks_[senderFirstPairCount_] =
            (1U << tokens.GetValue(pairEnd - 2U)) | (1U << tokens.GetValue(pairEnd - 1U));
        senderFirstPairBounds_[senderFirstPairCount_++] = bounds;
    }
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::WriteSenderPacket(
    BatchHandle<ChannelHandle>& batch, GM_ADDR destination, GM_ADDR source, bool lastPacket)
{
    if (lastPacket) {
        hcomm_.WriteNbi<SENDER_LAST_WRITE_CFG>(batch, destination, source, interServerTokenStrideBytes_);
    } else {
        hcomm_.WriteNbi<SENDER_WRITE_CFG>(batch, destination, source, interServerTokenStrideBytes_);
    }
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::SendTokenRoutes(
    BatchHandle<ChannelHandle>& batch, GM_ADDR remoteReceive, uint32_t serverId, uint32_t token, uint32_t& batchCount,
    uint32_t remainingTokens)
{
    LocalTensor<uint32_t> waitMasks = gatherWaitMasksBuf_;
    uint32_t remainingMask = waitMasks.GetValue(token);
    uint32_t scanMask = remainingMask;
    while (scanMask != 0U) {
        const uint32_t slot = static_cast<uint32_t>(ScalarGetSFFValue<1>(static_cast<uint64_t>(scanMask)));
        scanMask &= scanMask - 1U;
        uint64_t sendSlot = static_cast<uint64_t>(serverId) * maxBs_ + token;
        if (!enablePreReduce_) {
            sendSlot = sendSlot * commSlotNum_ + slot;
        }
        GM_ADDR source = interServerSendGM_ + sendSlot * interServerTokenStrideBytes_;
        const uint64_t receiveSlot = static_cast<uint64_t>(token) * commSlotNum_ + slot;
        remainingMask &= ~(1U << slot);
        GM_ADDR destination = remoteReceive + receiveSlot * interServerTokenStrideBytes_;
        // Readiness can reorder tokens and routes: signal the last actual Write, not token BS-1.
        WriteSenderPacket(batch, destination, source, remainingTokens == 1U && remainingMask == 0U);
        if (++batchCount == roceBatchCapacity_) {
            hcomm_.BatchCommit(batch);
            batchCount = 0U;
        }
    }
}

template <RoceCombineTypeClass>
__aicore__ inline uint32_t MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::SendReadySnapshot(
    BatchHandle<ChannelHandle>& batch, GM_ADDR remoteReceive, uint32_t serverId, uint32_t pendingCount)
{
    LocalTensor<uint64_t> pendingBitmap = gatherExpectedMasksBuf_.ReinterpretCast<uint64_t>();
    LocalTensor<uint64_t> readyBitmap = receiveFlagCompareBuf_.ReinterpretCast<uint64_t>();
    uint32_t batchCount = 0U;
    const uint32_t wordCount = Ceil(maxBs_, SENDER_TOKENS_PER_WORD);
    for (uint32_t word = 0U; word < wordCount && pendingCount != 0U; ++word) {
        uint64_t remaining = pendingBitmap.GetValue(word);
        if (remaining == 0UL) {
            continue;
        }
        uint64_t ready = readyBitmap.GetValue(word) & remaining;
        if (ready == 0UL) {
            continue;
        }
        while (ready != 0UL) {
            const uint32_t bit = static_cast<uint32_t>(ScalarGetSFFValue<1>(ready));
            const uint32_t token = word * SENDER_TOKENS_PER_WORD + bit;
            SendTokenRoutes(batch, remoteReceive, serverId, token, batchCount, pendingCount);
            --pendingCount;
            remaining &= ~(uint64_t{1} << bit);
            ready &= ready - 1UL;
        }
        pendingBitmap.SetValue(word, remaining);
    }
    if (batchCount != 0U) {
        hcomm_.BatchCommit(batch);
    }
    return pendingCount;
}

template <RoceCombineTypeClass>
__aicore__ inline bool MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::IsSenderGroupReady(uint32_t begin,
                                                                                           uint32_t count,
                                                                                           bool waitForLastToken)
{
    LocalTensor<uint32_t> tokens = gatherPendingTokensBuf_;
    LocalTensor<uint64_t> ready = receiveFlagCompareBuf_.ReinterpretCast<uint64_t>();
    LocalTensor<uint64_t> valid = gatherWaitMasksBuf_.ReinterpretCast<uint64_t>();
    const uint32_t end = tokens.GetValue(begin + count - 1U) + 1U;
    uint32_t missingToken = maxBs_;
    for (uint32_t token = tokens.GetValue(begin); token < end;) {
        const uint32_t word = token / SENDER_TOKENS_PER_WORD;
        const uint32_t offset = token % SENDER_TOKENS_PER_WORD;
        const uint32_t width = AscendC::Std::min(SENDER_TOKENS_PER_WORD - offset, end - token);
        const uint64_t range = (~uint64_t{0} >> (SENDER_TOKENS_PER_WORD - width)) << offset;
        const uint64_t missing = range & valid.GetValue(word) & ~ready.GetValue(word);
        if (missing != 0U) {
            if (!waitForLastToken || missingToken != maxBs_ || (missing & (missing - 1U)) != 0U) {
                return false;
            }
            missingToken = word * SENDER_TOKENS_PER_WORD + static_cast<uint32_t>(ScalarGetSFFValue<1>(missing));
        }
        token += width;
    }
    if (missingToken != maxBs_) {
        // A separate Gather core publishes this epoch after its payload write completes.
        const uint64_t flag = static_cast<uint64_t>(gatherServerId_) * alignedTokenNumPerRank_ + missingToken;
        auto* word = localTokenReadyGM_.GetPhyAddr(flag);
        while (AscendC::ReadGmBypassDCache(word) != opSequence_) {
        }
    }
    return true;
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::WriteSenderGroup(
    BatchHandle<ChannelHandle>& batch, GM_ADDR remoteReceive, uint32_t serverId, uint32_t begin, uint32_t count,
    bool lastGroup)
{
    LocalTensor<uint32_t> tokens = gatherPendingTokensBuf_;
    const uint32_t firstToken = tokens.GetValue(begin);
    const uint32_t lastToken = tokens.GetValue(begin + count - 1U);
    const uint32_t span = lastToken - firstToken + 1U;
    const uint32_t local = epRankId_ / rankSizePerServer_;
    const uint64_t offset = static_cast<uint64_t>(firstToken) * interServerTokenStrideBytes_;
    GM_ADDR source = GetInterServerPlane(interServerSendGM_, serverId) + offset;
    GM_ADDR destination = GetInterServerPlane(remoteReceive, local) + offset;
    const uint32_t length = span * interServerTokenStrideBytes_;
    // Both windows retain token IDs. Final waits for each active token's complete epoch flags.
    if (lastGroup) {
        hcomm_.WriteNbi<SENDER_LAST_WRITE_CFG>(batch, destination, source, length);
    } else {
        hcomm_.WriteNbi<SENDER_WRITE_CFG>(batch, destination, source, length);
    }
}

template <RoceCombineTypeClass>
__aicore__ inline uint32_t MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::SendReadyGroups(
    BatchHandle<ChannelHandle>& batch, GM_ADDR remoteReceive, uint32_t serverId, uint32_t pendingCount)
{
    LocalTensor<uint64_t> pending = gatherExpectedMasksBuf_.ReinterpretCast<uint64_t>();
    const uint32_t groupCount = Ceil(senderTokenCount_, senderTokensPerGroup_);
    if (pendingCount == senderTokenCount_ && senderFirstPairCount_ != 0U) {
        const uint32_t ready = receiveFlagCompareBuf_.ReinterpretCast<uint32_t>().GetValue(0U);
        for (uint32_t pair = 0U; pair < senderFirstPairCount_; ++pair) {
            const uint32_t mask = senderFirstPairMasks_[pair];
            if ((ready & mask) == mask) {
                senderSplitGroupEnds_ = senderFirstPairBounds_[pair];
                break;
            }
        }
        // If no pair is ready, this snapshot can still launch a legacy group.
        // After either path writes, its cursor boundaries remain fixed for the rest of the QP.
    }
    uint32_t batchCount = 0U;
    for (uint32_t group = 0U; group < groupCount; ++group) {
        const uint32_t word = group / SENDER_TOKENS_PER_WORD;
        const uint64_t bit = uint64_t{1} << (group % SENDER_TOKENS_PER_WORD);
        const uint64_t remaining = pending.GetValue(word);
        if ((remaining & bit) == 0U) {
            continue;
        }
        uint32_t begin = group * senderTokensPerGroup_;
        uint32_t end = AscendC::Std::min(begin + senderTokensPerGroup_, senderTokenCount_);
        if (senderSplitGroupEnds_ != 0U) {
            const uint32_t shift = group * BITS_PER_BYTE;
            begin = group == 0U ? 0U : (senderSplitGroupEnds_ >> (shift - BITS_PER_BYTE)) & 0xFFU;
            end = (senderSplitGroupEnds_ >> shift) & 0xFFU;
        }
        const uint32_t count = end - begin;
        const bool lastGroup = pendingCount == count;
        if (!IsSenderGroupReady(begin, count, lastGroup && batchCount == 0U)) {
            continue;
        }
        WriteSenderGroup(batch, remoteReceive, serverId, begin, count, lastGroup);
        ++batchCount;
        if (batchCount == roceBatchCapacity_) {
            hcomm_.BatchCommit(batch);
            batchCount = 0U;
        }
        pendingCount -= count;
        pending.SetValue(word, remaining & ~bit);
    }
    if (batchCount != 0U) {
        hcomm_.BatchCommit(batch);
    }
    return pendingCount;
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::SendReadyTokens(
    BatchHandle<ChannelHandle>& batch, GM_ADDR remoteReceive, uint32_t serverId, uint32_t pendingCount)
{
    while (pendingCount != 0U) {
        LoadSenderFlags(serverId);
        CompareSenderFlags();
        pendingCount = enablePreReduce_ ? SendReadyGroups(batch, remoteReceive, serverId, pendingCount) :
                                          SendReadySnapshot(batch, remoteReceive, serverId, pendingCount);
    }
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::ScatterTokenToServer(uint32_t serverId,
                                                                                             uint32_t channelIndex,
                                                                                             bool splitTokens)
{
    const uint32_t localServer = epRankId_ / rankSizePerServer_;
    if (serverId == localServer) {
        return;
    }
    const uint32_t tokenCount = GetSourceTokenCount(serverId);
    if (tokenCount == 0U) {
        return;
    }
    uint32_t ubOffset = 0U;
    InitSenderFlagBuffers(ubOffset);
    gatherServerId_ = serverId;
    gatherTokenStart_ = 0U;
    gatherTokenStride_ = 1U;
    // The Sender reuses its mask buffer for pending bits indexed over the full maxBs_ range.
    const uint32_t pendingBitmapWords = Ceil(maxBs_, SENDER_TOKENS_PER_WORD);
    const uint32_t pendingBitmapBytes = Ceil(pendingBitmapWords * sizeof(uint64_t), UB_ALIGN) * UB_ALIGN;
    uint32_t pendingCount = BuildGatherReceivePlan(tokenCount, ubOffset, pendingBitmapBytes);
    if (splitTokens) {
        // The ready plan holds sorted physical token IDs. Split positions, preserving sparse IDs.
        uint32_t low = 0U;
        uint32_t high = pendingCount;
        while (low < high) {
            const uint32_t middle = low + (high - low) / 2U;
            if (gatherPendingTokensBuf_.GetValue(middle) < maxBs_ / 2U) {
                low = middle + 1U;
            } else {
                high = middle;
            }
        }
        if (channelIndex == 0U) {
            pendingCount = low;
        } else {
            pendingCount -= low;
            gatherPendingTokensBuf_ = gatherPendingTokensBuf_[low];
        }
    }
    if (pendingCount != 0U) {
        InitSenderPendingBitmap(pendingCount, splitTokens);
        roceBatchCapacity_ = splitTokens ? 8U : maxBs_;
        LocalTensor<uint8_t> hcommScratch(TPosition::VECCALC, ubOffset, ROCE_HCOMM_UB_BYTES);
        ubOffset += ROCE_HCOMM_UB_BYTES;
        const uint32_t batchBytes = (roceBatchCapacity_ + 1U) * ROCE_WQEBB_BYTES;
        LocalTensor<uint8_t> storage(TPosition::VECCALC, ubOffset, batchBytes);
        hcomm_.Init(hcommScratch, ROCE_HCOMM_UB_BYTES);
        const uint32_t padding =
            (ROCE_WQEBB_BYTES - reinterpret_cast<uintptr_t>(storage.GetPhyAddr()) % ROCE_WQEBB_BYTES) %
            ROCE_WQEBB_BYTES;
        GM_ADDR remoteReceive = reinterpret_cast<GM_ADDR>(mc2Context_->roceHcclBuffer_[serverId]) +
                                static_cast<uint64_t>(dataState_) * (mc2Context_->roceBufferSize / WINDOW_BANK_NUM) +
                                roceCombineOffset_ + interServerSendBytes_;
        const uint32_t peer = serverId > localServer ? serverId - 1U : serverId;
        const ChannelHandle channel = mc2Context_->hcommHandle_[peer * ROCE_CHANNEL_PER_SERVER + channelIndex];
        BatchHandle<ChannelHandle> batch = hcomm_.MakeBatchHandle(
            channel, storage[padding], roceBatchCapacity_ * ROCE_WQEBB_BYTES, remoteReceive, interServerSendGM_);
        SendReadyTokens(batch, remoteReceive, serverId, pendingCount);
    }
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::ScatterTokensToRemote()
{
    const uint32_t senderId = aivId_ - (aivNum_ - interServerSendAivNum_);
    if (enablePreReduce_ && QuantMode == UNQUANT && axisBS_ == 32U && maxBs_ == 32U && axisH_ == 3584U &&
        epWorldSize_ == 32U && serverNum_ == 2U && interServerSendAivNum_ == 2U && ROCE_CHANNEL_PER_SERVER >= 2U) {
        const uint32_t peer = (epRankId_ / rankSizePerServer_) ^ 1U;
        ScatterTokenToServer(peer, senderId, true);
        return;
    }
    for (uint32_t server = senderId; server < serverNum_; server += interServerSendAivNum_) {
        ScatterTokenToServer(server);
    }
}

template <RoceCombineTypeClass>
__aicore__ inline typename MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::TokenCoreAssignment
MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::GetTokenCoreAssignment(uint32_t core, uint32_t cores, uint32_t groups)
{
    if (cores < groups) {
        return {core, cores, 0U, 1U};
    }
    const uint32_t coresPerGroup = cores / groups;
    const uint32_t extraGroups = cores % groups;
    const uint32_t extraCores = extraGroups * (coresPerGroup + 1U);
    if (core < extraCores) {
        return {core / (coresPerGroup + 1U), groups, core % (coresPerGroup + 1U), coresPerGroup + 1U};
    }
    const uint32_t remainingId = core - extraCores;
    return {extraGroups + remainingId / coresPerGroup, groups, remainingId % coresPerGroup, coresPerGroup};
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::GatherServerTokens(uint32_t serverId)
{
    const uint32_t tokenCount = GetSourceTokenCount(serverId);
    if (gatherTokenStart_ >= tokenCount) {
        return;
    }
    gatherServerId_ = serverId;
    const uint32_t mapCount = Ceil(tokenCount - gatherTokenStart_, gatherTokenStride_);
    gatherServerTokenCount_ = tokenCount;
    uint32_t ubOffset = 0U;
    InitGatherBuffers(mapCount, ubOffset);
    const uint32_t pendingCount = BuildGatherReceivePlan(mapCount, ubOffset);
    GatherReadyTokens(pendingCount);
    for (uint32_t bufferIndex = 0U; bufferIndex < gatherPacketBufferNum_; ++bufferIndex) {
        if (enablePreReduce_) {
            WaitFlag<HardEvent::MTE3_V>(bufferIndex);
        } else {
            WaitFlag<HardEvent::MTE3_MTE2>(bufferIndex);
        }
    }
    if (enablePreReduce_) {
        for (uint32_t bufferIndex = 0U; bufferIndex < receiveInputBufferNum_; ++bufferIndex) {
            WaitFlag<HardEvent::V_MTE2>(bufferIndex + READ_SLOT_EVENT_BASE);
        }
        if (!gatherPartialsResident_) {
            for (uint32_t bufferIndex = 0U; bufferIndex < GATHER_SUM_BUFFER_NUM; ++bufferIndex) {
                const TEventID partialEvent = GATHER_PARTIAL_EVENT_BASE + bufferIndex;
                WaitFlag<HardEvent::MTE3_V>(partialEvent);
                WaitFlag<HardEvent::MTE3_MTE2>(partialEvent);
            }
        }
        DispatchSync<HardEvent::V_S, true>();
    }
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::GatherTokenFromLocal()
{
    InitInterServerLayout();
    if (aivId_ >= aivNum_ - interServerSendAivNum_) {
        ScatterTokensToRemote();
        return;
    }
    if (serverNum_ == 1U) {
        return;
    }
    const uint32_t localServer = epRankId_ / rankSizePerServer_;
    const uint32_t remoteServers = serverNum_ - 1U;
    const TokenCoreAssignment assignment = GetTokenCoreAssignment(aivId_ - sendAivNum_, gatherAivNum_, remoteServers);
    if (assignment.lane >= maxBs_) {
        return;
    }
    gatherTokenStart_ = assignment.lane;
    gatherTokenStride_ = assignment.laneCount;
    for (uint32_t peer = assignment.groupStart; peer < remoteServers; peer += assignment.groupStride) {
        GatherServerTokens(peer < localServer ? peer : peer + 1U);
    }
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::InitFinalQuantBuffers(uint32_t& ubOffset)
{
    if (enablePreReduce_) {
        if constexpr (QuantMode == UNQUANT) {
            const uint32_t partialBytes = Align32(axisH_ * sizeof(ExpandXType));
            commQuantResultBuf_ = LocalTensor<uint8_t>(TPosition::VECCALC, ubOffset, partialBytes);
            ubOffset += partialBytes;
        } else {
            InitCommQuantBuffers(ubOffset);
            commQuant_.SetDeQuantInitParams(commQuant_.fp16CastTensor_, commQuant_.absFloatTensor_,
                                            commQuant_.scaleDupLocalTensor_, commQuant_.reduceMaxFloatTensor_);
        }
        return;
    }
    if constexpr (QuantMode > UNQUANT) {
        LocalTensor<float> floatWork(TPosition::VECCALC, ubOffset, commQuantFloatBytes_ / sizeof(float));
        ubOffset += commQuantFloatBytes_;
        LocalTensor<half> halfWork = floatWork.ReinterpretCast<half>();
        commQuant_.SetQuantInitParams(floatWork, halfWork, floatWork, floatWork, floatWork);
        LocalTensor<float> scaleValues = floatWork;
        if constexpr (QuantMode == INT8_COMM_QUANT) {
            scaleValues = LocalTensor<float>(TPosition::VECCALC, ubOffset, commQuant_.quantScaleNum_);
            ubOffset += Align32(commQuant_.quantScaleNum_ * sizeof(float));
        }
        commQuant_.SetDeQuantInitParams(halfWork, floatWork, floatWork, scaleValues);
    }
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::InitLocalExpertBuffers(uint32_t tokenCount,
                                                                                               uint32_t& ubOffset)
{
    if (hasLocalExpertCompute_) {
        const uint32_t specialMasksBytes = Ceil(tokenCount * sizeof(uint32_t), UB_ALIGN) * UB_ALIGN;
        finalSpecialMasksBuf_ =
            LocalTensor<uint32_t>(TPosition::VECCALC, ubOffset, specialMasksBytes / sizeof(uint32_t));
        ubOffset += specialMasksBytes;
        oriXFloatBuf_ = LocalTensor<float>(TPosition::VECCALC, ubOffset, receiveFloatBytes_ / sizeof(float));
        ubOffset += receiveFloatBytes_;
    }
    if (constExpertNum_ > 0U) {
        if constexpr (QuantMode == INT8_COMM_QUANT) {
            if (enablePreReduce_) {
                // All communication slots are reduced before constant experts in this mode.
                constMix_ = commQuant_.scaleDupLocalTensor_;
                return;
            }
        }
        constMix_ = LocalTensor<float>(TPosition::VECCALC, ubOffset, receiveFloatBytes_ / sizeof(float));
        ubOffset += receiveFloatBytes_;
    }
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::InitFinalBuffers(uint32_t tokenCount,
                                                                                         uint32_t& ubOffset)
{
    InitFinalQuantBuffers(ubOffset);
    receiveInputBufferNum_ = finalInputBufferNum_;
    InitReceiveBuffers(AscendC::Std::max(scatterBlockCount_, interServerBlockCount_), ubOffset, QuantMode > UNQUANT);
    InitLocalExpertBuffers(tokenCount, ubOffset);
    const uint32_t serverIdsBytes = Ceil(tokenCount * axisK_ * sizeof(int32_t), UB_ALIGN) * UB_ALIGN;
    const uint32_t tokenMasksBytes = Ceil(tokenCount * sizeof(uint32_t), UB_ALIGN) * UB_ALIGN;
    finalOutputStrideBytes_ = Ceil(axisH_ * sizeof(XType), UB_ALIGN) * UB_ALIGN;
    finalServerIdsBuf_ = LocalTensor<int32_t>(TPosition::VECCALC, ubOffset, serverIdsBytes / sizeof(int32_t));
    ubOffset += serverIdsBytes;
    finalExpertIdsBuf_ =
        LocalTensor<ExpandIdxType>(TPosition::VECCALC, ubOffset, serverIdsBytes / sizeof(ExpandIdxType));
    ubOffset += serverIdsBytes;
    finalExpectedMasksBuf_ = LocalTensor<uint32_t>(TPosition::VECCALC, ubOffset, tokenMasksBytes / sizeof(uint32_t));
    ubOffset += tokenMasksBytes;
    if (enablePreReduce_) {
        finalLocalMasksBuf_ = LocalTensor<uint32_t>(TPosition::VECCALC, ubOffset, tokenMasksBytes / sizeof(uint32_t));
        ubOffset += tokenMasksBytes;
    }
    finalWaitMasksBuf_ = LocalTensor<uint32_t>(TPosition::VECCALC, ubOffset, tokenMasksBytes / sizeof(uint32_t));
    ubOffset += tokenMasksBytes;
    finalPendingTokensBuf_ = LocalTensor<uint32_t>(TPosition::VECCALC, ubOffset, tokenMasksBytes / sizeof(uint32_t));
    ubOffset += tokenMasksBytes;
    if (loadFinalExpertScales_) {
        const uint32_t expertScalesBytes = Align32(tokenCount * axisK_ * sizeof(float));
        finalExpertScalesBuf_ = LocalTensor<float>(TPosition::VECCALC, ubOffset, expertScalesBytes / sizeof(float));
        ubOffset += expertScalesBytes;
    }
    const uint32_t outputBytes = finalOutputBufferNum_ * finalOutputStrideBytes_;
    finalOutputBuf_ = LocalTensor<XType>(TPosition::VECCALC, ubOffset, outputBytes / sizeof(XType));
    ubOffset += outputBytes;
    for (uint32_t bufferIndex = 0U; bufferIndex < finalOutputBufferNum_; ++bufferIndex) {
        SetFlag<HardEvent::MTE3_V>(bufferIndex);
    }
    InitReceiveFlagPrefetch(tokenCount, AscendC::Std::max(scatterBlockCount_, interServerBlockCount_), ubOffset);
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::LoadFinalRoutes(
    uint32_t tokenCount, LocalTensor<ExpandIdxType>& experts, LocalTensor<bool>& activeMask)
{
    const uint32_t routeCount = tokenCount * axisK_;
    const uint32_t routeBytes = routeCount * sizeof(ExpandIdxType);
    DataCopyPad(experts, expertIdsGM_[static_cast<uint64_t>(finalTokenBegin_) * axisK_],
                DataCopyExtParams{1U, routeBytes, 0U, 0U, 0U}, DataCopyPadExtParams<ExpandIdxType>{false, 0U, 0U, 0});
    if (loadFinalExpertScales_) {
        DataCopyPad(finalExpertScalesBuf_, expertScalesGM_[static_cast<uint64_t>(finalTokenBegin_) * axisK_],
                    DataCopyExtParams{1U, routeCount * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{false, 0U, 0U, 0.0f});
    }
    if (isTokenMask_ || isExpertMask_) {
        const uint32_t maskCount = isExpertMask_ ? routeCount : tokenCount;
        const uint32_t maskBegin = isExpertMask_ ? finalTokenBegin_ * axisK_ : finalTokenBegin_;
        DataCopyPad(activeMask, xActiveMaskGM_[maskBegin], DataCopyExtParams{1U, maskCount, 0U, 0U, 0U},
                    DataCopyPadExtParams<bool>{false, 0U, 0U, false});
    }
    DispatchSync<HardEvent::MTE2_V, true>();
}

template <RoceCombineTypeClass>
__aicore__ inline uint32_t MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::IncludeFinalReceiveSlot(
    uint32_t token, uint32_t slot, uint32_t server, LocalTensor<int32_t>& lastTokenByServer)
{
    if (!enablePreReduce_ || server == epRankId_ / rankSizePerServer_) {
        return 1U << slot;
    }
    if (lastTokenByServer.GetValue(server) == static_cast<int32_t>(token)) {
        return 0U;
    }
    lastTokenByServer.SetValue(server, static_cast<int32_t>(token));
    return 1U << slot;
}

template <RoceCombineTypeClass>
__aicore__ inline uint32_t MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::BuildTokenReceiveMask(
    uint32_t token, LocalTensor<bool>& activeMask, LocalTensor<int32_t>& lastTokenByServer, bool& needsOutput)
{
    needsOutput = false;
    if (isTokenMask_ && !activeMask.GetValue(token)) {
        return 0U;
    }
    needsOutput = hasSharedExpertX_ || commSlotNum_ > axisK_;
    LocalTensor<ExpandIdxType> experts = finalExpertIdsBuf_;
    LocalTensor<int32_t> serverIds = finalServerIdsBuf_;
    const uint32_t copyBegin = moeExpertNum_ + zeroExpertNum_;
    const uint32_t specialEnd = copyBegin + copyExpertNum_ + constExpertNum_;
    uint32_t expectedMask = 0U;
    uint32_t localMask = 0U;
    uint32_t specialMask = 0U;
    for (uint32_t topk = 0U; topk < axisK_; ++topk) {
        const uint32_t route = token * axisK_ + topk;
        const int32_t expert = experts.GetValue(route);
        if (isExpertMask_ && !activeMask.GetValue(route)) {
            continue;
        }
        if (expert >= 0 && expert < static_cast<int32_t>(moeExpertNum_)) {
            const uint32_t server = serverIds.GetValue(route);
            expectedMask |= IncludeFinalReceiveSlot(token, topk, server, lastTokenByServer);
            if (enablePreReduce_ && server == epRankId_ / rankSizePerServer_) {
                localMask |= 1U << topk;
            }
            needsOutput = true;
        } else if (expert >= static_cast<int32_t>(moeExpertNum_) && expert < static_cast<int32_t>(specialEnd)) {
            needsOutput = true;
            if (expert >= static_cast<int32_t>(copyBegin)) {
                specialMask |= 1U << topk;
            }
        }
    }
    if (hasLocalExpertCompute_) {
        finalSpecialMasksBuf_.SetValue(token, specialMask);
    }
    for (uint32_t slot = axisK_; slot < commSlotNum_; ++slot) {
        const uint32_t server = GetSharedExpertRank(epRankId_, slot - axisK_) / rankSizePerServer_;
        expectedMask |= IncludeFinalReceiveSlot(token, slot, server, lastTokenByServer);
        if (enablePreReduce_ && server == epRankId_ / rankSizePerServer_) {
            localMask |= 1U << slot;
        }
    }
    if (enablePreReduce_) {
        finalLocalMasksBuf_.SetValue(token, localMask);
    }
    return expectedMask;
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::BuildFinalServerIds(uint32_t routeCount,
                                                                                            uint32_t ubOffset)
{
    const uint32_t routeBytes = Align32(routeCount * sizeof(float));
    LocalTensor<float> routeFloat(TPosition::VECCALC, ubOffset, routeBytes / sizeof(float));
    Cast(routeFloat, finalExpertIdsBuf_, RoundMode::CAST_NONE, routeCount);
    // 取整数区间中点，避免浮点商在整除边界向下偏移；host 限制 E * P <= 2048。
    const float routeMidpointOffset = static_cast<float>(sharedExpertRankNum_ * moeExpertPerRankNum_) + 0.5f;
    const float inverseExpertsPerServer = 1.0f / static_cast<float>(moeExpertPerRankNum_ * rankSizePerServer_);
    Adds(routeFloat, routeFloat, routeMidpointOffset, routeCount);
    Muls(routeFloat, routeFloat, inverseExpertsPerServer, routeCount);
    Cast(finalServerIdsBuf_, routeFloat, RoundMode::CAST_FLOOR, routeCount);
    DispatchSync<HardEvent::V_S, true>();
}

template <RoceCombineTypeClass>
__aicore__ inline uint32_t MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::BuildFinalReceivePlan(uint32_t tokenCount,
                                                                                                  uint32_t ubOffset)
{
    const uint32_t routeCount = tokenCount * axisK_;
    const uint32_t maskCount = isExpertMask_ ? routeCount : tokenCount;
    LocalTensor<int32_t> lastTokenByServer;
    if (enablePreReduce_) {
        const uint32_t lastTokenBytes = Align32(serverNum_ * sizeof(int32_t));
        lastTokenByServer = LocalTensor<int32_t>(TPosition::VECCALC, ubOffset, lastTokenBytes / sizeof(int32_t));
        ubOffset += lastTokenBytes;
        Duplicate(lastTokenByServer, -1, serverNum_);
    }
    LocalTensor<bool> activeMask;
    if (isTokenMask_ || isExpertMask_) {
        const uint32_t activeMaskBytes = Align32(maskCount * sizeof(bool));
        activeMask = LocalTensor<bool>(TPosition::VECCALC, ubOffset, activeMaskBytes);
        ubOffset += activeMaskBytes;
    }
    LocalTensor<ExpandIdxType> experts = finalExpertIdsBuf_;
    LoadFinalRoutes(tokenCount, experts, activeMask);
    BuildFinalServerIds(routeCount, ubOffset);
    LocalTensor<uint32_t> expectedMasks = finalExpectedMasksBuf_;
    LocalTensor<uint32_t> waitMasks = finalWaitMasksBuf_;
    LocalTensor<uint32_t> pendingTokens = finalPendingTokensBuf_;
    uint32_t pendingCount = 0U;
    for (uint32_t token = 0U; token < tokenCount; ++token) {
        bool needsOutput = false;
        const uint32_t expectedMask = BuildTokenReceiveMask(token, activeMask, lastTokenByServer, needsOutput);
        expectedMasks.SetValue(token, expectedMask);
        waitMasks.SetValue(token, expectedMask);
        if (needsOutput) {
            pendingTokens.SetValue(pendingCount++, token);
        }
    }
    return pendingCount;
}

template <RoceCombineTypeClass>
__aicore__ inline uint32_t MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::GetFinalComputeServer(uint32_t token,
                                                                                                  uint32_t topk)
{
    return topk < axisK_ ? finalServerIdsBuf_.GetValue(token * axisK_ + topk) :
                           GetSharedExpertRank(epRankId_, topk - axisK_) / rankSizePerServer_;
}

template <RoceCombineTypeClass>
__aicore__ inline GM_ADDR MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::GetFinalReceiveAddr(uint32_t token,
                                                                                               uint32_t topk)
{
    return GetInterServerReceiveAddr(GetFinalComputeServer(token, topk), finalTokenBegin_ + token, topk);
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::BuildLocalPartial(uint32_t token,
                                                                                          uint32_t localMask)
{
    if constexpr (QuantMode > UNQUANT) {
        Duplicate(receiveSumBuf_, 0.0f, receiveFloatBytes_ / sizeof(float));
    }
    uint32_t issuedCount = 0U;
    uint32_t consumedCount = 0U;
    while (localMask != 0U) {
        const uint32_t topk = static_cast<uint32_t>(ScalarGetSFFValue<1>(static_cast<uint64_t>(localMask)));
        localMask &= ~(1U << topk);
        CopyReceiveInput<true>(GetFinalReceiveAddr(token, topk),
                               (receiveInputSlot_ + issuedCount) % receiveInputBufferNum_);
        ++issuedCount;
        if (receiveInputBufferNum_ == 1U || issuedCount - consumedCount > 1U) {
            AccumulateGatherInput((receiveInputSlot_ + consumedCount) % receiveInputBufferNum_, consumedCount == 0U);
            ++consumedCount;
        }
    }
    while (consumedCount != issuedCount) {
        AccumulateGatherInput((receiveInputSlot_ + consumedCount) % receiveInputBufferNum_, consumedCount == 0U);
        ++consumedCount;
    }
    receiveInputSlot_ = (receiveInputSlot_ + issuedCount) % receiveInputBufferNum_;
    LocalTensor<ExpandXType> partial = commQuantResultBuf_.ReinterpretCast<ExpandXType>();
    if constexpr (QuantMode == UNQUANT) {
        Cast(partial, receiveSumBuf_, RoundMode::CAST_RINT, axisH_);
    } else {
        LocalTensor<ExpandXType> result = receiveResultBuf_.ReinterpretCast<ExpandXType>();
        Cast(result, receiveSumBuf_, RoundMode::CAST_RINT, axisH_);
        commQuant_.QuantProcess(partial, result);
    }
    PipeBarrier<PIPE_V>();
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::AccumulateLocalPartial()
{
    LocalTensor<ExpandXType> partial = commQuantResultBuf_.ReinterpretCast<ExpandXType>();
    LocalTensor<float> sum = receiveSumBuf_;
    if constexpr (QuantMode == UNQUANT) {
        LocalTensor<float> temporary = receiveDequantFloatBuf_;
        Cast(temporary, partial, RoundMode::CAST_NONE, axisH_);
        Add(sum, sum, temporary, axisH_);
    } else {
        LocalTensor<ExpandXType> result = receiveResultBuf_.ReinterpretCast<ExpandXType>();
        const uint32_t quantScaleNum = commQuant_.quantScaleNum_;
        LocalTensor<float> temporary = commQuant_.winTpSendCountFloatTensor_;
        commQuant_.DeQuantProcessWithoutExpertScale(partial, result, temporary, sum);
        commQuant_.axisH_ = axisH_;
        commQuant_.quantScaleNum_ = quantScaleNum;
    }
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::AccumulateFinalReceiveInput(
    uint32_t bufferIndex, bool localPartial, float weight)
{
    if (localPartial) {
        AccumulateLocalPartial();
        return;
    }
    AccumulateReceiveInput<false>(bufferIndex, weight);
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::ReduceFinalReceiveSlots(uint32_t token,
                                                                                                uint32_t remainingMask)
{
    uint32_t issuedCount = 0U;
    uint32_t consumedCount = 0U;
    float pendingWeights[MAX_PIPELINE_BUFFERS];
    bool pendingLocalPartials[MAX_PIPELINE_BUFFERS];
    while (remainingMask != 0U) {
        const uint32_t topk = static_cast<uint32_t>(ScalarGetSFFValue<1>(static_cast<uint64_t>(remainingMask)));
        remainingMask &= ~(1U << topk);
        const bool localPartial =
            enablePreReduce_ && GetFinalComputeServer(token, topk) == epRankId_ / rankSizePerServer_;
        const uint32_t slot = (receiveInputSlot_ + issuedCount) % receiveInputBufferNum_;
        if (!localPartial) {
            CopyReceiveInput<false>(GetFinalReceiveAddr(token, topk), slot);
        }
        pendingLocalPartials[slot] = localPartial;
        pendingWeights[slot] = 1.0f;
        if (!enablePreReduce_ && hasExpertScales_ && topk < axisK_) {
            pendingWeights[slot] = finalExpertScalesBuf_.GetValue(token * axisK_ + topk);
        }
        ++issuedCount;
        if (receiveInputBufferNum_ == 1U || issuedCount - consumedCount > 1U) {
            const uint32_t ready = (receiveInputSlot_ + consumedCount++) % receiveInputBufferNum_;
            AccumulateFinalReceiveInput(ready, pendingLocalPartials[ready], pendingWeights[ready]);
        }
    }
    while (consumedCount != issuedCount) {
        const uint32_t ready = (receiveInputSlot_ + consumedCount++) % receiveInputBufferNum_;
        AccumulateFinalReceiveInput(ready, pendingLocalPartials[ready], pendingWeights[ready]);
    }
    receiveInputSlot_ = (receiveInputSlot_ + issuedCount) % receiveInputBufferNum_;
}

template <RoceCombineTypeClass>
__aicore__ inline LocalTensor<float> MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::GetReceiveFloatScratch()
{
    if constexpr (QuantMode > 0U) {
        return commQuant_.winTpSendCountFloatTensor_;
    } else {
        return receiveDequantFloatBuf_;
    }
}

template <RoceCombineTypeClass>
template <typename InputType>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::LoadFinalVector(GlobalTensor<InputType>& source,
                                                                                        uint64_t row,
                                                                                        LocalTensor<float>& destination)
{
    LocalTensor<InputType> input = receiveResultBuf_.ReinterpretCast<InputType>();
    const uint32_t inputBytes = axisH_ * static_cast<uint32_t>(sizeof(InputType));
    const uint8_t rightPadding =
        static_cast<uint8_t>((Ceil(inputBytes, UB_ALIGN) * UB_ALIGN - inputBytes) / sizeof(InputType));
    SetFlag<HardEvent::V_MTE2>(METADATA_EVENT);
    WaitFlag<HardEvent::V_MTE2>(METADATA_EVENT);
    // Keep the tail zero when this buffer is reused for MX quantization of the next token.
    DataCopyPad(input, source[row * axisH_], DataCopyExtParams{1U, inputBytes, 0U, 0U, 0U},
                DataCopyPadExtParams<InputType>{true, 0U, rightPadding, 0});
    SetFlag<HardEvent::MTE2_V>(METADATA_EVENT);
    WaitFlag<HardEvent::MTE2_V>(METADATA_EVENT);
    Cast(destination, input, RoundMode::CAST_NONE, axisH_);
}

template <RoceCombineTypeClass>
__aicore__ inline float MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::CalConstExpertAlpha(
    GlobalTensor<ExpandXType>& parameters, uint32_t constId)
{
    LocalTensor<float> product = GetReceiveFloatScratch();
    LoadFinalVector(parameters, constId, product);
    Mul(product, product, oriXFloatBuf_, axisH_);
    const uint32_t alignedH = Ceil(axisH_ * sizeof(float), UB_ALIGN) * UB_ALIGN / sizeof(float);
    SumParams params{1U, alignedH, axisH_};
    LocalTensor<float> alpha = constMix_;
    alpha.SetSize(UB_ALIGN / sizeof(float));
    LocalTensor<uint8_t> scratch = constMix_.ReinterpretCast<uint8_t>()[UB_ALIGN];
    scratch.SetSize(receiveFloatBytes_ - UB_ALIGN);
    Sum(alpha, product, scratch, params);
    DispatchSync<HardEvent::V_S, true>();
    return alpha.GetValue(0);
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::ProcessConstantExpert(uint32_t constId,
                                                                                              float weight)
{
    const float alpha1 = CalConstExpertAlpha(constExpertAlpha1GM_, constId);
    const float alpha2 = CalConstExpertAlpha(constExpertAlpha2GM_, constId);
    const float maxAlpha = AscendC::Std::max(alpha1, alpha2);
    LocalTensor<float> probabilities = receiveResultBuf_.ReinterpretCast<float>();
    probabilities.SetValue(0U, alpha1 - maxAlpha);
    probabilities.SetValue(1U, alpha2 - maxAlpha);
    DispatchSync<HardEvent::S_V, true>();
    Exp(probabilities, probabilities, 2U);
    DispatchSync<HardEvent::V_S, true>();
    const float expAlpha1 = probabilities.GetValue(0U);
    const float expAlpha2 = probabilities.GetValue(1U);
    const float alphaSum = expAlpha1 + expAlpha2;
    LocalTensor<float> constant = GetReceiveFloatScratch();
    LoadFinalVector(constExpertVGM_, constId, constant);
    LocalTensor<float> mixture = constMix_;
    Muls(mixture, oriXFloatBuf_, expAlpha1 / alphaSum, axisH_);
    Muls(constant, constant, expAlpha2 / alphaSum, axisH_);
    Add(mixture, mixture, constant, axisH_);
    Muls(mixture, mixture, weight, axisH_);
    Add(receiveSumBuf_, receiveSumBuf_, mixture, axisH_);
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::AddLocalExpertContribution(uint32_t token,
                                                                                                   uint32_t topk)
{
    const uint32_t route = token * axisK_ + topk;
    const uint32_t expert = finalExpertIdsBuf_.GetValue(route);
    const uint32_t constBegin = moeExpertNum_ + zeroExpertNum_ + copyExpertNum_;
    const float weight = hasExpertScales_ ? finalExpertScalesBuf_.GetValue(route) : 1.0f;
    if (expert < constBegin) {
        LocalTensor<float> temporary = GetReceiveFloatScratch();
        Muls(temporary, oriXFloatBuf_, weight, axisH_);
        Add(receiveSumBuf_, receiveSumBuf_, temporary, axisH_);
    } else {
        ProcessConstantExpert(expert - constBegin, weight);
    }
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::ReduceFinalToken(uint32_t token)
{
    uint32_t receiveMask = finalExpectedMasksBuf_.GetValue(token);
    if (enablePreReduce_) {
        const uint32_t localMask = finalLocalMasksBuf_.GetValue(token);
        if (localMask != 0U) {
            if (!earlyFinalLocalPrepared_) {
                BuildLocalPartial(token, localMask);
            }
            receiveMask = (receiveMask & ~localMask) | (localMask & (0U - localMask));
        }
    }
    Duplicate(receiveSumBuf_, 0.0f, receiveFloatBytes_ / sizeof(float));
    if (enablePreReduce_) {
        ReduceFinalReceiveSlots(token, receiveMask);
        receiveMask = 0U;
    }
    uint32_t specialMask = hasLocalExpertCompute_ ? finalSpecialMasksBuf_.GetValue(token) : 0U;
    const uint64_t sourceToken = finalTokenBegin_ + token;
    if (specialMask != 0U) {
        LocalTensor<float> original = oriXFloatBuf_;
        LoadFinalVector(oriXGM_, sourceToken, original);
    }
    while (specialMask != 0U) {
        const uint32_t topk = static_cast<uint32_t>(ScalarGetSFFValue<1>(static_cast<uint64_t>(specialMask)));
        specialMask &= ~(1U << topk);
        // 先完成前序通信槽位的累加，再复用计算缓冲区处理当前特殊专家。
        const uint32_t precedingMask = receiveMask & ((1U << topk) - 1U);
        ReduceFinalReceiveSlots(token, precedingMask);
        receiveMask &= ~precedingMask;
        AddLocalExpertContribution(token, topk);
    }
    ReduceFinalReceiveSlots(token, receiveMask);
    if (hasSharedExpertX_) {
        LocalTensor<float> temporary = GetReceiveFloatScratch();
        LoadFinalVector(sharedExpertXGM_, sourceToken, temporary);
        Add(receiveSumBuf_, receiveSumBuf_, temporary, axisH_);
    }
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::WriteFinalOutput(uint32_t token,
                                                                                         uint32_t bufferIndex)
{
    WaitFlag<HardEvent::MTE3_V>(bufferIndex);
    LocalTensor<XType> output = finalOutputBuf_[bufferIndex * finalOutputStrideBytes_ / sizeof(XType)];
    Cast(output, receiveSumBuf_, RoundMode::CAST_RINT, axisH_);
    SubmitFinalOutput(token, bufferIndex, output);
}

template <RoceCombineTypeClass>
__aicore__ inline bool MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::TryWriteFinalBf16Pair(uint32_t token,
                                                                                              uint32_t outputSlot)
{
    if constexpr (QuantMode == UNQUANT && AscendC::Std::is_same<ExpandXType, bfloat16_t>::value &&
                  AscendC::Std::is_same<XType, bfloat16_t>::value) {
        if (!enableEarlyFinalLocal_ || hasLocalExpertCompute_ || hasSharedExpertX_ || axisH_ != 3584U) {
            return false;
        }
        const uint32_t localMask = finalLocalMasksBuf_.GetValue(token);
        const uint32_t peerMask = finalExpectedMasksBuf_.GetValue(token) & ~localMask;
        if (localMask == 0U || peerMask == 0U || (peerMask & (peerMask - 1U)) != 0U) {
            return false;
        }
        if (!earlyFinalLocalPrepared_) {
            BuildLocalPartial(token, localMask);
        }
        const uint32_t peerTopk = static_cast<uint32_t>(ScalarGetSFFValue<1>(static_cast<uint64_t>(peerMask)));
        const uint32_t inputSlot = receiveInputSlot_;
        CopyReceiveInput<false>(GetFinalReceiveAddr(token, peerTopk), inputSlot);
        LocalTensor<bfloat16_t> peerInput =
            receiveInputBuf_.ReinterpretCast<bfloat16_t>()[inputSlot * receiveInputStrideBytes_ / sizeof(bfloat16_t)];
        const bool localFirst = (localMask & (0U - localMask)) < peerMask;
        WaitFlag<HardEvent::MTE2_V>(inputSlot + READ_SLOT_EVENT_BASE);
        WaitFlag<HardEvent::MTE3_V>(outputSlot);
        LocalTensor<XType> output = finalOutputBuf_[outputSlot * finalOutputStrideBytes_ / sizeof(XType)];
        auto* local = (__ubuf__ bfloat16_t*)commQuantResultBuf_.GetPhyAddr();
        auto* peer = (__ubuf__ bfloat16_t*)peerInput.GetPhyAddr();
        auto* destination = (__ubuf__ bfloat16_t*)output.GetPhyAddr();
        auto* first = localFirst ? local : peer;
        auto* second = localFirst ? peer : local;
        const uint32_t lanes = GetVecLen() / sizeof(float);
        const uint16_t repeats = static_cast<uint16_t>(Ceil(axisH_, lanes));
        uint32_t remaining = axisH_;
        static constexpr Reg::CastTrait narrow = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                                  RoundMode::CAST_RINT};
        __VEC_SCOPE__
        {
            Reg::RegTensor<bfloat16_t> firstBf16, secondBf16, result;
            Reg::RegTensor<float> firstFp32, secondFp32, sum, zero;
            Reg::MaskReg all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            Reg::Duplicate(zero, 0.0f, all);
            for (uint16_t i = 0U; i < repeats; ++i) {
                const uint32_t offset = i * lanes;
                Reg::MaskReg mask = Reg::UpdateMask<float>(remaining);
                Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(firstBf16, first + offset);
                Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(secondBf16, second + offset);
                Reg::Cast<float, bfloat16_t, RECEIVE_WIDEN_CAST>(firstFp32, firstBf16, mask);
                Reg::Cast<float, bfloat16_t, RECEIVE_WIDEN_CAST>(secondFp32, secondBf16, mask);
                Reg::Add(sum, zero, firstFp32, mask);
                Reg::Add(sum, sum, secondFp32, mask);
                Reg::Cast<bfloat16_t, float, narrow>(result, sum, mask);
                Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(destination + offset, result, mask);
            }
        }
        SetFlag<HardEvent::V_MTE2>(inputSlot + READ_SLOT_EVENT_BASE);
        SubmitFinalOutput(token, outputSlot, output);
        return true;
    }
    return false;
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::SubmitFinalOutput(uint32_t token,
                                                                                          uint32_t bufferIndex,
                                                                                          LocalTensor<XType> output)
{
    SetFlag<HardEvent::V_MTE3>(bufferIndex);
    WaitFlag<HardEvent::V_MTE3>(bufferIndex);
    const uint64_t outputOffset = (static_cast<uint64_t>(finalTokenBegin_) + token) * axisH_;
    const uint32_t outputBytes = axisH_ * sizeof(XType);
    DataCopyPad(expandOutGlobal_[outputOffset], output, DataCopyExtParams{1U, outputBytes, 0U, 0U, 0U});
    SetFlag<HardEvent::MTE3_V>(bufferIndex);
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::CombineReadyTokens(uint32_t pendingCount)
{
    LocalTensor<uint32_t> pendingTokens = finalPendingTokensBuf_;
    ProcessPrefetchedTokens<true>(pendingTokens, pendingCount);
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::ReceiveAndCombine()
{
    uint32_t finalCore = aivId_;
    if (enablePreReduce_ && axisBS_ == 32U && maxBs_ == 32U && axisH_ == 3584U && epWorldSize_ == 32U &&
        serverNum_ == 2U && aivNum_ == 56U && interServerSendAivNum_ == 2U) {
        // In the 32-on-56 partition, Scatter cores 0 and 2 have no final token.
        // They can produce tokens 30 and 31 while the last two cores are still sending.
        if (aivId_ == 0U || aivId_ == 2U) {
            finalCore = 54U + aivId_ / 2U;
        } else if (aivId_ >= 54U) {
            finalCore = 0U;
        }
    }
    finalTokenBegin_ = static_cast<uint64_t>(axisBS_) * finalCore / aivNum_;
    const uint32_t tokenEnd = static_cast<uint64_t>(axisBS_) * (finalCore + 1U) / aivNum_;
    const uint32_t tokenCount = tokenEnd - finalTokenBegin_;
    if (tokenCount == 0U) {
        return;
    }
    InitInterServerLayout();
    uint32_t ubOffset = 0U;
    InitFinalBuffers(tokenCount, ubOffset);
    const uint32_t pendingCount = BuildFinalReceivePlan(tokenCount, ubOffset);
    if constexpr (QuantMode == UNQUANT && sizeof(ExpandXType) == 2U) {
        enableEarlyFinalLocal_ = enablePreReduce_ && serverNum_ == 2U && tokenCount == 1U;
    }
    CombineReadyTokens(pendingCount);
    for (uint32_t bufferIndex = 0U; bufferIndex < receiveInputBufferNum_; ++bufferIndex) {
        WaitFlag<HardEvent::V_MTE2>(bufferIndex + READ_SLOT_EVENT_BASE);
    }
    for (uint32_t bufferIndex = 0U; bufferIndex < finalOutputBufferNum_; ++bufferIndex) {
        WaitFlag<HardEvent::MTE3_V>(bufferIndex);
    }
}

template <RoceCombineTypeClass>
__aicore__ inline void MoeDistributeCombineV2Roce<RoceCombineTypeFunc>::Process()
{
    if ASCEND_IS_AIV {
        if (aivId_ < sendAivNum_) {
            ScatterTokenToLocal();
        } else {
            GatherTokenFromLocal();
        }
        ReceiveAndCombine();
    }
}

} // namespace MoeDistributeCombineV2RoceImpl

#endif // defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#endif
