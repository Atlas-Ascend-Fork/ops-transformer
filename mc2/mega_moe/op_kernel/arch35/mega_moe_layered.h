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
 * \file mega_moe_layered.h
 * \brief
 */

#ifndef MEGA_MOE_LAYERED_H
#define MEGA_MOE_LAYERED_H

#include "../arch35_92/common/mega_moe_sync.h"
#include "kernel_operator.h"

#include "../arch35_92/common/mega_moe_hcomm_version.h"

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator_list_tensor_intf.h"
#include "mega_moe_vf/mega_moe_vf.h"

#include "../../../common/op_kernel/mc2_kernel_utils.h"
#include "../../../common/moe/op_kernel/quantize_functions.h"

#include "../arch35_92/common/mega_moe_types.h"
#include "../arch35_92/common/mega_moe_gm_layout.h"
#include "../arch35_92/common/mega_moe_utils.h"
#include "../arch35_92/common/mega_moe_mxfp8_utils.h"
#include "../arch35_92/common/mega_moe_layered_comm.h"

#include "../arch35_92/blaze/epilogue/mega_moe_block_epilogue_activation_mx_quant.h"

#include "../arch35_92/stage/mega_moe_token_quant.h"
#include "../arch35_92/stage/mega_moe_expert_count.h"
#include "../arch35_92/mega_moe_vf/mega_moe_layered_vf.h"
#include "../arch35_92/stage/layered/mega_moe_layered_combine_send.h"
#include "stage/mega_moe_gmm1_activation_arch35.h"
#include "stage/mega_moe_gmm2_combine_arch35.h"

namespace MegaMoeImpl {

using namespace AscendC;

#if defined(ENABLE_MEGA_MOE_LAYERED_KERNEL)
using TupleShape = Shape<int64_t, int64_t, int64_t, int64_t>;

#define TemplateMegaMoeLayeredTypeClass \
    typename XType, typename OutputType, typename TopkWeightsType, typename Weight1Type, int32_t QuantMode, \
        int32_t Weight1Format, int32_t Weight2Format, typename CommPolicy
#define TemplateMegaMoeLayeredTypeFunc \
    XType, OutputType, TopkWeightsType, Weight1Type, QuantMode, Weight1Format, Weight2Format, CommPolicy

template <TemplateMegaMoeLayeredTypeClass>
class MegaMoeLayeredWave;

template <typename XType, typename OutputType, typename TopkWeightsType, typename Weight1Type, int32_t QuantMode,
          int32_t Weight1Format, int32_t Weight2Format, typename CommPolicy = LayeredUrmaComm>
class MegaMoeLayered {
public:
    using Channel = typename CommPolicy::Channel;
    using BatchHandle = typename CommPolicy::BatchHandle;
    using CombineBatchState = CombineImpl::LayeredCombineBatchState<CommPolicy>;
    using MoeQuantConfig = QuantConfig<Weight1Type, QuantMode>;
    using QuantOutType = typename MoeQuantConfig::QuantOutType;
    using ActivationType = typename MoeQuantConfig::QuantStorageType;
    using QuantScaleOutType = typename MoeQuantConfig::QuantScaleType;
    using ActivationQuantOutType = typename MoeQuantConfig::ActivationQuantOutType;
    __aicore__ inline explicit MegaMoeLayered(GM_ADDR context)
        : mc2Context_(reinterpret_cast<__gm__ Mc2MoeContext*>(context)),
          comm_(mc2Context_)
    {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR topkIds, GM_ADDR topkWeights, GM_ADDR weight1, GM_ADDR weight2,
                                GM_ADDR xActiveMask, GM_ADDR weightScales1, GM_ADDR weightScales2, GM_ADDR scales,
                                GM_ADDR sharedWeight1, GM_ADDR sharedWeight2, GM_ADDR sharedWeightScales1,
                                GM_ADDR sharedWeightScales2, GM_ADDR yOut, GM_ADDR expertTokenNumsOut,
                                GM_ADDR workspaceGM, const MegaMoeTilingData* tilingData);

private:
    friend class MegaMoeLayeredWave<TemplateMegaMoeLayeredTypeFunc>;

    template <typename Wave>
    __aicore__ inline void ProcessWave(Wave& wave);

    __aicore__ inline void PrepareWithoutSharedExpert();
    __aicore__ inline void PrepareSharedExpertInput();
    __aicore__ inline void PrepareWithSharedExpert(Gmm1ActivationSync& sharedGmm1ActivationSync);

    __aicore__ inline bool IsCombineServerDedupEnabled() const
    {
        return IsServerCombineDedupOn(params_.tilingData->compute.dedupMode);
    }
    __aicore__ inline bool RecordHasWeights(bool TopkWeightsPrefetch) const
    {
        return TopkWeightsPrefetch || IsCombineServerDedupEnabled();
    }
    __aicore__ inline uint64_t GatherCombineTokenIds(uint32_t originServer, const WorkRange& tokenRange,
                                                     const LocalTensor<int32_t>& tokenBitmaps,
                                                     const LocalTensor<int32_t>& tokenIds,
                                                     const LocalTensor<int32_t>& selectedTokenIds,
                                                     const LocalTensor<int32_t>& selectedTokenBitmaps,
                                                     const LocalTensor<uint8_t>& compareMask);
    __aicore__ inline void BuildServerCombineLists();
    __aicore__ inline bool IsServerContributionsReady(uint32_t originServer,
                                                      const LocalTensor<uint32_t>& tokenIdsTensor,
                                                      const LocalTensor<uint32_t>& expectedTopkBitmapsTensor,
                                                      uint32_t batchTokenCount, uint32_t workUbOffset) const;
    __aicore__ inline uint64_t WaitForServerCombineTokenCounts(const LocalTensor<uint32_t>& tokenCountsTensor,
                                                               uint64_t tokenListStrideBytes) const;
    __aicore__ inline void ProcessCombineRelay();
    __aicore__ inline void ReduceRelayContributions();
    __aicore__ inline void ReduceRelayContributionsInRange(const WorkRange& tokenRange,
                                                           const LocalTensor<uint32_t>& tokenCountsTensor,
                                                           const LocalTensor<uint32_t>& tokenIdsTensor,
                                                           const LocalTensor<uint32_t>& expectedTopkBitmapsTensor,
                                                           uint64_t tokenListStrideBytes, uint32_t workUbOffset);
    __aicore__ inline void ReduceRelayContributionsForBatch(uint32_t originServer, const WorkRange& batchRange,
                                                            __gm__ uint32_t* tokenIdsGlobalTensor,
                                                            __gm__ uint32_t* expectedTopkBitmapsGlobalTensor,
                                                            const LocalTensor<uint32_t>& tokenIdsTensor,
                                                            const LocalTensor<uint32_t>& expectedTopkBitmapsTensor,
                                                            uint32_t workUbOffset);
    template <bool IsTopkWeightsPrefetch>
    __aicore__ inline void ReduceRelayContributionsForToken(uint32_t originServer, uint32_t tokenIdx,
                                                            uint32_t expectedTopkBitmap, uint32_t workUbOffset);
    template <bool IsTopkWeightsPrefetch>
    __aicore__ inline void AccumulateRelayContributions(uint32_t expectedTopkBitmap,
                                                        __gm__ bfloat16_t* contributionGlobalTensor,
                                                        const LocalTensor<bfloat16_t>& contributionTensor,
                                                        const LocalTensor<float>& inputTensor,
                                                        const LocalTensor<float>& sumTensor,
                                                        const LocalTensor<float>& topkWeightsTensor);
    __aicore__ inline void SendServerCombineResults();
    __aicore__ inline void SendRelayResultsToTargetRank(uint32_t targetServer, uint32_t targetRank, uint32_t count,
                                                        uint32_t batchTokens, __gm__ uint32_t* tokenIdsGlobalTensor,
                                                        const LocalTensor<uint32_t>& tokenIdsTensor);
    __aicore__ inline void UnpermuteServerCombine(const WorkRange& tokenRange);
    __aicore__ inline void InitTopology(const MegaMoeTilingData* tilingData);
    __aicore__ inline void InitDispatchLayout(const MegaMoeTilingData* tilingData);
    __aicore__ inline void InitWorkspace(GM_ADDR workspaceGM, const MegaMoeTilingData* tilingData);
    __aicore__ inline uint32_t GetResetBatchElements() const;
    __aicore__ inline bool HasCombineReadEpochs() const;
    __aicore__ inline void InitDispatchReceiveScratch(uint32_t copyBufferUbOffset, uint32_t copyBufferTotalBytes,
                                                      uint32_t expertCountBufferBytes);
    __aicore__ inline GM_ADDR GetSendRouteIndexSlot(uint32_t expertId) const;
    __aicore__ inline void UpdateLocalRelayWeight(int32_t copyIdx, __ubuf__ const uint8_t* copySlot, TEventID eventId);
    __aicore__ inline void UnpermuteTokenChunk(const WorkRange& tokenRange,
                                               const MegaMoeUnpermuteBufferConfig& bufferConfig,
                                               uint32_t& inputBufferIdx, uint32_t& readySharedGroup);
    __aicore__ inline void LoadUnpermuteExpertInput(__gm__ bfloat16_t* expandedX, int32_t tokenIdx, int32_t expId,
                                                    TEventID event, __ubuf__ bfloat16_t* dataInBf16,
                                                    __ubuf__ float* dataInFp32);
    __aicore__ inline void AccumulateUnpermuteExperts(__gm__ bfloat16_t* expandedX, int32_t tokenIdx, int32_t localIdx,
                                                      const MegaMoeUnpermuteBufferConfig& bufferConfig,
                                                      uint32_t& inputBufferIdx);
    __aicore__ inline void LoadLocalRelayToken(uint32_t srcServer, uint32_t tokenIndex, __ubuf__ uint8_t* copySlot,
                                               uint32_t copyBytes, TEventID eventId);
    __aicore__ inline uint32_t GetChannelOwnerBlock(uint32_t rank) const;
    __aicore__ inline bool IsChannelOwner(uint32_t rank) const;
    __aicore__ inline void ExportExpertTokenCountTable();
    __aicore__ inline void EnsureDispatchSourceReady(uint32_t relayRank, uint32_t srcServer);
    __aicore__ inline void DispatchBuffInit();
    __aicore__ inline void DispatchPrepareBuffInit();
    __aicore__ inline MegaMoeUnpermuteBufferConfig UnpermuteBuffInit();
    __aicore__ inline void ResetState();
    __aicore__ inline void CopyExpertRouteIndexCounts(const WorkRange& expertRange, __ubuf__ int32_t* countsUb);
    __aicore__ inline void ComputeExpertRouteIndices(const AivJobContext& job);
    __aicore__ inline void SendExpertRouteIndices(const AivJobContext& job);
    __aicore__ inline __ubuf__ uint8_t* LoadDispatchGroupIndices(uint32_t expert, uint32_t srcRank, uint32_t start,
                                                                 uint32_t count);
    __aicore__ inline void ReadRemoteDispatchSource(uint32_t expert, uint32_t srcRank, const LayeredDispatchRows& rows,
                                                    uint32_t indexStart, GM_ADDR relayRecords, BatchHandle& batch);
    __aicore__ inline void CopyLocalDispatchGroup(uint32_t expert, const LayeredDispatchRows& rows, uint32_t firstRank,
                                                  uint32_t endRank);
    __aicore__ inline void ReadRemoteDispatchGroup(uint32_t expert, const LayeredDispatchRows& rows,
                                                   const WorkRange& ranks, uint32_t firstRank, uint32_t relayRank,
                                                   __gm__ uint32_t* flag);
    __aicore__ inline void SubmitDispatchRecordGroup(uint32_t expert, const LayeredDispatchRows& rows,
                                                     const WorkRange& ranks, uint32_t relativeBlock,
                                                     __gm__ uint32_t* flags);
    __aicore__ inline void SubmitDispatchWaveGroups(const WorkRange& experts, const WorkRange& waveRows,
                                                    uint32_t groupIndex, uint32_t relativeBlock,
                                                    __gm__ uint32_t* epochs);
    __aicore__ inline void SubmitDispatchWaveWithWrapWait(const WorkRange& experts, const WorkRange& waveRows,
                                                          uint32_t groupIndex, __gm__ uint32_t* epochs);
    __aicore__ inline void WaitForDispatchReadEpochs(__gm__ uint32_t* flags);
    __aicore__ inline void WaitForDispatchSlot(uint64_t paddedRow);
    __aicore__ inline void WaitForActivationSlots(uint64_t paddedRow, uint32_t sliceRows);
    __aicore__ inline void CompleteDispatchRecordGroup(const LayeredDispatchRows& rows, __gm__ uint32_t* flags,
                                                       __gm__ int32_t* ready);
    __aicore__ inline void CompleteDispatchWaveGroups(const WorkRange& experts, const WorkRange& waveRows,
                                                      uint32_t groupIndex, uint32_t nextGroup, uint32_t groupStep,
                                                      __gm__ uint32_t* epochs);
    __aicore__ inline void UpdateRemoteDispatchWeights(const LayeredDispatchRows& rows);
    template <DispatchWavePhase Phase>
    __aicore__ inline void ProcessDispatchWave(const ExpertTokenRange& range);
    __aicore__ inline bool IsDispatchSubmitter() const;
    __aicore__ inline bool IsDispatchHelper() const;
    __aicore__ inline bool HasDispatchWaveRows(const ExpertTokenRange& range) const;
    __aicore__ inline uint32_t DispatchCompleteFirstGroup(const ExpertTokenRange& range) const;
    __aicore__ inline bool HasDispatchCompleteGroups(const ExpertTokenRange& range) const;
    __aicore__ inline void UpdateGmm1GlobalBuffer(GMMAddrInfo& gmmAddrInfo, const ExpertLoopState& state,
                                                  uint32_t rowOffsetInExpert = 0U);
    __aicore__ inline void UpdateGmm2GlobalBuffer(GMMAddrInfo& gmmAddrInfo, const ExpertLoopState& state,
                                                  uint32_t rowOffsetInExpert = 0U);
    template <AddrUpdateMode Mode>
    __aicore__ inline void UpdateSharedGlobalBuffer(GMMAddrInfo& gmmAddrInfo, const ExpertLoopState& state);
    __aicore__ inline void Unpermute();
    __aicore__ inline void UnpermuteRankCombine(const WorkRange& tokenRange);
    __aicore__ inline void InitCombineBuffers();
    __aicore__ inline void ProcessCombineTokenRange(const ExpertLoopState& waveBeginState,
                                                    const ExpertTokenRange& range);
    __aicore__ inline uint32_t AdvanceRankSyncRound();
    template <typename IndexType>
    __aicore__ inline void CopyLocalDispatchTokens(const LayeredDispatchRows& rows, int32_t srcRank,
                                                   __ubuf__ IndexType* indices);
    __aicore__ inline void PublishLocalDispatchRelayCount();
    __aicore__ inline TransferRegion GetDispatchTokenTransfer(uint32_t relayRank);
    __aicore__ inline void SubmitDispatchTransfers(BatchHandle& batch, TransferRegion tokens,
                                                   TransferRegion bitmap = {});
    __aicore__ inline GM_ADDR PrepareDispatchReadySource(uint32_t targetServer);
    __aicore__ inline void SendDispatchToRemoteServer(uint32_t targetServer, uint32_t relayRank);
    __aicore__ inline void StartInterServerDispatch();
    __aicore__ inline uint64_t DispatchBulkReadyFlagOffset(uint32_t sourceServer) const;
    __aicore__ inline void CountDispatchRelayTokens(const LocalTensor<uint32_t>& masks, uint32_t tokenCount,
                                                    const WorkRange& serverRange);
    __aicore__ inline uint32_t TransposeDispatchRelayBitmaps(const LocalTensor<uint32_t>& masks,
                                                             const LocalTensor<uint32_t>& transposedMasks,
                                                             uint32_t tokenCount);
    __aicore__ inline void PublishDispatchRelayBitmaps(const LocalTensor<uint32_t>& masks, const WorkRange& tokenRange,
                                                       const WorkRange& serverRange, uint32_t rowElements);
    __aicore__ inline void PrepareDispatchRelayBitmaps(const AivJobContext& job);
    __aicore__ inline void LoadDispatchTopkIds(const LocalTensor<int32_t>& topkIds, const WorkRange& batchRange);
    __aicore__ inline void BuildDispatchRelayBitmaps(const LocalTensor<int32_t>& topkIds,
                                                     const LocalTensor<uint32_t>& masks,
                                                     const LocalTensor<uint32_t>& transposedMasks,
                                                     const WorkRange& tokenRange, uint32_t batchTokens);
    __aicore__ inline void CopyTokensFromLocalRelay(uint64_t recordStart, uint32_t srcServer, int32_t copyNum,
                                                    uint32_t copyBytes);
    __aicore__ inline void QuantizeTokenInUb(__ubuf__ bfloat16_t* input, __ubuf__ ActivationType* output,
                                             __ubuf__ uint16_t* scratch);
    __aicore__ inline void QuantizeLocalTokensToRelay();
    __aicore__ inline GM_ADDR GetRelaySendCountAddr(uint32_t targetServer) const;
    __aicore__ inline uint64_t RelayTokenOffset(uint32_t sourceServer, uint32_t tokenId) const;
    __aicore__ inline uint64_t RelayFlagOffset(uint32_t sourceServer, uint32_t tokenId) const;
    __aicore__ inline void ProcessSharedExpertGmm1Loop(GMMAddrInfo& sharedGmm1AddrInfo,
                                                       ExpertLoopState& sharedGmm1State, int32_t& vecSetSyncCom);
    __aicore__ inline void ProcessSharedExpertGmm1(Gmm1ActivationSync& sharedGmm1ActivationSync);
    __aicore__ inline void ProcessSharedExpertGmm2Loop(GMMAddrInfo& sharedGmm2AddrInfo,
                                                       ExpertLoopState& sharedGmm2State);
    __aicore__ inline void ProcessSharedExpertGmm2();
    __aicore__ inline void WaitForCombineResultsReady(const WorkRange& tokenRange);
    __aicore__ inline void ReleaseCommunicationWindow();
    __aicore__ inline void WaitForSharedExpertResult(uint32_t sharedExpertIdx, uint32_t tokenIdx);
    __aicore__ inline void UnpermuteSharedExpert(int32_t tokenIdx, uint32_t& readySharedGroup,
                                                 const MegaMoeUnpermuteBufferConfig& bufferConfig,
                                                 uint32_t& inputBufferIdx);
    __aicore__ inline void LoadTopkWeightsToUb(__ubuf__ ActivationType* xOutTensor, int32_t currentOffset,
                                               int32_t index, TEventID event);
    template <bool IsShared, typename Epilogue, typename... LayoutArgs>
    __aicore__ inline void RunGmm1WithEpilogue(Epilogue& epilogue, const GMMAddrInfo& gmmAddrInfo,
                                               const ExpertLoopState& state, uint32_t expertIdx, int32_t& vecSetSyncCom,
                                               uint32_t rowOffsetInExpert = 0U, const LayoutArgs&... layoutArgs);
    template <bool IsShared = false>
    __aicore__ inline void GroupMatmulWithActivationQuant(const GMMAddrInfo& gmmAddrInfo, const ExpertLoopState& state,
                                                          uint32_t expertIdx, int32_t& vecSetSyncCom,
                                                          uint32_t rowOffsetInExpert = 0U);
    template <bool IsShared = false>
    __aicore__ inline void GroupMatmulWithCombine(const GMMAddrInfo& gmmAddrInfo, const ExpertLoopState& state,
                                                  uint32_t expertTokenCount, uint32_t rowOffsetInExpert = 0U);
    template <bool CombineServerDedup>
    __aicore__ inline void CombineTokensOfExpert(const GMMAddrInfo& gmmAddrInfo, const ExpertLoopState& gmm2State,
                                                 uint32_t expertIdx, const WorkRange& waveExpertRows,
                                                 CombineBatchState& batchState);
    template <bool CombineServerDedup>
    __aicore__ inline void ProcessCombineToTargetRank(ExpertLoopState waveBeginState, const ExpertTokenRange& range,
                                                      uint32_t targetRank);
    template <bool CombineServerDedup>
    __aicore__ inline void ReleaseCombineReadEpochs(const ExpertTokenRange& range, uint32_t targetRank,
                                                    CombineBatchState& batchState);
    template <bool CombineServerDedup>
    __aicore__ inline void CombineTokensInRange(const GMMAddrInfo& gmmAddrInfo, const ExpertLoopState& gmm2State,
                                                uint32_t expertIdx, const WorkRange& rowRange,
                                                CombineBatchState& batchState);
    __aicore__ inline void PublishOwnedEpoch(uint32_t fieldOffset);
    __aicore__ inline void PublishRoutesAndSendDispatchTokens();
    static constexpr uint32_t TOPK_BATCH_ELEMENTS = 256U;
    __aicore__ inline void CollectSparseCombineDependencies(__ubuf__ uint32_t* requiredGroups,
                                                            const WorkRange& tokenRange, uint32_t groupCount,
                                                            uint32_t localGroup, uint32_t ranksPerGroup);
    __aicore__ inline void WaitForRouteIndicesReady();
    template <bool Unlock>
    __aicore__ inline void DrainOwnedRemoteChannels();

    __gm__ Mc2MoeContext* mc2Context_{nullptr};
    CommPolicy comm_;
    uint32_t roundEpoch_{0}; // 本 AIV 的轮次，syncCount 在本轮通知 DMA 完成前保持不变。
    Params params_{};

    __gm__ int32_t* expertTokenNumsOut_ = nullptr;
    __gm__ int32_t* metadataGm_ = nullptr;
    __gm__ int32_t* expertRecvCountsGm_ = nullptr;
    // 完整前缀和在建表时备份到 GM，Dispatch 接收和 CopyOut 在 UB 被计算覆盖后从 GM 恢复。
    __gm__ int32_t* cumsumGm_ = nullptr;

    uint32_t m_ = 0;
    uint32_t k_ = 0;
    uint32_t activationOutputDivisor_ = ACTIVATION_N_HALF;
    // 专家循环状态与地址绑定的公共阶段配置，InitTopology 里一次填好。
    MoeStageCommonConfig commonConfig_{};
    uint32_t aicNum_ = 0;
    uint32_t topK_ = 0;
    uint32_t rankId_ = 0;
    uint32_t worldSize_ = 0;
    uint32_t rankNumPerServer_ = 0;
    uint32_t serverNum_ = 0;
    uint32_t serverId_ = 0;
    uint32_t rankIdInServer_ = 0;
    int64_t hiddenDim_ = 0;
    uint64_t maxOutputSize_ = 0;
    uint16_t gmm1PingPongIdx_ = 0;
    uint32_t startBlockIdx_ = 0;
    uint32_t mGroupsPerWave_ = 1U;
    uint32_t gmm2RingWaves_ = 0U;
    int32_t dispatchFlagSlotsPerExpert_ = 0;
    // 两级 Dispatch 的块角色只依赖拓扑，InitTopology 里算一次，避免每波重复取模。
    uint32_t dispatchRelativeBlock_ = 0U;
    uint32_t dispatchHelperCount_ = 0U;
    uint32_t recycledCombineWaves_{0}; // 仅当后续波次会回绕复用本波的 GMM2 槽时，才需标记 Combine 已读完源行。
    ExpertTokenPosition dispatchReleaseCursor_{};
    ExpertTokenPosition activationReleaseCursor_{};
    int32_t maxWavesPerExpert_ = 0;
    // A5 混合核启动约定：GetBlockNum() 等于 AIC 数，每个逻辑核对应两个 AIV 子核。
    // 因此 Host 侧仍按 blockAivNum / 2 计算逻辑核数。
    uint32_t blockNum_ = GetBlockNum();
    uint32_t blockAivNum_ = GetBlockNum() * 2;
    uint32_t blockIdx_ = GetBlockIdx() / GetTaskRation();
    uint32_t aivCoreIdx_ = GetBlockIdx();
    uint32_t subBlockIdx_ = GetSubBlockIdx();
    uint32_t mxQuantScaleNumAlignPerToken_ = 0;
    uint32_t mxQuantTokenAlignBytes_ = 0;
    uint32_t mxQuantScaleAlignBytes_ = 0;
    uint32_t mxQuantTokenScaleAlignBytes_ = 0;
    uint32_t weightAlignBytes_ = 0;
    uint32_t ubBufferUsedAddr_ = 0;
    uint32_t routeIndexTypeBytes_ = 0; // 全卡容量决定 int16/int32，变长 BS 不改变布局。
    uint64_t routeIndexSlotBytes_ = 0; // 32B count 头 + 按最大 token 数预留的 index 列表。
    // 一级 relay 记录的行跨度（按 512B 对齐）；二级 Dispatch 记录用 urma.dispatchRecordStrideBytes，
    // 环复用 GMM2 输出行时该行会被加宽到完整输出行宽。
    uint32_t relayRecordStrideBytes_ = 0;
    int64_t combineUbTensorSize_ = 0; // combineUbTensor 的大小（元素数）
    uint32_t topKWeightsTempAddr_ = 0;
    uint32_t sharedExpertNum_ = 0;
    uint32_t moeExpertPerRank_ = 0;

    static constexpr uint32_t A_ELEMS_PER_BYTE = MoeQuantConfig::A_ELEMS_PER_BYTE;
    static constexpr uint32_t B_ELEMS_PER_BYTE = MoeQuantConfig::B_ELEMS_PER_BYTE;
    static constexpr uint32_t C_ELEMS_PER_BYTE = MoeQuantConfig::C_ELEMS_PER_BYTE;
    // 来源就绪位图每个 rank 占一个 bit；按 512B 预留，使下移后的 WQE 区继续保持对齐。
    static constexpr uint32_t DISPATCH_READY_CACHE_RESERVE_BYTES = 512U;
    // 路由 ready 由本 rank 发布，在本轮内保持稳定。
    static constexpr uint32_t DISPATCH_READ_EPOCH_OFFSET = LAYERED_ROUTE_INDEX_EPOCH_OFFSET;
    static constexpr int32_t DISPATCH_COPY_BUFFER_COUNT = 5;
    static constexpr uint32_t MX_QUANT_TEMP_UB_BYTES = 2U * 1024U;
    static constexpr uint32_t DISPATCH_MAX_TOPK = 32U;
    /*
     * Wave 通信需要同时保留批量描述符和其他搬运张量，因此动态 UB 预算止于批量区起点。
     * Arch35 的 Hcomm 暂存占用 UB 头 512B，路由比较在寄存器中完成。
     */
    static constexpr uint32_t ROUTE_HCOMM_UB_OFFSET = 0U;
    static constexpr uint32_t ROUTE_COMPARE_BYTES_PER_GROUP = 0U;
    static constexpr uint32_t COMM_WORK_UB_LIMIT = LAYERED_HCOMM_BATCH_UB_OFFSET - DISPATCH_READY_CACHE_RESERVE_BYTES;
    // AIV1 私有持久存储；Dispatch/Combine 临时缓冲的上界不得进入该区域。
    __ubuf__ uint32_t* dispatchSourceReadyBitsUb_ = nullptr;
    // 一级按协议长度限制连续分块；二级按最多 256 条 metadata 组织批次。
    static constexpr uint32_t DISPATCH_RECEIVE_BATCH_TOKEN_CAPACITY = L1_TILE_M_256;
    __ubuf__ int32_t* cumsumInfoTensor_ = nullptr;
    __ubuf__ uint8_t* copyBufferBase_ = nullptr; // 五个连续的复制槽分别使用 EVENT_ID1 到 EVENT_ID5。
    __ubuf__ int32_t* metaInfoTensor_ = nullptr;
    __ubuf__ bfloat16_t* xInTensor1_ = nullptr;
    __ubuf__ bfloat16_t* xInTensor2_ = nullptr;
    __ubuf__ ActivationType* xOutTensor1_ = nullptr;
    __ubuf__ ActivationType* xOutTensor2_ = nullptr;
    __ubuf__ uint16_t* mxTempTensor_ = nullptr;
    __ubuf__ int32_t* expertTokenNumsOutTensor_ = nullptr;
    __ubuf__ bfloat16_t* dataResTensor_ = nullptr;
    __ubuf__ float* dataResFp32Tensor_ = nullptr;
    __ubuf__ float* topKWeightsTensor_ = nullptr;
    __ubuf__ float* fp32ScaleTensor_ = nullptr;
    __ubuf__ bfloat16_t* bf16ScaleTensor_ = nullptr;

    // GMM1 固定按 256 行切块；权重前移时后处理可按 128 行细分。
    static constexpr uint32_t GMM1_TILE_M = L1_TILE_M_256;

    // GMM1 的每个 tile 固定为 [gate128, up128]，由同一 epilogue 消费。
    using A8W4Config =
        GmmKernel::Config<true, ActivationQuantOutType, Weight1Type, bfloat16_t, QuantScaleOutType, QuantScaleOutType>;
    typename A8W4Config::BlockContext blockContext_{};
    using BlockEpilogue = BlockEpilogueActivationMxQuant<ActivationQuantOutType, bfloat16_t, L1_TILE_N>;
    using SharedBlockEpilogue = BlockEpilogueActivationMxQuant<ActivationQuantOutType, bfloat16_t, L1_TILE_N>;
    BlockEpilogue epilogueOp_;
    SharedBlockEpilogue sharedEpilogueOp_;
};

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::InitTopology(const MegaMoeTilingData* tilingData)
{
    m_ = static_cast<uint32_t>(tilingData->compute.bs);
    k_ = static_cast<uint32_t>(tilingData->compute.h);
    aicNum_ = static_cast<uint32_t>(tilingData->compute.aicNum);
    topK_ = static_cast<uint32_t>(tilingData->compute.topK);
    worldSize_ = static_cast<uint32_t>(tilingData->compute.epWorldSize);
    moeExpertPerRank_ = static_cast<uint32_t>(tilingData->compute.moeExpertPerRank);
    mGroupsPerWave_ =
        tilingData->compute.mGroupsPerWave == 0 ? 1U : static_cast<uint32_t>(tilingData->compute.mGroupsPerWave);
    // 环开关由 Host 按拓扑、去重模式、maxOutputSize 与 16 波行区预算共同决定（CalcCclStageRingConfig），
    // 与 decode/prefill 无关；gmm2 只在 Layered 且未开去重时随环开启，这里据此换算环深。
    if (tilingData->compute.ring.gmm2) {
        gmm2RingWaves_ = static_cast<uint32_t>(tilingData->compute.ring.rows /
                                               (static_cast<uint64_t>(mGroupsPerWave_) * L1_TILE_M_256));
    }
    sharedExpertNum_ = static_cast<uint32_t>(tilingData->compute.sharedExpertNum);
    maxOutputSize_ = static_cast<uint64_t>(tilingData->compute.maxOutputSize);
    // 与 WorkspaceInfo 构造里 flagDispatchToGmm1Ptr 的分配公式保持一致。
    maxWavesPerExpert_ = static_cast<int32_t>(
        Ops::Base::CeilDiv(static_cast<int64_t>(maxOutputSize_), static_cast<int64_t>(L1_TILE_M_256)));
    dispatchFlagSlotsPerExpert_ = maxWavesPerExpert_ * INT_CACHELINE;
    hiddenDim_ = tilingData->compute.hiddenDim;
    activationOutputDivisor_ = GetActivationOutputDivisor(tilingData->actMode);
    rankId_ = mc2Context_->epRankId;
    rankNumPerServer_ = tilingData->rankNumPerServer;
    if (rankNumPerServer_ == 0U || rankNumPerServer_ > worldSize_) {
        rankNumPerServer_ = worldSize_;
    }
    serverNum_ = Ops::Base::CeilDiv(worldSize_, rankNumPerServer_);
    serverId_ = rankId_ / rankNumPerServer_;
    rankIdInServer_ = rankId_ % rankNumPerServer_;
    const uint32_t dispatchFirstOwner = GetChannelOwnerBlock(serverId_ * rankNumPerServer_);
    dispatchRelativeBlock_ = (blockIdx_ + blockNum_ - dispatchFirstOwner) % blockNum_;
    dispatchHelperCount_ = blockNum_ - (blockNum_ > rankNumPerServer_ ? rankNumPerServer_ : 0U);
    for (int i = 0; i < worldSize_; i++) {
        g_winRankAddr_[i] = (GM_ADDR)mc2Context_->epHcclBuffer_[i];
    }
    commonConfig_.rankId = rankId_;
    commonConfig_.worldSize = worldSize_;
    commonConfig_.moeExpertPerRank = moeExpertPerRank_;
    commonConfig_.sharedExpertNum = sharedExpertNum_;
    commonConfig_.tokenNum = m_;
    commonConfig_.topK = topK_;
    commonConfig_.tokenHiddenDim = k_;
    commonConfig_.gmm1OutputDim = static_cast<uint32_t>(hiddenDim_);
    commonConfig_.activationOutputDivisor = activationOutputDivisor_;
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::InitWorkspace(
    GM_ADDR workspaceGM, const MegaMoeTilingData* tilingData)
{
    (void)workspaceGM;
    params_.communication.base = g_winRankAddr_[rankId_];
    params_.workspace.layout = WorkspaceLayout(tilingData->compute);
    params_.communication.layout = PeermemInfo(tilingData->comm, params_.workspace.layout.workspaceSize);
    params_.workspace.base = params_.communication.layout.workspace.get_ptr(params_.communication.base);
#if defined(ASCENDC_OOM) && ASCENDC_OOM == 1
    // HCCL 窗口: 逐 rank 登记整窗(ccl_buffer_size), 覆盖通信布局区与 workspace 区
    for (int i = 0; i < worldSize_; i++) {
        OOMRegisterRange(reinterpret_cast<GM_ADDR>(mc2Context_->epHcclBuffer_[i]), tilingData->cclBufferSize);
    }
#endif
    params_.tilingData = tilingData;
    const auto& workspace = params_.workspace.layout;
    const auto& buffer = params_.workspace.base;
    expertTokenNumsOut_ = (__gm__ int32_t*)params_.expertTokenNumsOutGmAddr;
    expertRecvCountsGm_ = workspace.routing.recvCounts.template get_ptr<int32_t>(buffer);
    metadataGm_ = workspace.routing.receivedTokenMetadata.template get_ptr<int32_t>(buffer);
    // 每个 block 备份完整专家表，每个专家包含 worldSize 个 rank 前缀值。
    uint64_t cumsumStride =
        Ops::Base::CeilAlign(static_cast<int64_t>(worldSize_ * moeExpertPerRank_ * sizeof(int32_t)), ALIGN_32);
    cumsumGm_ = reinterpret_cast<__gm__ int32_t*>(workspace.routing.recvPrefixBackup.get_ptr(buffer) +
                                                  cumsumStride * blockIdx_);
    epilogueOp_.Init({.yGmAddr = workspace.routed.gmm2Input.data.get_ptr(buffer),
                      .yScaleGmAddr = workspace.routed.gmm2Input.scale.get_ptr(buffer),
                      .clampLimit = tilingData->clampLimit,
                      .actMode = tilingData->actMode,
                      .actSubMode = tilingData->actSubMode,
                      .activationAlpha = tilingData->activationAlpha,
                      .activationBeta = tilingData->activationBeta,
                      .topkWeightsPrefetch = tilingData->isTopkWeightsPrefetch});
    InitDispatchLayout(tilingData);
}

// ========================
// Init：初始化 & 偏移计算
// ========================
template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::Init(
    GM_ADDR x, GM_ADDR topkIds, GM_ADDR topkWeights, GM_ADDR weight1, GM_ADDR weight2, GM_ADDR xActiveMask,
    GM_ADDR weightScales1, GM_ADDR weightScales2, GM_ADDR scales, GM_ADDR sharedWeight1, GM_ADDR sharedWeight2,
    GM_ADDR sharedWeightScales1, GM_ADDR sharedWeightScales2, GM_ADDR yOut, GM_ADDR expertTokenNumsOut,
    GM_ADDR workspaceGM, const MegaMoeTilingData* tilingData)
{
    if constexpr (g_coreType == AIV) {
        InitCopyPadding();
        comm_.Init(LocalTensor<uint8_t>(TPosition::VECCALC, ROUTE_HCOMM_UB_OFFSET, ALIGN_512), ALIGN_512);
        comm_.BindBatchBuffer(
            LocalTensor<uint8_t>(TPosition::VECCALC, COMM_WORK_UB_LIMIT, LAYERED_HCOMM_BATCH_UB_BYTES),
            LAYERED_HCOMM_BATCH_UB_BYTES);
    }
    InitTopology(tilingData);
    params_.aGmAddr = x;
    params_.expertIdxGmAddr = topkIds;
    // 保留 TensorList 入口；每个 expert 更新地址时再按 2D-list/3D-stacked 布局解析。
    params_.bGmAddr = weight1;
    params_.b2GmAddr = weight2;
    params_.bScaleGmAddr = weightScales1;
    params_.b2ScaleGmAddr = weightScales2;
    params_.sharedBGmAddr = sharedWeight1;
    params_.sharedB2GmAddr = sharedWeight2;
    params_.sharedBScaleGmAddr = sharedWeightScales1;
    params_.sharedB2ScaleGmAddr = sharedWeightScales2;

    params_.y2GmAddr = yOut;
    params_.expertTokenNumsOutGmAddr = expertTokenNumsOut;
    params_.probsGmAddr = topkWeights;
    InitWorkspace(workspaceGM, tilingData);
}

// ===============================================================
// GroupMatmulWithActivationQuant：按实现路径分发到 A8W4 或 generic GMM1。
//                            A8W4 按量化配置选择；generic 路径的 subBlockIdx 判断已下沉到函数内部。
// ===============================================================
template <TemplateMegaMoeLayeredTypeClass>
template <bool IsShared, typename Epilogue, typename... LayoutArgs>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::RunGmm1WithEpilogue(
    Epilogue& epilogue, const GMMAddrInfo& gmmAddrInfo, const ExpertLoopState& state, uint32_t expertIdx,
    int32_t& vecSetSyncCom, uint32_t rowOffsetInExpert, const LayoutArgs&... layoutArgs)
{
    const bool TopkWeightsPrefetch = IsShared ? false : params_.tilingData->isTopkWeightsPrefetch;
    // 共享专家使用 256 行 epilogue，不在激活量化阶段乘 topk 权重；调用方绑定 A8W4 GM 输出通知。
    // packedRow 是路由/去重视角的紧凑逻辑行；paddedRow 是补齐到 M 组后的逻辑行，
    // GetWavePhysicalRow 再把补齐行映射到二级 Dispatch 环的物理行（波内连续、跨波回绕）。
    const uint64_t packedRow = static_cast<uint64_t>(state.globalTokenStartIndex) + rowOffsetInExpert;
    const uint32_t expertRowStart = static_cast<uint32_t>(packedRow);
    if constexpr (g_coreType == AIV) {
        uint64_t rows = packedRow;
        if constexpr (!IsShared) {
            const uint64_t paddedRow = state.paddedTokenStartIndex + rowOffsetInExpert;
            rows = params_.workspace.layout.urma.GetWavePhysicalRow(packedRow, paddedRow);
            // A8W4 的激活在 AIV1 执行，只有 AIV1 需要等激活槽；A8W8/A4W4 的激活在 AIV0。
            constexpr uint32_t activationSubBlock = MoeQuantConfig::AXW_MODE == AxWMode::A8W4 ? 1U : 0U;
            if (subBlockIdx_ == activationSubBlock) {
                WaitForActivationSlots(paddedRow, static_cast<uint32_t>(Get<M_VALUE>(state.problemShape)));
            }
        }
        const uint64_t n = static_cast<uint64_t>(Get<N_VALUE>(state.problemShape));
        const uint64_t activationCols = n / activationOutputDivisor_;
        const uint64_t scaleN =
            Ops::Base::CeilDiv(activationCols, static_cast<uint64_t>(MXFP_DIVISOR_SIZE)) * MXFP_MULTI_BASE_SIZE;
        AscendC::Coord<int64_t, int64_t> vecBaseOffset{static_cast<int64_t>(rows * activationCols / C_ELEMS_PER_BYTE),
                                                       static_cast<int64_t>(rows * scaleN)};
        epilogue.UpdateGlobalAddr(vecBaseOffset);
    }
    const BlockJobContext blockJob{MegaMoeHardwarePolicy::GetAicBlockIdx(), blockNum_};
    if constexpr (MoeQuantConfig::AXW_MODE == AxWMode::A8W4) {
        RunGmm1A8W4<QuantOutType, Weight1Type, bfloat16_t, QuantScaleOutType, QuantScaleOutType, GMM1_TILE_M, IsShared,
                    !IsShared>(TopkWeightsPrefetch, blockContext_, epilogue, params_, state.problemShape, gmmAddrInfo,
                               startBlockIdx_, blockJob, expertRowStart, expertIdx, activationOutputDivisor_,
                               layoutArgs...);
    } else {
        RunGmm1Generic<QuantOutType, ActivationQuantOutType, QuantOutType, bfloat16_t, QuantScaleOutType,
                       QuantScaleOutType, Weight1Format != FORMAT_ND, GMM1_TILE_M, IsShared, !IsShared>(
            TopkWeightsPrefetch, epilogue, params_, state.problemShape, gmmAddrInfo, startBlockIdx_, vecSetSyncCom,
            blockJob, expertRowStart, expertIdx, gmm1PingPongIdx_, activationOutputDivisor_, false, nullptr,
            layoutArgs...);
    }
}

template <TemplateMegaMoeLayeredTypeClass>
template <bool IsShared>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::GroupMatmulWithActivationQuant(
    const GMMAddrInfo& gmmAddrInfo, const ExpertLoopState& state, uint32_t expertIdx, int32_t& vecSetSyncCom,
    uint32_t rowOffsetInExpert)
{
    // 输入和 scale 的行跨度以各自的逻辑元素计，FP4 每字节有两个元素。
    // 共享专家读一级 relay 记录（成员 stride），moe 专家读二级 Dispatch 记录；环复用 GMM2 输出行时
    // dispatchRecordStrideBytes 会被加宽到完整输出行宽，因此两者不能共用同一个成员。
    const uint32_t stride =
        IsShared ? relayRecordStrideBytes_ : params_.workspace.layout.urma.dispatchRecordStrideBytes;
    const StridedAConfig inputLayout{stride * A_ELEMS_PER_BYTE,
                                     static_cast<uint32_t>(stride / sizeof(QuantScaleOutType))};
    if constexpr (IsShared) {
        RunGmm1WithEpilogue<IsShared>(sharedEpilogueOp_, gmmAddrInfo, state, expertIdx, vecSetSyncCom, 0U, inputLayout);
    } else {
        RunGmm1WithEpilogue<IsShared>(epilogueOp_, gmmAddrInfo, state, expertIdx, vecSetSyncCom, rowOffsetInExpert,
                                      inputLayout);
    }
}

// ===============================================================
// GroupMatmulWithCombine：先按实现路径分发，再按 combine 模式分发。
// IsShared=true 时跳过 activation flag 等待和 Combine 后处理，供共享专家使用。
// ===============================================================
template <TemplateMegaMoeLayeredTypeClass>
template <bool IsShared>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::GroupMatmulWithCombine(
    const GMMAddrInfo& gmmAddrInfo, const ExpertLoopState& state, uint32_t expertTokenCount, uint32_t rowOffsetInExpert)
{
    const bool TopkWeightsPrefetch = params_.tilingData->isTopkWeightsPrefetch;
    const uint8_t CombineQuantMode = params_.tilingData->combineQuantMode;
    const BlockJobContext blockJob{blockIdx_, blockNum_};
    if constexpr (MoeQuantConfig::AXW_MODE == AxWMode::A8W4) {
        RunGmm2A8W4<ActivationQuantOutType, Weight1Type, bfloat16_t, QuantScaleOutType, QuantScaleOutType,
                    L1_TILE_M_256, IsShared, true, !IsShared, false>(
            TopkWeightsPrefetch, commonConfig_, blockContext_, state.problemShape, gmmAddrInfo, startBlockIdx_,
            blockJob, expertTokenCount, rowOffsetInExpert, nullptr, activationOutputDivisor_);
    } else if constexpr (MoeQuantConfig::AXW_MODE == AxWMode::A4W4) {
        // 空 slice 三角色整对跳过，避免每 slice 局部构造的 BlockMmad/BlockPrologue 跨核额度收支失配。
        // 跳过后额度 flag（SYNC_AIV_AIC_FLAG）未消费计数恒 <16：AIC 侧构造 Set 与逐 chunk 就绪 Wait
        // 同在 PIPE_MTE1，AIV0 侧额度 Wait、就绪 Set 与析构回收 Wait 同在 PIPE_MTE3；两条管内序使
        // AIC 发第 N 个 slice 的构造额度前必已走完第 N-1 个 slice 的就绪 Wait，彼时 AIV0 已回收完
        // 第 N-2 个及更早 slice 的全部额度，在途至多两批即 2*bBufferNum；Host L1 布局（512KiB，
        // A/B 槽各 64KiB，另留两组最小 scale）给出 bBufferNum<=6，峰值 12<16。
        if (SkipProblemWithoutWorkOnAllRoles(
                GetGmmProblemTileCount(Get<M_VALUE>(state.problemShape), Get<K_VALUE>(state.problemShape)), blockJob,
                startBlockIdx_)) {
            return;
        }
        // A4W4 GMM1 uses a different block; keep the FP8/W4 objects local to GMM2.
        if constexpr (g_coreType == AscendC::AIC) {
            typename A8W4Config::BlockMmad block(params_.tilingData->a8w4L1Layout);
            typename A8W4Config::BlockContext context{&block};
            RunGmm2A8W4<ActivationQuantOutType, Weight1Type, bfloat16_t, QuantScaleOutType, QuantScaleOutType,
                        L1_TILE_M_256, IsShared, true, !IsShared, false>(
                TopkWeightsPrefetch, commonConfig_, context, state.problemShape, gmmAddrInfo, startBlockIdx_, blockJob,
                expertTokenCount, rowOffsetInExpert, nullptr, activationOutputDivisor_);
        } else {
            if (GetSubBlockIdx() == 0U) {
                typename A8W4Config::BlockPrologue block(params_.tilingData->a8w4L1Layout);
                typename A8W4Config::BlockContext context{&block};
                RunGmm2A8W4<ActivationQuantOutType, Weight1Type, bfloat16_t, QuantScaleOutType, QuantScaleOutType,
                            L1_TILE_M_256, IsShared, true, !IsShared, false>(
                    TopkWeightsPrefetch, commonConfig_, context, state.problemShape, gmmAddrInfo, startBlockIdx_,
                    blockJob, expertTokenCount, rowOffsetInExpert, nullptr, activationOutputDivisor_);
            } else {
                RunGmm2A8W4<ActivationQuantOutType, Weight1Type, bfloat16_t, QuantScaleOutType, QuantScaleOutType,
                            L1_TILE_M_256, IsShared, true, !IsShared, false>(
                    TopkWeightsPrefetch, commonConfig_, typename A8W4Config::BlockContext{}, state.problemShape,
                    gmmAddrInfo, startBlockIdx_, blockJob, expertTokenCount, rowOffsetInExpert, nullptr,
                    activationOutputDivisor_);
            }
        }
    } else {
        RunGmm2Generic<QuantOutType, QuantOutType, bfloat16_t, QuantScaleOutType, QuantScaleOutType,
                       Weight2Format != FORMAT_ND, true, L1_TILE_M_256, IsShared, !IsShared, false>(
            CombineQuantMode, TopkWeightsPrefetch, state.problemShape, gmmAddrInfo, startBlockIdx_, blockJob, false,
            rowOffsetInExpert, nullptr, activationOutputDivisor_, expertTokenCount);
    }
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::ProcessSharedExpertGmm1Loop(
    GMMAddrInfo& sharedGmm1AddrInfo, ExpertLoopState& sharedGmm1State, int32_t& vecSetSyncCom)
{
    for (uint32_t sharedIdx = 0; sharedIdx < sharedExpertNum_; sharedIdx++) {
        UpdateExpertLoopState(sharedGmm1State, sharedIdx, m_);
        UpdateSharedGlobalBuffer<AddrUpdateMode::GMM1>(sharedGmm1AddrInfo, sharedGmm1State);
        GroupMatmulWithActivationQuant<true>(sharedGmm1AddrInfo, sharedGmm1State, sharedIdx, vecSetSyncCom);
    }
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::ProcessSharedExpertGmm1(
    Gmm1ActivationSync& sharedGmm1ActivationSync)
{
    const auto& workspace = params_.workspace.layout;
    const auto& buffer = params_.workspace.base;
    sharedEpilogueOp_.Init({.yGmAddr = workspace.shared.gmm2Input.data.get_ptr(buffer),
                            .yScaleGmAddr = workspace.shared.gmm2Input.scale.get_ptr(buffer),
                            .clampLimit = params_.tilingData->clampLimit,
                            .actMode = params_.tilingData->actMode,
                            .actSubMode = params_.tilingData->actSubMode,
                            .activationAlpha = params_.tilingData->activationAlpha,
                            .activationBeta = params_.tilingData->activationBeta});

    GMMAddrInfo sharedGmm1AddrInfo{};
    if constexpr (MoeQuantConfig::AXW_MODE == AxWMode::A8W4) {
        sharedGmm1AddrInfo.gmm1ActivationSync = &sharedGmm1ActivationSync;
    }
    ExpertLoopState sharedGmm1State = CreateExpertLoopState(commonConfig_);
    int32_t vecSetSyncCom = 0;
    if constexpr (MoeQuantConfig::AXW_MODE == AxWMode::A8W4) {
        if (g_coreType == AscendC::AIC || GetSubBlockIdx() == 0U) {
            typename A8W4Config::BlockContext::Block block(params_.tilingData->a8w4L1Layout);
            blockContext_ = {&block};
            ProcessSharedExpertGmm1Loop(sharedGmm1AddrInfo, sharedGmm1State, vecSetSyncCom);
            blockContext_ = {};
        } else {
            ProcessSharedExpertGmm1Loop(sharedGmm1AddrInfo, sharedGmm1State, vecSetSyncCom);
        }
    } else {
        ProcessSharedExpertGmm1Loop(sharedGmm1AddrInfo, sharedGmm1State, vecSetSyncCom);
    }
    Gmm1UbActivationSync::EndSync(vecSetSyncCom, gmm1PingPongIdx_);
    gmm1PingPongIdx_ = 0U;
    startBlockIdx_ = 0; // 共享专家GMM1修改了startBlockIdx_，重置给GMM1使用
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::ProcessSharedExpertGmm2Loop(
    GMMAddrInfo& sharedGmm2AddrInfo, ExpertLoopState& sharedGmm2State)
{
    for (uint32_t sharedIdx = 0; sharedIdx < sharedExpertNum_; sharedIdx++) {
        UpdateExpertLoopState(sharedGmm2State, sharedIdx, m_);
        UpdateSharedGlobalBuffer<AddrUpdateMode::GMM2>(sharedGmm2AddrInfo, sharedGmm2State);
        GroupMatmulWithCombine<true>(sharedGmm2AddrInfo, sharedGmm2State,
                                     static_cast<uint32_t>(Get<M_VALUE>(sharedGmm2State.problemShape)));
    }
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::ProcessSharedExpertGmm2()
{
    GMMAddrInfo sharedGmm2AddrInfo{};
    ExpertLoopState sharedGmm2State = CreateExpertLoopState(commonConfig_);
    if constexpr (MoeQuantConfig::AXW_MODE == AxWMode::A8W4) {
        if (g_coreType == AscendC::AIC || GetSubBlockIdx() == 0U) {
            typename A8W4Config::BlockContext::Block block(params_.tilingData->a8w4L1Layout);
            blockContext_ = {&block};
            ProcessSharedExpertGmm2Loop(sharedGmm2AddrInfo, sharedGmm2State);
            blockContext_ = {};
        } else {
            ProcessSharedExpertGmm2Loop(sharedGmm2AddrInfo, sharedGmm2State);
        }
    } else {
        ProcessSharedExpertGmm2Loop(sharedGmm2AddrInfo, sharedGmm2State);
    }
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::PrepareWithoutSharedExpert()
{
    const AivJobContext routeJob{aivCoreIdx_, blockAivNum_};
    if constexpr (g_coreType == AIV) {
        ResetState();
        ComputeExpertRouteIndices(routeJob);
        // 同一 MTE3 队列上的清零、index 和 count 写回完成后，再允许 owner 提交通信。
        SyncInterArrive<PIPE_MTE3>(ALL_AIV_BARRIER_EVENT);
        SyncInterWait<PIPE_S>(ALL_AIV_BARRIER_EVENT);
        if (subBlockIdx_ == 1U) {
            // 每个 owner 持有其对端通道，直到本轮 Dispatch 和 Combine 结束。
            SendExpertRouteIndices({blockIdx_, blockNum_});
        }
    }
    AllCoreBarrier(); // AIC 等待同步标志清零完成

    if constexpr (g_coreType == AIV) {
        // 所有物理 AIV 在跨卡同步前完成各自 token 分片的量化。
        DispatchPrepareBuffInit();
        QuantizeLocalTokensToRelay();
        // Server Combine 需要各目标 Server 的路由位图及有效 token 数量。
        if (IsCombineServerDedupEnabled()) {
            PrepareDispatchRelayBitmaps(routeJob);
        }
        AllVectorBarrier(); // 全部量化记录、索引和计数均已写回。
        if (subBlockIdx_ == 1U) {
            PublishRoutesAndSendDispatchTokens();
        }
    }
}

/* 全部 AIV 清理本轮状态，并量化各自负责的本卡输入。 */
template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::PrepareSharedExpertInput()
{
    ResetState();
    PipeFence<PIPE_MTE3, PIPE_MTE2, SYNC_EVENT_ID3>(); // 清零搬出读完 UB 后，允许量化搬入覆盖。
    DispatchPrepareBuffInit();
    QuantizeLocalTokensToRelay();
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::PrepareWithSharedExpert(
    Gmm1ActivationSync& sharedGmm1ActivationSync)
{
    const AivJobContext routeJob{blockIdx_, blockNum_};
    if constexpr (g_coreType == AIV) {
        PrepareSharedExpertInput();
        SyncInterArrive<PIPE_MTE3>(TOKEN_DATA_READY_FLAG); // 本核量化写回后到达，空任务核也参与。
    }

    if constexpr (g_coreType == AIC) {
        // AIC：共享 GMM1 计算。
        SyncIntraWait<PIPE_MTE2>(INPUT_PREPARE_DONE_FLAG); // 等 AIV0 确认全体量化完成，再读取输入。
        PipeNotify<PIPE_MTE2, PIPE_S>(SYNC_EVENT_ID3);     // 记录输入就绪，也承接全体清零完成条件。
        ProcessSharedExpertGmm1(sharedGmm1ActivationSync);
        PipeWait<PIPE_MTE2, PIPE_S>(SYNC_EVENT_ID3); // 后续 Scalar 读 countsReady 前，确认本轮已清零。
    } else if (subBlockIdx_ == 0U) {
        // AIV0：共享 GMM1 的权重转换或激活。
        SyncInterWait<PIPE_MTE3>(TOKEN_DATA_READY_FLAG);     // 等全体量化写回，约束后续输入通知。
        SyncIntraArrive<PIPE_MTE3>(INPUT_PREPARE_DONE_FLAG); // 放行配对 AIC 的 MTE2 输入读取。
        if constexpr (MoeQuantConfig::AXW_MODE == AxWMode::A8W4) {
            PipeFence<PIPE_MTE3, PIPE_MTE2, SYNC_EVENT_ID3>(); // 量化搬出读完 UB 后，允许权重搬入。
        } else {
            PipeFence<PIPE_MTE3, PIPE_V, SYNC_EVENT_ID3>(); // 量化搬出读完 UB 后，允许激活写入。
        }
        SyncInterArrive<PIPE_MTE3>(EXPERT_ROUTE_READY_FLAG); // AIV0 无 index 任务，提前到达。
        ProcessSharedExpertGmm1(sharedGmm1ActivationSync);
        SyncInterWait<PIPE_MTE3>(EXPERT_ROUTE_READY_FLAG); // 等 index 完成；等待延至共享计算之后。
    } else {
        // AIV1：生成路由索引、建表，随后执行 A8W4 共享激活。
        PipeFence<PIPE_MTE3, PIPE_V, SYNC_EVENT_ID3>(); // index 写 UB 前，等量化搬出读完。
        ComputeExpertRouteIndices(routeJob);
        SyncInterWait<PIPE_MTE3>(TOKEN_DATA_READY_FLAG);     // 等全体量化完成，随后发布 index 就绪。
        SyncInterArrive<PIPE_MTE3>(EXPERT_ROUTE_READY_FLAG); // 本核 index/count 写回后发布就绪。
        SyncInterWait<PIPE_S>(EXPERT_ROUTE_READY_FLAG);      // 提交通信前，等全部 index/count 写回。
        SendExpertRouteIndices(routeJob);
        PublishRoutesAndSendDispatchTokens();
        if (IsCombineServerDedupEnabled()) {
            PrepareDispatchRelayBitmaps(routeJob);
            if constexpr (MoeQuantConfig::AXW_MODE == AxWMode::A8W4) {
                PipeFence<PIPE_MTE3, PIPE_MTE2, SYNC_EVENT_ID3>(); // 激活搬入覆盖 UB 前，等位图搬出读完。
            }
        }
        ProcessSharedExpertGmm1(sharedGmm1ActivationSync);
    }

    if constexpr (g_coreType == AIV) {
        AllVectorBarrier(); // 共享 GMM1 和中继位图均已完成，可复用准备阶段的 UB。
    }
}

/* 中继阶段由 AIV0 建表并归约，AIV1 等待各 Server 归约完成后回传。 */
template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::ProcessCombineRelay()
{
    if (subBlockIdx_ == 0U) {
        if constexpr (MoeQuantConfig::AXW_MODE != AxWMode::A8W8) {
            // 无建表任务或空列表也会直接由 Scalar 缓存 count，先完成 Prologue 的旧 UB 访问。
            PipeFence<PIPE_V, PIPE_S, SYNC_EVENT_ID2>();
        }
        BuildServerCombineLists();
        ReduceRelayContributions();
    } else {
        SendServerCombineResults();
    }
}

template <TemplateMegaMoeLayeredTypeClass>
template <typename Wave>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::ProcessWave(Wave& wave)
{
    int64_t oriOverflowMode = GetCtrlSpr<OVERFLOW_MODE_CTRL, OVERFLOW_MODE_CTRL>();
    SetCtrlSpr<OVERFLOW_MODE_CTRL, OVERFLOW_MODE_CTRL>(0);
    Gmm1ActivationSync sharedGmm1ActivationSync(1U, GmmEventPair::SHARED_GMM1);
    if constexpr (g_coreType == AIV) {
        roundEpoch_ = AdvanceRankSyncRound();
    }
    if (sharedExpertNum_ > 0) {
        PrepareWithSharedExpert(sharedGmm1ActivationSync);
    } else {
        PrepareWithoutSharedExpert();
    }

    // URMA Layered 的 A8W8、A4W4 和 A8W4 共用同一专家 Wave 状态机。
    Gmm1ActivationSync gmm1ActivationSync(MoeQuantConfig::AXW_MODE == AxWMode::A8W4 ? 1U : 0U, GmmEventPair::MOE_GMM1);
    wave.ProcessMoeExpertWave(gmm1ActivationSync);

    if constexpr (g_coreType == AIC) {
        if (sharedExpertNum_ > 0) {
            sharedGmm1ActivationSync.EndSync();
            ProcessSharedExpertGmm2();
        }
    } else {
        if (IsCombineServerDedupEnabled()) {
            ProcessCombineRelay();
        }
        SyncInterArrive<PIPE_MTE3>(COMBINE_COMM_DONE_FLAG);
        if constexpr (MoeQuantConfig::AXW_MODE != AxWMode::A8W8) {
            if (subBlockIdx_ == 0U && sharedExpertNum_ > 0) {
                // AIV0 在本卡结果会合期间处理共享 GMM2 权重，前后两阶段复用同一块 UB。
                PipeFence<PIPE_MTE3, PIPE_MTE2, SYNC_EVENT_ID3>();
                PipeFence<PIPE_MTE3, PIPE_V, SYNC_EVENT_ID3>();
                ProcessSharedExpertGmm2();
                PipeFence<PIPE_MTE3, PIPE_MTE2, SYNC_EVENT_ID3>();
                PipeFence<PIPE_MTE3, PIPE_V, SYNC_EVENT_ID3>();
            }
        }
        SyncInterWait<PIPE_S>(COMBINE_COMM_DONE_FLAG);
        if (subBlockIdx_ == 1U) {
            PublishOwnedEpoch(LAYERED_RESULT_EPOCH_OFFSET);
        }
        Unpermute();
    }

    sharedGmm1ActivationSync.EndSync();
    gmm1ActivationSync.EndSync();
    ReleaseCommunicationWindow();
    SetCtrlSpr<OVERFLOW_MODE_CTRL, OVERFLOW_MODE_CTRL>(oriOverflowMode);
}

#endif

} // namespace MegaMoeImpl

#if defined(ENABLE_MEGA_MOE_LAYERED_KERNEL)
#include "stage/layered/mega_moe_layered_gmm_arch35.h"
#include "stage/layered/mega_moe_layered_sync_arch35.h"
#include "../arch35_92/stage/layered/mega_moe_layered_dispatch.h"
#include "../arch35_92/stage/layered/mega_moe_layered_route_index.h"
#include "../arch35_92/stage/layered/mega_moe_layered_combine.h"
#include "../arch35_92/stage/layered/mega_moe_layered_combine_relay.h"
#include "../arch35_92/stage/layered/mega_moe_layered_unpermute.h"
#include "stage/layered/mega_moe_layered_unpermute_arch35.h"
#endif

#undef TemplateMegaMoeLayeredTypeClass
#undef TemplateMegaMoeLayeredTypeFunc
#endif
