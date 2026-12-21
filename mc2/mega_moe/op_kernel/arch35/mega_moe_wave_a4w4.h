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
 * \file mega_moe_wave_a4w4.h
 * \brief MegaMoe A4W4 动态 Wave 调度
 */

#ifndef MEGA_MOE_WAVE_A4W4_H
#define MEGA_MOE_WAVE_A4W4_H

#include "../arch35_92/common/mega_moe_utils.h"
#include "mega_moe_arch35.h"

namespace MegaMoeImpl {

#define TemplateMegaMoeA4W4WaveTypeClass \
    typename XType, typename OutputType, typename TopkWeightsType, typename MoeWeightType, int32_t MoeQuantMode, \
        typename SharedWeightType, int32_t SharedQuantMode, int32_t MoeWeight1Format, int32_t MoeWeight2Format, \
        int32_t SharedWeight1Format, int32_t SharedWeight2Format
#define TemplateMegaMoeA4W4WaveTypeFunc \
    XType, OutputType, TopkWeightsType, MoeWeightType, MoeQuantMode, SharedWeightType, SharedQuantMode, \
        MoeWeight1Format, MoeWeight2Format, SharedWeight1Format, SharedWeight2Format

template <TemplateMegaMoeA4W4WaveTypeClass>
class MegaMoeA4W4Wave : public MegaMoe<TemplateMegaMoeA4W4WaveTypeFunc> {
private:
    using MegaMoeBase = MegaMoe<TemplateMegaMoeA4W4WaveTypeFunc>;
    friend MegaMoeBase;

public:
    using MegaMoeBase::Init;
    __aicore__ inline void Process();

private:
    using MoeQuantConfig = typename MegaMoeBase::MoeQuantConfig;
    using ActivationType = typename MegaMoeBase::ActivationType;
    using QuantScaleOutType = typename MoeQuantConfig::QuantScaleType;
    using Gmm1Config =
        GmmKernel::Config<false, typename MoeQuantConfig::QuantOutType, typename MoeQuantConfig::QuantOutType,
                          bfloat16_t, typename MoeQuantConfig::QuantScaleType, typename MoeQuantConfig::QuantScaleType,
                          MoeWeight1Format != FORMAT_ND, false, false, true>;
    using Gmm1Context = typename Gmm1Config::MmadContext;

    static constexpr uint32_t GMM1_TILE_M = MegaMoeBase::GMM1_TILE_M;

    using MegaMoeBase::DispatchBuffInit;
    using MegaMoeBase::InitMoeRingReuseBuffers;
    using MegaMoeBase::PrepareW4MoeCountAndDedupTables;
    using MegaMoeBase::InitW4MoeCombineBuffers;
    using MegaMoeBase::ReloadDispatchCumsumRange;
    using MegaMoeBase::EnterSteadyDispatch;
    using MegaMoeBase::RunGmm2CombineForExpert;
    using MegaMoeBase::exceptionDump_;
    using MegaMoeBase::gmmLoopCount_;
    using MegaMoeBase::commonConfig_;
    using MegaMoeBase::countWorkspace_;
    using MegaMoeBase::epilogueOp_;
    using MegaMoeBase::gmmExecutionConfig_;
    using MegaMoeBase::mGroupsPerWave_;
    using MegaMoeBase::moeWeightTensorListAddrs_;
    using MegaMoeBase::params_;
    using MegaMoeBase::startBlockIdx_;
    using MegaMoeBase::tokenDispatchConfig_;
    using MegaMoeBase::tokenDispatchScratch_;
    using MegaMoeBase::waveCombineScratch_;
    using MegaMoeBase::waveCombineDedupScratch_;
    using MegaMoeBase::syncWorkspaceLayout_;

    __aicore__ inline bool IsPositionWithinWave(const ExpertTokenPosition& position, uint32_t waveMGroupCount) const
    {
        return position.expertIdx < commonConfig_.moeExpertPerRank && waveMGroupCount < mGroupsPerWave_;
    }

    __aicore__ inline void RunGmm1ActivationForExpert(ExpertLoopState& state, GMMAddrInfo& gmmAddrInfo,
                                                      GmmRuntimeState& runtimeState, uint32_t tokenStartIndexInExpert,
                                                      uint32_t sliceTokenCount, Gmm1Context& context);
    __aicore__ inline ExpertTokenPosition DispatchFirstWave();
    __aicore__ inline void DispatchNextWave(ExpertTokenPosition& dispatchPosition);
    __aicore__ inline ExpertTokenRange ProcessNextDispatchAndCurrentGmm1(
        const ExpertTokenPosition& waveBeginPosition, ExpertTokenPosition& dispatchPosition, ExpertLoopState& gmm1State,
        GMMAddrInfo& gmm1AddrInfo, GmmRuntimeState& runtimeState, uint32_t gmm1TilesPerMGroup,
        bool shouldDispatchNextWave);
    __aicore__ inline void ProcessCurrentWaveGmm2Loop(const ExpertTokenRange& waveRange, ExpertLoopState& gmm2State,
                                                      GMMAddrInfo& gmm2AddrInfo,
                                                      WaveCombineBufferConfig& combineBufferConfig,
                                                      uint32_t& combineRowSequence,
                                                      const typename MegaMoeBase::A8W4BlockContext& context);
    __aicore__ inline bool TryProcessCurrentWaveGmm2(const ExpertTokenRange& waveRange, ExpertLoopState& gmm2State,
                                                     GMMAddrInfo& gmm2AddrInfo,
                                                     WaveCombineBufferConfig& combineBufferConfig,
                                                     uint32_t& combineRowSequence);
    __aicore__ inline void SyncBeforeMoeExpertStages();
    __aicore__ inline void ProcessMoeExpertStages(Gmm1ActivationSync& gmm1ActivationSync,
                                                  Gmm2CombineSync& gmm2CombineSync, TailBalanceDrainState& tailDrain);
};

// A4W4 的 GMM1 使用 generic kernel，Activation 将中间结果提升为 FP8 后供 GMM2 使用。
template <TemplateMegaMoeA4W4WaveTypeClass>
__aicore__ inline void MegaMoeA4W4Wave<TemplateMegaMoeA4W4WaveTypeFunc>::RunGmm1ActivationForExpert(
    ExpertLoopState& state, GMMAddrInfo& gmmAddrInfo, GmmRuntimeState& runtimeState, uint32_t tokenStartIndexInExpert,
    uint32_t sliceTokenCount, Gmm1Context& context)
{
    const auto& workspace = params_.workspace.layout;
    const auto& buffer = params_.workspace.base;
    const bool TopkWeightsPrefetch = params_.tilingData->isTopkWeightsPrefetch;
    UpdateMoeExpertGmm1GlobalBuffer<typename MoeQuantConfig::QuantStorageType, MoeWeightType,
                                    typename MoeQuantConfig::ActivationQuantOutType,
                                    typename MoeQuantConfig::QuantScaleType, MoeQuantConfig::A_ELEMS_PER_BYTE, false>(
        TopkWeightsPrefetch, gmmExecutionConfig_, syncWorkspaceLayout_, workspace, buffer, moeWeightTensorListAddrs_,
        epilogueOp_, gmmAddrInfo, state, commonConfig_.gmm1OutputDim / commonConfig_.activationOutputDivisor,
        tokenStartIndexInExpert);
    ProblemShape sliceProblemShape = state.problemShape;
    Get<M_VALUE>(sliceProblemShape) = sliceTokenCount;
    // 仅允许完整专家绕过 L2，MMAD 还会检查单 M tile 和搬入对齐。
    // 输出总宽度与 N tile 对齐，保证门控拼接时 gate/up 两段起点对齐。
    const bool allowWeightL2Bypass = tokenStartIndexInExpert == 0U &&
                                     sliceTokenCount == static_cast<uint32_t>(Get<M_VALUE>(state.problemShape)) &&
                                     commonConfig_.gmm1OutputDim % L1_TILE_N == 0U;
    RunGmm1Generic<typename MoeQuantConfig::QuantOutType, typename MoeQuantConfig::ActivationQuantOutType,
                   typename MoeQuantConfig::QuantOutType, bfloat16_t, typename MoeQuantConfig::QuantScaleType,
                   typename MoeQuantConfig::QuantScaleType, MoeWeight1Format != FORMAT_ND, GMM1_TILE_M, false, true>(
        TopkWeightsPrefetch, epilogueOp_, params_, sliceProblemShape, gmmAddrInfo, runtimeState.startBlockIdx,
        runtimeState.vecSetSyncCom, gmmExecutionConfig_.blockJob,
        static_cast<uint32_t>(state.globalTokenStartIndex) + tokenStartIndexInExpert, state.expertIdx,
        runtimeState.pingpongIdx, commonConfig_.activationOutputDivisor, allowWeightL2Bypass, &context);
}

template <TemplateMegaMoeA4W4WaveTypeClass>
__aicore__ inline ExpertTokenPosition MegaMoeA4W4Wave<TemplateMegaMoeA4W4WaveTypeFunc>::DispatchFirstWave()
{
    const auto& workspace = params_.workspace.layout;
    const auto& buffer = params_.workspace.base;
    ExpertTokenPosition dispatchPosition{};
    // 启动阶段：GMM1 开始消费输入前，由 AIV1 先 Dispatch 第一个完整 Wave。
    if constexpr (g_coreType == AIV) {
        if (MegaMoeHardwarePolicy::GetSubBlockIdx() != 1U) {
            return dispatchPosition;
        }
        ExpertTokenRange firstDispatchRange{dispatchPosition, dispatchPosition};
        ExpertTokenPosition plannedDispatchPosition = dispatchPosition;
        uint32_t firstDispatchWaveMGroupCount = 0U;
        while (IsPositionWithinWave(plannedDispatchPosition, firstDispatchWaveMGroupCount)) {
            ExpertTokenRange nextDispatchRange = PlanNextExpertTokenRangeInWave<GMM1_TILE_M>(
                workspace.routing.recvCounts.get_ptr(buffer), countWorkspace_, commonConfig_.moeExpertPerRank,
                mGroupsPerWave_, firstDispatchWaveMGroupCount, plannedDispatchPosition);
            plannedDispatchPosition = nextDispatchRange.end;
            firstDispatchRange.end = nextDispatchRange.end;
        }
        // count-table 准备刚完成，UB prefix 仍有效；首 WAVE 无需从 GM 备份重复恢复。
        DispatchTokenRange<ActivationType, QuantScaleOutType, GMM1_TILE_M>(
            params_.tilingData->isTopkWeightsPrefetch, params_.tilingData->topkIndexTypeBytes, tokenDispatchConfig_,
            commonConfig_, gmmExecutionConfig_.blockJob, syncWorkspaceLayout_, params_, g_winRankAddr_,
            tokenDispatchScratch_, firstDispatchRange);
        // 首 WAVE 的全部数据和 ready flag 发布完成后，再提交 Dispatch 进度。
        dispatchPosition = plannedDispatchPosition;
    }
    return dispatchPosition;
}

template <TemplateMegaMoeA4W4WaveTypeClass>
__aicore__ inline void MegaMoeA4W4Wave<TemplateMegaMoeA4W4WaveTypeFunc>::DispatchNextWave(
    ExpertTokenPosition& dispatchPosition)
{
    if constexpr (g_coreType == AIV) {
        const auto& workspace = params_.workspace;
        ExpertTokenRange waveRange{dispatchPosition, dispatchPosition};
        uint32_t nextDispatchWaveMGroupCount = 0U;
        while (IsPositionWithinWave(waveRange.end, nextDispatchWaveMGroupCount)) {
            const auto expertRange = PlanNextExpertTokenRangeInWave<GMM1_TILE_M>(
                workspace.layout.routing.recvCounts.get_ptr(workspace.base), countWorkspace_,
                commonConfig_.moeExpertPerRank, mGroupsPerWave_, nextDispatchWaveMGroupCount, waveRange.end);
            waveRange.end = expertRange.end;
        }
        if (waveRange.end.globalTokenIndex > waveRange.begin.globalTokenIndex) {
            const uint32_t lastExpertIdx =
                waveRange.end.tokenIndexInExpert == 0U ? waveRange.end.expertIdx - 1U : waveRange.end.expertIdx;
            // 整轮恢复前缀并连续分核，ready 仍由底层按专家内 M 行组发布。
            ReloadDispatchCumsumRange(waveRange.begin.expertIdx, lastExpertIdx);
            DispatchTokenRange<ActivationType, QuantScaleOutType, GMM1_TILE_M>(
                params_.tilingData->isTopkWeightsPrefetch, params_.tilingData->topkIndexTypeBytes, tokenDispatchConfig_,
                commonConfig_, gmmExecutionConfig_.blockJob, syncWorkspaceLayout_, params_, g_winRankAddr_,
                tokenDispatchScratch_, waveRange);
        }
        // 搬运完成后提交进度；仅跳过空专家时也需推进到规划末尾。
        dispatchPosition = waveRange.end;
    }
}

template <TemplateMegaMoeA4W4WaveTypeClass>
__aicore__ inline ExpertTokenRange MegaMoeA4W4Wave<TemplateMegaMoeA4W4WaveTypeFunc>::ProcessNextDispatchAndCurrentGmm1(
    const ExpertTokenPosition& waveBeginPosition, ExpertTokenPosition& dispatchPosition, ExpertLoopState& gmm1State,
    GMMAddrInfo& gmm1AddrInfo, GmmRuntimeState& runtimeState, uint32_t gmm1TilesPerMGroup, bool shouldDispatchNextWave)
{
    // 波内复用 GMM1 的 L1 和事件，析构时归还给 GMM2。
    Gmm1Context context;
    ExpertTokenRange waveRange{waveBeginPosition, waveBeginPosition};
    uint32_t currentWaveMGroupCount = 0U;
    if (MegaMoeHardwarePolicy::GetSubBlockIdx() == 1U && shouldDispatchNextWave) {
        DispatchNextWave(dispatchPosition);
    }
    // AIV1 整轮发送，AIC/AIV0 独立推进当前计算；两侧在各自进入 GMM2 前完成本轮工作。
    while (IsPositionWithinWave(waveRange.end, currentWaveMGroupCount)) {
        if (waveRange.end.tokenIndexInExpert == 0U) {
            this->template PrepareGmmExpertState<true>(gmm1State, waveRange.end.expertIdx);
        }
        uint32_t expertTokenCount = static_cast<uint32_t>(Get<M_VALUE>(gmm1State.problemShape));
        uint32_t sliceTokenStartIndexInExpert = waveRange.end.tokenIndexInExpert;
        uint32_t sliceTokenCount = AdvanceExpertTokenPositionInWave<GMM1_TILE_M>(expertTokenCount, mGroupsPerWave_,
                                                                                 currentWaveMGroupCount, waveRange.end);
        if (sliceTokenCount != 0U) {
            const uint32_t problemTileCount = GetMGroupCountForRows(sliceTokenCount, GMM1_TILE_M) * gmm1TilesPerMGroup;
            const auto& blockJob = gmmExecutionConfig_.blockJob;
            if (MegaMoeHardwarePolicy::GetSubBlockIdx() == 1U) {
                // AIV1 不执行 GMM1/激活，只推进与 AIC、AIV0 一致的分核游标。
                runtimeState.startBlockIdx = (runtimeState.startBlockIdx + problemTileCount) % blockJob.totalJobs;
            } else if (!SkipProblemWithoutWorkOnAllRoles(problemTileCount, blockJob, runtimeState.startBlockIdx)) {
                RunGmm1ActivationForExpert(gmm1State, gmm1AddrInfo, runtimeState, sliceTokenStartIndexInExpert,
                                           sliceTokenCount, context);
            }
        }
    }
    if constexpr (g_coreType == AIV) {
        if (gmm1AddrInfo.activationStores != nullptr) {
            // GMM1 资源析构、GMM2 供权复用 UB 和事件前，收齐最后两个槽。
            RetireActivationStore(*gmm1AddrInfo.activationStores, runtimeState.pingpongIdx);
            RetireActivationStore(*gmm1AddrInfo.activationStores, 1U - runtimeState.pingpongIdx);
        }
    }
    return waveRange;
}

template <TemplateMegaMoeA4W4WaveTypeClass>
__aicore__ inline void MegaMoeA4W4Wave<TemplateMegaMoeA4W4WaveTypeFunc>::ProcessCurrentWaveGmm2Loop(
    const ExpertTokenRange& waveRange, ExpertLoopState& gmm2State, GMMAddrInfo& gmm2AddrInfo,
    WaveCombineBufferConfig& combineBufferConfig, uint32_t& combineRowSequence,
    const typename MegaMoeBase::A8W4BlockContext& context)
{
    const auto& blockJob = gmmExecutionConfig_.blockJob;
    bool usesTileBasedCombine = IsFullRowCombineEnabled(params_.tilingData->compute);
#if defined(ENABLE_MEGA_MOE_LAYERED_KERNEL)
    usesTileBasedCombine = usesTileBasedCombine && gmm2AddrInfo.fullMeshUrmaCombine == nullptr;
#endif
    const bool usesLinearGmm2Output = !params_.tilingData->compute.ring.gmm2;
    const uint32_t nTiles = Ops::Base::CeilDiv(commonConfig_.tokenHiddenDim, static_cast<uint32_t>(L1_TILE_N));
    uint32_t waveGmm2ExpertEndExclusive = waveRange.end.expertIdx + (waveRange.end.tokenIndexInExpert == 0U ? 0U : 1U);
    for (uint32_t expertIdx = waveRange.begin.expertIdx; expertIdx < waveGmm2ExpertEndExclusive; ++expertIdx) {
        uint32_t sliceTokenStartIndexInExpert =
            expertIdx == waveRange.begin.expertIdx ? waveRange.begin.tokenIndexInExpert : 0U;
        if (sliceTokenStartIndexInExpert == 0U) {
            this->template PrepareGmmExpertState<false>(gmm2State, expertIdx);
        }
        uint32_t expertTokenCount = static_cast<uint32_t>(Get<M_VALUE>(gmm2State.problemShape));
        uint32_t sliceTokenEndIndexInExpert =
            expertIdx == waveRange.end.expertIdx ? waveRange.end.tokenIndexInExpert : expertTokenCount;
        uint32_t sliceTokenCount = sliceTokenEndIndexInExpert - sliceTokenStartIndexInExpert;
        if (sliceTokenCount != 0U) {
            const uint32_t problemTileCount = GetMGroupCountForRows(sliceTokenCount, GMM1_TILE_M) * nTiles;
            // FullMesh URMA 按目标卡选择消费者，沿用 GMM2 tile 分工的路径可以提前跳过空任务。
            if (usesTileBasedCombine) {
                if (SkipProblemWithoutWorkOnAllRoles(problemTileCount, blockJob, startBlockIdx_)) {
                    continue;
                }
                const bool isAiv1 = MegaMoeHardwarePolicy::GetSubBlockIdx() == 1U;
                const uint32_t tailRows = (sliceTokenCount - 1U) % GMM1_TILE_M + 1U;
                if (isAiv1 && usesLinearGmm2Output && tailRows < nTiles) {
                    // 线性短尾可能有 tile 却无 token 行；环形消费者仍须参与消费计数。
                    GmmKernel::BlockScheduler scheduler(
                        {sliceTokenCount, commonConfig_.tokenHiddenDim, 0},
                        GmmKernel::BlockScheduler::Params{
                            asc::te::make_coord(static_cast<int64_t>(GMM1_TILE_M), static_cast<int64_t>(L1_TILE_N))});
                    const uint32_t firstTile =
                        (blockJob.jobIndex < startBlockIdx_ ? blockJob.jobIndex + blockJob.totalJobs :
                                                              blockJob.jobIndex) -
                        startBlockIdx_;
                    if (!GmmKernel::HasFullRowCombineWork(scheduler, firstTile, problemTileCount, blockJob.totalJobs,
                                                          nTiles)) {
                        startBlockIdx_ = (startBlockIdx_ + problemTileCount) % blockJob.totalJobs;
                        continue;
                    }
                }
            }
            uint64_t sliceGlobalEndIndex =
                static_cast<uint64_t>(gmm2State.globalTokenStartIndex) + sliceTokenEndIndexInExpert;
            bool isFinalCombine = waveRange.end.expertIdx >= commonConfig_.moeExpertPerRank &&
                                  sliceGlobalEndIndex >= waveRange.end.globalTokenIndex;
            // W4 的 GMM2/Combine 调度集中在基类，派生模板只负责提供当前专家 slice。
            RunGmm2CombineForExpert(gmm2State, gmm2AddrInfo, startBlockIdx_, sliceTokenStartIndexInExpert,
                                    sliceTokenCount, combineBufferConfig, combineRowSequence, isFinalCombine, context);
        }
    }
}

#if defined(ENABLE_MEGA_MOE_LAYERED_KERNEL)
__aicore__ inline bool InitWaveUrmaCombine(bool enabled, const __gm__ Mc2Aclnn::Mc2MoeContext* baseContext,
                                           const MoeStageCommonConfig& common, uint32_t blockNum, GMMAddrInfo& info,
                                           GmmKernel::ClosUrmaCombinePending& clos,
                                           GmmKernel::FullMeshUrmaCombinePending& fullMesh)
{
    if (!enabled) {
        return true;
    }
    const auto* context = reinterpret_cast<const __gm__ Mc2Aclnn::CommContextWithUrma*>(baseContext);
    const auto& urmaContext = context->urmaContext;
    if (urmaContext.writers < blockNum || urmaContext.peers + 1U != common.worldSize) {
        ascendc_assert(false, "URMA Combine context does not match this launch");
        return false;
    }
    const auto topology = urmaContext.topology;
    if (topology == Mc2Aclnn::UrmaTopology::FULL_MESH) {
        // AIC 和 AIV1 使用同一个消费计数目标。
        const uint32_t nTiles = Ops::Base::CeilDiv(common.tokenHiddenDim, static_cast<uint32_t>(L1_TILE_N));
        info.gmm2FullMeshConsumers = GmmKernel::GetFullMeshCombineConsumerCount(common.worldSize, blockNum, nTiles);
    }
    if constexpr (g_coreType == AIV) {
        if (MegaMoeHardwarePolicy::GetSubBlockIdx() != 1U) {
            return true;
        }
        if (topology == Mc2Aclnn::UrmaTopology::CLOS) {
            clos.context = &urmaContext;
            info.closUrmaCombine = &clos;
        } else {
            fullMesh.context = &urmaContext;
            info.fullMeshUrmaCombine = &fullMesh;
        }
    }
    return true;
}

__aicore__ inline void InitWaveUrmaCombineBuffers(const MoeStageCommonConfig& common, const GMMAddrInfo& info,
                                                  uint32_t blockNum)
{
    if (info.fullMeshUrmaCombine != nullptr) {
        GmmKernel::InitFullMeshCombineBuffers(common, info.gmm2FullMeshConsumers, blockNum, *info.fullMeshUrmaCombine);
    }
}

__aicore__ inline bool TryRetireWaveUrmaCombine(const GMMAddrInfo& info)
{
    if (info.closUrmaCombine != nullptr) {
        return GmmKernel::TryRetireClosUrmaCombine(*info.closUrmaCombine);
    }
    if (info.fullMeshUrmaCombine != nullptr) {
        return GmmKernel::TryRetireFullMeshUrmaCombine(*info.fullMeshUrmaCombine);
    }
    return true;
}
#endif

template <TemplateMegaMoeA4W4WaveTypeClass>
__aicore__ inline bool MegaMoeA4W4Wave<TemplateMegaMoeA4W4WaveTypeFunc>::TryProcessCurrentWaveGmm2(
    const ExpertTokenRange& waveRange, ExpertLoopState& gmm2State, GMMAddrInfo& gmm2AddrInfo,
    WaveCombineBufferConfig& combineBufferConfig, uint32_t& combineRowSequence)
{
#if defined(ENABLE_MEGA_MOE_LAYERED_KERNEL)
    // 上一轮尾批与本轮 Dispatch 重叠，等到完成后再回收 GMM2 的源槽。
    if (!TryRetireWaveUrmaCombine(gmm2AddrInfo)) {
        return false;
    }
#endif
    const uint8_t combineQuantMode = params_.tilingData->combineQuantMode;
    // 去重 combine：进 wave 前预挂事件（与函数尾的 Drain 配对，条件逐字一致）。
    if (combineQuantMode == COMBINE_NO_QUANT) {
        if (IsCombineDedupOn(params_.tilingData->compute.dedupMode)) {
            ArmWaveCombineDedupEvents();
        }
    }
    // GMM2 调度与 Combine 量化模式无关：统一按当前 WAVE 覆盖的专家 slice 顺序推进。
    using Config = GmmKernel::Config<true, typename MoeQuantConfig::ActivationQuantOutType, MoeWeightType, bfloat16_t,
                                     typename MoeQuantConfig::QuantScaleType, typename MoeQuantConfig::QuantScaleType>;
    if (g_coreType == AscendC::AIC || MegaMoeHardwarePolicy::GetSubBlockIdx() == 0U) {
        typename Config::BlockContext::Block block(params_.tilingData->a8w4L1Layout);
        ProcessCurrentWaveGmm2Loop(waveRange, gmm2State, gmm2AddrInfo, combineBufferConfig, combineRowSequence,
                                   {&block});
    } else {
        ProcessCurrentWaveGmm2Loop(waveRange, gmm2State, gmm2AddrInfo, combineBufferConfig, combineRowSequence, {});
    }
    if (combineQuantMode != COMBINE_NO_QUANT) {
        DrainCombineRowBuffers(combineRowSequence, combineBufferConfig.rowBufferCount);
    } else if (IsCombineDedupOn(params_.tilingData->compute.dedupMode)) {
        DrainCombineRowBuffersDedup(combineRowSequence, combineBufferConfig.rowBufferCount);
    }
#if defined(ENABLE_MEGA_MOE_LAYERED_KERNEL)
    if (gmm2AddrInfo.fullMeshUrmaCombine != nullptr) {
        return GmmKernel::TryFlushFullMeshBatches(commonConfig_, *gmm2AddrInfo.fullMeshUrmaCombine);
    }
#endif
    return true;
}

// 由 arch35 在 AIV0 上调用：等待输入准备或共享计算的搬出完成，再由 MoE 复用 UB。
template <TemplateMegaMoeA4W4WaveTypeClass>
__aicore__ inline void MegaMoeA4W4Wave<TemplateMegaMoeA4W4WaveTypeFunc>::SyncBeforeMoeExpertStages()
{
    if (params_.tilingData->isTopkWeightsPrefetch) {
        // topk 权重在激活量化阶段同步计算时，从 GM 搬入 GMM1 结果，MTE2 写 UB 前等待前序搬出完成。
        PipeFence<PIPE_MTE3, PIPE_MTE2, SYNC_EVENT_ID3>();
    } else {
        // 直接 UB 激活由 Vector 写入中间值，需等待前序搬出完成。
        PipeFence<PIPE_MTE3, PIPE_V, SYNC_EVENT_ID3>();
    }
}

/*
 * 按专家顺序将 token 划分为连续 Wave。Wave 以 256 行 M group 为单位，根据 GMM1 的 N tile 数
 * 控制总负载；空间不足时可在专家内部切分，但同一 Wave 的 GMM1 和 GMM2 始终处理相同的 token 范围。
 *
 * 普通路径由 AIV1 在首个 Combine 前分发三个 Wave，随后每轮最多补发一个下一 Wave，再消费当前 Wave。
 * 各轮 Dispatch 按完整 Wave 一次分核，AIC/AIV0 独立执行当前 Wave 的 GMM1/激活和 GMM2。
 * 去重、量化等其他协议保留原来的预取轮数；ready 和环形复用检查仍沿用底层实现。
 */
template <TemplateMegaMoeA4W4WaveTypeClass>
__aicore__ inline void MegaMoeA4W4Wave<TemplateMegaMoeA4W4WaveTypeFunc>::ProcessMoeExpertStages(
    Gmm1ActivationSync& gmm1ActivationSync, Gmm2CombineSync& gmm2CombineSync, TailBalanceDrainState& tailDrain)
{
    const uint8_t combineQuantMode = params_.tilingData->combineQuantMode;
    const bool topkWeightsPrefetch = params_.tilingData->isTopkWeightsPrefetch;
    // GMM1/GMM2 交错流水只记录一次阶段入口，各 Wave 完成轮次由独立计数记录。
    exceptionDump_.UpdateStage(MegaMoeImpl::Stage::MOE_GMM1_ACTIVATION);
    uint64_t gmm1Count = 0U;
    uint64_t gmm2Count = 0U;
    DispatchBuffInit();
    PrepareW4MoeCountAndDedupTables(tailDrain);
    WaveCombineBufferConfig combineBufferConfig = InitW4MoeCombineBuffers(combineQuantMode);
    uint32_t combineRowSequence = 0U;

    ExpertLoopState gmm1State = CreateExpertLoopState(commonConfig_);
    ExpertLoopState gmm2State = CreateExpertLoopState(commonConfig_);
    GMMAddrInfo gmm1AddrInfo{};
    GMMAddrInfo gmm2AddrInfo{};
    InitMoeRingReuseBuffers(gmm1AddrInfo);
    InitMoeRingReuseBuffers(gmm2AddrInfo);
#if defined(ENABLE_MEGA_MOE_LAYERED_KERNEL)
    GmmKernel::ClosUrmaCombinePending closUrmaCombine{};
    GmmKernel::FullMeshUrmaCombinePending fullMeshUrmaCombine{};
    if (!InitWaveUrmaCombine(params_.tilingData->enableUrmaCombine, this->mc2Context_, commonConfig_,
                             countWorkspace_.blockNum, gmm2AddrInfo, closUrmaCombine, fullMeshUrmaCombine)) {
        return;
    }
#endif
    ActivationStorePipeline activationStores{};
    if (g_coreType == AIV && MegaMoeHardwarePolicy::GetSubBlockIdx() == 0U && !topkWeightsPrefetch) {
        gmm1AddrInfo.activationStores = &activationStores;
    }
    if (topkWeightsPrefetch) {
        gmm1AddrInfo.gmm1ActivationSync = &gmm1ActivationSync;
    }
    if (combineQuantMode == COMBINE_NO_QUANT) {
        // combine 去重开时不挂握手对象：W4 路径的握手启用位在非量化 combine 下为真
        // （见 gmm2_combine.h 对编译器问题的说明），AIC 是否真握手靠这里挂/不挂 + mmad 处判空决定；
        // 去重开时 AIV1 不做逐 tile 消费，挂上 AIC 会死等 credit。
        if (!IsCombineDedupOn(params_.tilingData->compute.dedupMode)) {
            gmm2AddrInfo.gmm2CombineSync = &gmm2CombineSync;
        }
    }

    // 同一 Block 内绑定的 1C2V 各自持有分核游标，按相同调用顺序推进并始终保持一致；
    // MoE GMM1 与 GMM2 沿用该游标持续滚动。
    int32_t vecSetSyncCom = 0;
    uint16_t gmm1PingPongIdx = 0U;
    GmmRuntimeState gmm1RuntimeState{startBlockIdx_, vecSetSyncCom, gmm1PingPongIdx};

    const uint32_t gmm1TilesPerMGroup =
        Ops::Base::CeilDiv(commonConfig_.gmm1OutputDim, static_cast<uint32_t>(L1_TILE_N));

    ExpertTokenPosition dispatchPosition = DispatchFirstWave();
    EnterSteadyDispatch();
    const bool startupPrefetch =
        IsFullRowCombineEnabled(params_.tilingData->compute) && params_.tilingData->compute.dedupMode == 0;
    if (MegaMoeHardwarePolicy::GetSubBlockIdx() == 1U && startupPrefetch) {
        for (uint32_t wave = 1U; wave < WAVE_STARTUP_DISPATCH_COUNT; ++wave) {
            DispatchNextWave(dispatchPosition);
        }
    }
#if defined(ENABLE_MEGA_MOE_LAYERED_KERNEL)
    // 启动 Dispatch 结束后，FullMesh Combine 才能复用这段 UB。
    InitWaveUrmaCombineBuffers(commonConfig_, gmm2AddrInfo, countWorkspace_.blockNum);
#endif
    ExpertTokenPosition gmm1Position{};
    const bool considerTail = this->UseBalancedTailRotation();
    Gmm1TailRotation::WaveHistory tailHistory{};
    while (gmm1Position.expertIdx < commonConfig_.moeExpertPerRank) {
        const uint32_t shift =
            considerTail ? this->Gmm1TailShift(tailHistory, gmm1Position, mGroupsPerWave_, gmm1TilesPerMGroup) : 0U;
        startBlockIdx_ = Gmm1TailRotation::AdvanceCore(startBlockIdx_, shift, countWorkspace_.blockNum);
        ExpertTokenRange waveRange =
            ProcessNextDispatchAndCurrentGmm1(gmm1Position, dispatchPosition, gmm1State, gmm1AddrInfo, gmm1RuntimeState,
                                              gmm1TilesPerMGroup, !startupPrefetch || gmm1Count != 0U);
        // GMM2 前恢复原调度游标，AIV1 跳过 GMM1 的路径也需要恢复。
        startBlockIdx_ = Gmm1TailRotation::RestoreCore(startBlockIdx_, shift, countWorkspace_.blockNum);
        gmm1Position = waveRange.end;
        UpdateGmmLoopCount(gmmLoopCount_, LoopCountIndex::GMM1, ++gmm1Count);
        if (!TryProcessCurrentWaveGmm2(waveRange, gmm2State, gmm2AddrInfo, combineBufferConfig, combineRowSequence)) {
            return;
        }
        UpdateGmmLoopCount(gmmLoopCount_, LoopCountIndex::GMM2, ++gmm2Count);
    }

#if defined(ENABLE_MEGA_MOE_LAYERED_KERNEL)
    if (!TryRetireWaveUrmaCombine(gmm2AddrInfo)) {
        return;
    }
#endif
    if (!topkWeightsPrefetch) {
        Gmm1UbActivationSync::EndSync(gmm1RuntimeState.vecSetSyncCom, gmm1RuntimeState.pingpongIdx);
    }
}

template <TemplateMegaMoeA4W4WaveTypeClass>
__aicore__ inline void MegaMoeA4W4Wave<TemplateMegaMoeA4W4WaveTypeFunc>::Process()
{
    this->ProcessWave(*this);
}

} // namespace MegaMoeImpl

#undef TemplateMegaMoeA4W4WaveTypeClass
#undef TemplateMegaMoeA4W4WaveTypeFunc

#endif
