/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MEGA_MOE_LAYERED_WAVE_ARCH35_H
#define MEGA_MOE_LAYERED_WAVE_ARCH35_H

#include "mega_moe_layered.h"

#if defined(ENABLE_MEGA_MOE_LAYERED_KERNEL)
namespace MegaMoeImpl {

#define TemplateMegaMoeLayeredWaveTypeClass \
    typename XType, typename OutputType, typename TopkWeightsType, typename Weight1Type, int32_t QuantMode, \
        int32_t Weight1Format, int32_t Weight2Format, typename CommPolicy
#define TemplateMegaMoeLayeredWaveTypeFunc \
    XType, OutputType, TopkWeightsType, Weight1Type, QuantMode, Weight1Format, Weight2Format, CommPolicy

template <typename XType, typename OutputType, typename TopkWeightsType, typename Weight1Type, int32_t QuantMode,
          int32_t Weight1Format, int32_t Weight2Format, typename CommPolicy = LayeredUrmaComm>
class MegaMoeLayeredWave : public MegaMoeLayered<TemplateMegaMoeLayeredWaveTypeFunc> {
    using Base = MegaMoeLayered<TemplateMegaMoeLayeredWaveTypeFunc>;
    friend Base;

public:
    __aicore__ inline explicit MegaMoeLayeredWave(GM_ADDR context)
        : Base(context)
    {}
    __aicore__ inline void Process();

private:
    using MoeQuantConfig = typename Base::MoeQuantConfig;
    using A8W4Config = typename Base::A8W4Config;

    using Base::DISPATCH_READY_CACHE_RESERVE_BYTES;
    using Base::GMM1_TILE_M;
    using Base::aicNum_;
    using Base::blockIdx_;
    using Base::commonConfig_;
    using Base::dispatchSourceReadyBitsUb_;
    using Base::mGroupsPerWave_;
    using Base::moeExpertPerRank_;
    using Base::params_;
    using Base::startBlockIdx_;
    using Base::DispatchBuffInit;
    using Base::ExportExpertTokenCountTable;
    using Base::GroupMatmulWithActivationQuant;
    using Base::GroupMatmulWithCombine;
    using Base::InitCombineBuffers;
    using Base::WaitForRouteIndicesReady;
    using Base::ProcessCombineTokenRange;
    using Base::StartInterServerDispatch;
    using Base::UpdateGmm1GlobalBuffer;
    using Base::UpdateGmm2GlobalBuffer;
    using Base::worldSize_;
    using Base::blockContext_;
    using Base::gmm1PingPongIdx_;
    using Base::subBlockIdx_;

    __aicore__ inline void InitDispatchSourceReadyCache();
    __aicore__ inline ExpertTokenRange PlanTokenWave(const ExpertTokenPosition& begin, uint32_t groupTarget);
    __aicore__ inline void AdvanceDispatchWave(ExpertTokenRange& wave, ExpertTokenRange& pendingWave,
                                               bool& hasPendingWave);
    __aicore__ inline void AdjustStartBlockIdxForNextWave(const ExpertTokenRange& wave, uint32_t waveStartBlockIdx,
                                                          uint32_t gmm1EndBlockIdx);
    template <AddrUpdateMode Mode>
    __aicore__ inline void ProcessGmmTokenRange(const ExpertTokenRange& range, ExpertLoopState& state,
                                                GMMAddrInfo& addrInfo, int32_t& vecSetSyncCom);
    __aicore__ inline void ProcessMoeExpertWaveLoop(ExpertLoopState& gmm1State, ExpertLoopState& gmm2State,
                                                    GMMAddrInfo& gmm1AddrInfo, GMMAddrInfo& gmm2AddrInfo,
                                                    int32_t& vecSetSyncCom, ExpertTokenRange currentWave);
    __aicore__ inline void ProcessMoeExpertWave(Gmm1ActivationSync& gmm1ActivationSync);
};

template <TemplateMegaMoeLayeredWaveTypeClass>
__aicore__ inline void MegaMoeLayeredWave<TemplateMegaMoeLayeredWaveTypeFunc>::InitDispatchSourceReadyCache()
{
    if constexpr (g_coreType == AIV) {
        if (subBlockIdx_ != 1U) {
            return;
        }
        const uint32_t readyCacheBytes =
            Ops::Base::CeilAlign(Ops::Base::CeilDiv(worldSize_, uint32_t(32)) * static_cast<uint32_t>(sizeof(uint32_t)),
                                 static_cast<uint32_t>(ALIGN_32));
        dispatchSourceReadyBitsUb_ =
            reinterpret_cast<__ubuf__ uint32_t*>(LAYERED_USABLE_UB_BYTES - DISPATCH_READY_CACHE_RESERVE_BYTES);
        // 计数表搬出的 V→MTE3→S 保证首次标量访问前清零完成。
        // 后续仅由当前 AIV1 以标量方式读写。
        const uint32_t cacheWordCount = readyCacheBytes / sizeof(uint32_t);
        LocalTensor<uint32_t> readyCache(TPosition::VECCALC, reinterpret_cast<uint64_t>(dispatchSourceReadyBitsUb_),
                                         cacheWordCount);
        Duplicate<uint32_t>(readyCache, 0U, cacheWordCount);
    }
}

// 完整计数表在入口就绪后，按调用方给定的 M-group 预算规划 wave。
template <TemplateMegaMoeLayeredWaveTypeClass>
__aicore__ inline ExpertTokenRange MegaMoeLayeredWave<TemplateMegaMoeLayeredWaveTypeFunc>::PlanTokenWave(
    const ExpertTokenPosition& begin, uint32_t groupTarget)
{
    const auto& workspace = params_.workspace.layout;
    const auto& buffer = params_.workspace.base;
    ExpertTokenRange range{begin, begin};
    uint32_t groupCount = 0U;
    const BlockWorkspaceContext countWorkspace{blockIdx_, aicNum_};
    while (range.end.expertIdx < moeExpertPerRank_ && groupCount < groupTarget) {
        uint32_t rowCount = GetExpertTokenCountFromWorkspace(workspace.routing.recvCounts.get_ptr(buffer),
                                                             countWorkspace, moeExpertPerRank_, range.end.expertIdx);
        if (rowCount == 0U || range.end.tokenIndexInExpert >= rowCount) {
            ++range.end.expertIdx;
            range.end.tokenIndexInExpert = 0U;
            continue;
        }
        AdvanceExpertTokenPositionInWave<GMM1_TILE_M>(rowCount, groupTarget, groupCount, range.end);
    }
    return range;
}

// 保持原 GMM wave 的固定角色共振：GMM1 结束时若整体 block 游标发生偏移，则下一 wave 从该偏移开始。
template <TemplateMegaMoeLayeredWaveTypeClass>
__aicore__ inline void MegaMoeLayeredWave<TemplateMegaMoeLayeredWaveTypeFunc>::AdjustStartBlockIdxForNextWave(
    const ExpertTokenRange& wave, uint32_t waveStartBlockIdx, uint32_t gmm1EndBlockIdx)
{
    if constexpr (MoeQuantConfig::AXW_MODE != AxWMode::A8W4) {
        const bool hasNextWave = wave.end.expertIdx < moeExpertPerRank_;
        const bool fixedRoleResonance = startBlockIdx_ == waveStartBlockIdx && gmm1EndBlockIdx != waveStartBlockIdx;
        if (hasNextWave && fixedRoleResonance) {
            startBlockIdx_ = gmm1EndBlockIdx;
        }
    }
}

template <TemplateMegaMoeLayeredWaveTypeClass>
template <AddrUpdateMode Mode>
__aicore__ inline void MegaMoeLayeredWave<TemplateMegaMoeLayeredWaveTypeFunc>::ProcessGmmTokenRange(
    const ExpertTokenRange& range, ExpertLoopState& state, GMMAddrInfo& addrInfo, int32_t& vecSetSyncCom)
{
    uint32_t expertEnd = range.end.expertIdx + (range.end.tokenIndexInExpert == 0U ? 0U : 1U);
    for (uint32_t expertIdx = range.begin.expertIdx; expertIdx < expertEnd; ++expertIdx) {
        uint32_t rowBegin = expertIdx == range.begin.expertIdx ? range.begin.tokenIndexInExpert : 0U;
        if (rowBegin == 0U) {
            // 按专家顺序推进累计行偏移：空专家直接跳过，非空专家把 M 换成当前专家行数。
            const BlockWorkspaceContext countWorkspace{blockIdx_, aicNum_};
            const uint32_t expertTokenCount = GetExpertTokenCountFromWorkspace(
                params_.workspace.layout.routing.recvCounts.get_ptr(params_.workspace.base), countWorkspace,
                moeExpertPerRank_, expertIdx);
            UpdateExpertLoopState(state, expertIdx, expertTokenCount);
            if (expertTokenCount == 0U) {
                continue;
            }
        }
        uint32_t expertRows = static_cast<uint32_t>(Get<M_VALUE>(state.problemShape));
        uint32_t rowEnd = expertIdx == range.end.expertIdx ? range.end.tokenIndexInExpert : expertRows;
        if (rowEnd <= rowBegin) {
            continue;
        }
        // 临时计算视图只切 M；地址由 globalTokenStartIndex + 专家内偏移在绑定时计算。
        ExpertLoopState problem = state;
        Get<M_VALUE>(problem.problemShape) = static_cast<int64_t>(rowEnd - rowBegin);
        if constexpr (Mode == AddrUpdateMode::GMM1) {
            UpdateGmm1GlobalBuffer(addrInfo, problem, rowBegin);
            GroupMatmulWithActivationQuant(addrInfo, problem, expertIdx, vecSetSyncCom, rowBegin);
        } else {
            UpdateGmm2GlobalBuffer(addrInfo, problem, rowBegin);
            GroupMatmulWithCombine(addrInfo, problem, expertRows, rowBegin);
        }
    }
}

/*
 * 提交与确认错开一波：先确认上一波，再提交本波，随后规划下一波。
 * 远端逐目的卡的读确认与权重前移的 metadata 更新都在 COMPLETE 里完成，同波确认会让提交者阻塞在
 * 这些确认上；A8W4 的激活与提交同在 AIV1，该等待会直接压在激活关键路径上，而激活在 AIV0 的
 * A8W8/A4W4 不会。因此滚动路径统一采用先提交、后确认的错峰调度，让确认与本波激活并行。
 * 末波在波序列结束后仍会补一次确认，调用方按「有未确认波或还有下一波」继续推进，因此不会漏发
 * dispatchReady 就绪计数。
 */
template <TemplateMegaMoeLayeredWaveTypeClass>
__aicore__ inline void MegaMoeLayeredWave<TemplateMegaMoeLayeredWaveTypeFunc>::AdvanceDispatchWave(
    ExpertTokenRange& wave, ExpertTokenRange& pendingWave, bool& hasPendingWave)
{
    // hasPendingWave 登记尚未确认的上一波，用来把提交与确认错开一波；
    // 末波 Combine 后调用方仍按它为真再调用一次，补发最后一次 COMPLETE。
    if (hasPendingWave) {
        // 只有确认核、且轮转后确实分到组时才进入 COMPLETE。
        if (this->HasDispatchCompleteGroups(pendingWave)) {
            this->template ProcessDispatchWave<DispatchWavePhase::COMPLETE>(pendingWave);
        }
        hasPendingWave = false;
    }
    if (wave.begin.expertIdx < moeExpertPerRank_) {
        // 只有提交核、且 wave 有行时才进入 SUBMIT；未提交的 wave 仍按原样登记并继续规划。
        if (this->IsDispatchSubmitter() && this->HasDispatchWaveRows(wave)) {
            this->template ProcessDispatchWave<DispatchWavePhase::SUBMIT>(wave);
        }
        pendingWave = wave;
        hasPendingWave = true;
        wave = PlanTokenWave(wave.end, mGroupsPerWave_);
    }
}

// AIV1 按计算 wave 确认当前输入；滚动投递时启动阶段预投后续波，并在每次 Combine 后补投一波。
template <TemplateMegaMoeLayeredWaveTypeClass>
__aicore__ inline void MegaMoeLayeredWave<TemplateMegaMoeLayeredWaveTypeFunc>::ProcessMoeExpertWaveLoop(
    ExpertLoopState& gmm1State, ExpertLoopState& gmm2State, GMMAddrInfo& gmm1AddrInfo, GMMAddrInfo& gmm2AddrInfo,
    int32_t& vecSetSyncCom, ExpertTokenRange currentWave)
{
    ExpertTokenRange dispatchWave = currentWave;
    ExpertTokenRange pendingDispatchWave{};
    bool hasPendingDispatchWave = false;
    bool rollingDispatch = false;
    if constexpr (g_coreType == AIV) {
        if (subBlockIdx_ == 1U) {
            // 逐波滚动投递对 Layered 内核实际实例化的其余量化 GMM 类型生效：A8W8（ND/NZ）与
            // A4W4（W1 ND/NZ + W2 C0_32，Combine 由 AIV0 侧配合）。A16W16 直通不进 Layered 内核
            // （apt 入口要求 dispatch_quant_mode=MXFP），因此无需单独排除。
            // A8W4（FP4 权重 / NZ C0_32）不在门控内：其激活与 Dispatch 提交/确认同在 AIV1，
            // 滚动补投的远端读确认会落在激活关键路径上，因此保持逐波 SUBMIT/COMPLETE，不启用滚动；
            // 准入函数与环深断言保留，便于后续重新评估。
            // 权重/激活格式只改变 GMM 内部寻址，不改变共享行区：二级 Dispatch 记录行宽只取决于 h
            // 与 dispatch 输入位宽，GMM1/GMM2 输出行宽只取决于 hiddenDim 与 h。
            constexpr bool rollingShape =
                std::is_same_v<OutputType, bfloat16_t> &&
                (MoeQuantConfig::AXW_MODE == AxWMode::A8W8 || MoeQuantConfig::AXW_MODE == AxWMode::A4W4);
            if constexpr (rollingShape) {
                const auto& c = params_.tilingData->compute;
                // 量化 Combine 把「量化值 + MX scale」的打包记录原地暂存在 GMM2 行，其发送尾由
                // Combine 尾读 epoch 释放；topk 权重前移把权重随二级 Dispatch 记录下发，权重消费与
                // reserveGmm1Output 的 GM 输出读取都发生在旧组激活就绪之前。回绕 Dispatch 的提交
                // 等待同时覆盖该 epoch 与旧组激活，因此三条路径共用同一套逐波滚动投递；
                // topk-only 的环深回退与「环深不足四波」回退都在 UseRollingDispatch 内统一收口。
                rollingDispatch = UseRollingDispatch(c);
            }
            if (rollingDispatch) {
                // 两波余量让旧输出的异步读尾在覆写前推进，回绕仍由提交者逐个确认所有对端；
                // 提交与确认错开一波，避免远端读确认压在激活关键路径上。
                for (uint32_t i = 0; i + 2U < this->gmm2RingWaves_ && dispatchWave.begin.expertIdx < moeExpertPerRank_;
                     ++i) {
                    AdvanceDispatchWave(dispatchWave, pendingDispatchWave, hasPendingDispatchWave);
                }
                // 实际路由只形成一波时，上面的循环提交首波后即结束，
                // 确认会滞后到 Combine 之后；而首波 GMM1 先等 COMPLETE 发布的 dispatchReady，
                // 该 rank 会一直等下去。这里按起点判定 pending 仍是首波，在进入首波 GMM1 前补确认；
                // 多波场景首波已在第二次预投中确认，pending 已不是首波，不会重复确认，
                // 后续波仍保持「提交/确认错开一波」。
                if (hasPendingDispatchWave && pendingDispatchWave.begin.expertIdx == currentWave.begin.expertIdx &&
                    pendingDispatchWave.begin.tokenIndexInExpert == currentWave.begin.tokenIndexInExpert) {
                    if (this->HasDispatchCompleteGroups(pendingDispatchWave)) {
                        this->template ProcessDispatchWave<DispatchWavePhase::COMPLETE>(pendingDispatchWave);
                    }
                    hasPendingDispatchWave = false;
                }
            } else if (this->IsDispatchSubmitter() && this->HasDispatchWaveRows(currentWave)) {
                this->template ProcessDispatchWave<DispatchWavePhase::SUBMIT>(currentWave);
            }
        }
    }

    while (currentWave.begin.expertIdx < moeExpertPerRank_) {
        const ExpertTokenRange nextWave = PlanTokenWave(currentWave.end, mGroupsPerWave_);
        if constexpr (g_coreType == AIV) {
            if (subBlockIdx_ == 1U && !rollingDispatch) {
                // 非滚动路径保持「同一 wave 先 SUBMIT、后 COMPLETE」，确认仍滞后一波。
                if (this->HasDispatchCompleteGroups(currentWave)) {
                    this->template ProcessDispatchWave<DispatchWavePhase::COMPLETE>(currentWave);
                }
                if (this->IsDispatchSubmitter() && this->HasDispatchWaveRows(nextWave)) {
                    this->template ProcessDispatchWave<DispatchWavePhase::SUBMIT>(nextWave);
                }
            }
        }
        // GMM2 跨专家时会推进专家基址，Combine 从本 wave 的起点重新遍历。
        const ExpertLoopState combineWaveBeginState = gmm2State;
        const uint32_t waveStartBlockIdx = startBlockIdx_;
        ProcessGmmTokenRange<AddrUpdateMode::GMM1>(currentWave, gmm1State, gmm1AddrInfo, vecSetSyncCom);
        const uint32_t gmm1EndBlockIdx = startBlockIdx_;
        ProcessGmmTokenRange<AddrUpdateMode::GMM2>(currentWave, gmm2State, gmm2AddrInfo, vecSetSyncCom);
        if constexpr (g_coreType == AIV) {
            if (subBlockIdx_ == 1U) {
                ProcessCombineTokenRange(combineWaveBeginState, currentWave);
                if (rollingDispatch && (hasPendingDispatchWave || dispatchWave.begin.expertIdx < moeExpertPerRank_)) {
                    // 末波提交后仍要用一次调用补发它的确认，因此按「有未确认波」继续推进。
                    AdvanceDispatchWave(dispatchWave, pendingDispatchWave, hasPendingDispatchWave);
                }
            }
        }
        AdjustStartBlockIdxForNextWave(currentWave, waveStartBlockIdx, gmm1EndBlockIdx);
        currentWave = nextWave;
    }
}

template <TemplateMegaMoeLayeredWaveTypeClass>
__aicore__ inline void MegaMoeLayeredWave<TemplateMegaMoeLayeredWaveTypeFunc>::ProcessMoeExpertWave(
    Gmm1ActivationSync& gmm1ActivationSync)
{
    const auto& workspace = params_.workspace.layout;
    const auto& buffer = params_.workspace.base;
    DispatchBuffInit();
    InitCombineBuffers();
    InitDispatchSourceReadyCache();
    ExpertLoopState gmm1State = CreateExpertLoopState(commonConfig_);
    ExpertLoopState gmm2State = CreateExpertLoopState(commonConfig_);
    GMMAddrInfo gmm1AddrInfo{};
    GMMAddrInfo gmm2AddrInfo{};
    // GM 结果交接使用逐 tile 硬同步；A8W4 由 AIV1 激活，generic 的 topk 提前乘权路径由 AIV0 激活。
    if (MoeQuantConfig::AXW_MODE == AxWMode::A8W4 || params_.tilingData->isTopkWeightsPrefetch) {
        gmm1AddrInfo.gmm1ActivationSync = &gmm1ActivationSync;
    }
    int32_t vecSetSyncCom = 0;
    if constexpr (g_coreType == AIV) {
        if (subBlockIdx_ == 1U) {
            // 一级 Dispatch 的 token 写入已提交，先发布中继就绪标志，再等待各源卡的路由索引。
            StartInterServerDispatch();
            WaitForRouteIndicesReady();
            ExportExpertTokenCountTable();
        }
    }
    // 每个 block 只等待一次完整计数表；输入数据仍按 256 行分组独立等待就绪。
    if (moeExpertPerRank_ != 0U && (g_coreType == AIC || subBlockIdx_ == 0U)) {
        const BlockWorkspaceContext countWorkspace{blockIdx_, aicNum_};
        WaitForMoeExpertTokenCountReady(workspace.sync.countsReady.get_ptr(buffer), countWorkspace, 0U);
    }
    ExpertTokenRange currentWave = PlanTokenWave({}, mGroupsPerWave_);

    if constexpr (MoeQuantConfig::AXW_MODE == AxWMode::A8W4) {
        if (g_coreType == AscendC::AIC || GetSubBlockIdx() == 0U) {
            typename A8W4Config::BlockContext::Block block(params_.tilingData->a8w4L1Layout);
            blockContext_ = {&block};
            ProcessMoeExpertWaveLoop(gmm1State, gmm2State, gmm1AddrInfo, gmm2AddrInfo, vecSetSyncCom, currentWave);
            blockContext_ = {};
        } else {
            ProcessMoeExpertWaveLoop(gmm1State, gmm2State, gmm1AddrInfo, gmm2AddrInfo, vecSetSyncCom, currentWave);
        }
    } else {
        ProcessMoeExpertWaveLoop(gmm1State, gmm2State, gmm1AddrInfo, gmm2AddrInfo, vecSetSyncCom, currentWave);
    }

    // UB 双缓冲在本阶段回收；GM 硬同步的剩余 ACK 由 Process 末尾统一回收。
    if constexpr (MoeQuantConfig::AXW_MODE != AxWMode::A8W4) {
        if (!params_.tilingData->isTopkWeightsPrefetch) {
            Gmm1UbActivationSync::EndSync(vecSetSyncCom, gmm1PingPongIdx_);
        }
    }
    gmm1PingPongIdx_ = 0U;
}

template <TemplateMegaMoeLayeredWaveTypeClass>
__aicore__ inline void MegaMoeLayeredWave<TemplateMegaMoeLayeredWaveTypeFunc>::Process()
{
    this->ProcessWave(*this);
}

#undef TemplateMegaMoeLayeredWaveTypeClass
#undef TemplateMegaMoeLayeredWaveTypeFunc
} // namespace MegaMoeImpl
#endif // ENABLE_MEGA_MOE_LAYERED_KERNEL
#endif // MEGA_MOE_LAYERED_WAVE_ARCH35_H
