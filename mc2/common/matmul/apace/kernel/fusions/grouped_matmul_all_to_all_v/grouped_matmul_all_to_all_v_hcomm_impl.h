/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include <cstddef>

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#endif

#include "lib/hccl/hccl.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/block/block_scheduler_gmm_swat_with_tail_split.h"
#include "../../matmul/grouped_matmul/gmm_kernel.h"
#include "../../../tiling/grouped_matmul_tiling/gmm_tiling_data.h"
#include "../../../../../../allto_allv_quant_grouped_mat_mul/op_kernel/mc2_templates/common/a2av_common_tiling.h"
#include "../../../../../../allto_allv_quant_grouped_mat_mul/op_kernel/mc2_templates/communication/a2av_comm_params.h"

namespace Apace {

template <typename T>
constexpr AscendC::HcclDataType GetNonQuantGmmA2avYHcclDataType()
{
    if constexpr (AscendC::IsSameType<T, bfloat16_t>::value) {
        return AscendC::HCCL_DATA_TYPE_BFP16;
    } else {
        return AscendC::HCCL_DATA_TYPE_FP16;
    }
}

template <typename TilingDataType, typename AType, typename BType, typename CType, bool TransB, bool TransMmB,
          AscendC::HcclServerType ServerType, bool HasSharedMm>
class GroupedMatmulAlltoAllvHcommImpl {
public:
    explicit __aicore__ inline GroupedMatmulAlltoAllvHcommImpl(const TilingDataType* tilingData)
        : tilingData_(tilingData)
    {}

    __aicore__ inline void Init(GM_ADDR gmmX, GM_ADDR gmmWeight, GM_ADDR mmX, GM_ADDR mmWeight, GM_ADDR y, GM_ADDR mmY,
                                GM_ADDR workspace)
    {
        xGm_ = gmmX;
        weightGm_ = gmmWeight;
        mmXGm_ = mmX;
        mmWeightGm_ = mmWeight;
        yGm_ = y;
        mmYGm_ = mmY;
        submitted_ = 0U;
        InitWorkspace(workspace);
        InitCommunication();
    }

    __aicore__ inline void Run()
    {
        uint64_t tokenPrefix = 0;
        for (uint32_t batch = 0; batch < BatchCount(); ++batch) {
            const uint64_t batchTokens = GetBatchTokenCount(batch);
            if (batchTokens != 0) {
                RunExpertMatmul(batch, tokenPrefix);
            }
            // Empty batches still participate in the same collective sequence.
            SyncAicCores();
            SubmitBatch(batch);
            AscendC::PipeBarrier<PIPE_ALL>();
            tokenPrefix += batchTokens;
        }
        if constexpr (HasSharedMm) {
            RunSharedMatmul();
        }
        WaitAll();
        AscendC::PipeBarrier<PIPE_ALL>();
        SyncAicCores();
        Finalize();
    }

private:
    static constexpr uint8_t GROUP_LIST_TYPE_LENGTH = 1U;
    static constexpr uint8_t GROUP_LIST_TYPE_OFFSET = 0U;
    static constexpr uint16_t AIC_SYNC_EVENT_ID = 3U;
    static constexpr uint32_t GMM_A2AV_MAX_RANK_NUM = MC2KernelTemplate::MAX_EP_RANK_SIZE;
    static constexpr uint32_t GMM_A2AV_MAX_BATCH_NUM = 8U;
    static constexpr AscendC::HcclDataType Y_HCCL_DATA_TYPE = GetNonQuantGmmA2avYHcclDataType<CType>();
    using LegacyTilingData = decltype(TilingDataType::legacyTiling);

    using LayoutA = asc::te::nd_ext_layout_ptn;
    using LayoutB = AscendC::Std::conditional_t<TransB, asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn>;
    using LayoutC = asc::te::nd_ext_layout_ptn;
    using LayoutBias = asc::te::nd_ext_layout_ptn;
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerGmmSwatWithTailSplit;
    using DispatchPolicy = Blaze::Gemm::MatmulMultiBlockBasic<>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType, LayoutA, BType, LayoutB, CType, LayoutC,
                                                    float, LayoutBias>;
    using GmmKernel = Blaze::Gemm::Kernel::GroupedMatmulKernel<ProblemShape, BlockMmad, BlockScheduler,
                                                               Blaze::Gemm::Kernel::GroupedMatmulMode::NON_QUANT>;

    using MmLayoutB = AscendC::Std::conditional_t<TransMmB, asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn>;
    using MmBlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType, LayoutA, BType, MmLayoutB, CType, LayoutC,
                                                      float, LayoutBias>;
    using MmKernel = Blaze::Gemm::Kernel::GroupedMatmulKernel<ProblemShape, MmBlockMmad, BlockScheduler,
                                                              Blaze::Gemm::Kernel::GroupedMatmulMode::NON_QUANT>;

    __aicore__ inline void InitWorkspace(GM_ADDR workspace)
    {
        gmmOutputGm_ = workspace;
        // After the routed output, each routed table has one entry per (peer, expert).
        // The final slot is reserved for the shared MM group list even when shared MM is disabled.
        groupListGm_ = workspace + tilingData_->legacyTiling.workspaceInfo.wsGmmOutputSize;
        cGroupOffsetTableGm_ = groupListGm_ + RankSize() * ExpertNum() * sizeof(int64_t);
        bGroupOffsetTableGm_ = cGroupOffsetTableGm_ + RankSize() * ExpertNum() * sizeof(uint64_t);
        mmGroupListGm_ = bGroupOffsetTableGm_ + RankSize() * ExpertNum() * sizeof(uint64_t);
        if constexpr (HasSharedMm) {
            *reinterpret_cast<__gm__ int64_t*>(mmGroupListGm_) =
                static_cast<int64_t>(tilingData_->legacyTiling.taskTilingInfo.BS);
        }
    }

    __aicore__ inline void InitCommunication()
    {
        hccl_.InitV2(AscendC::GetHcclContext<0>(), &tilingData_->legacyTiling.hcclA2avTiling.hcclInitTiling);
        hccl_.SetCcTilingV2(static_cast<uint64_t>(offsetof(TilingDataType, legacyTiling)) +
                            static_cast<uint64_t>(offsetof(LegacyTilingData, hcclA2avTiling)) +
                            static_cast<uint64_t>(offsetof(MC2KernelTemplate::HcclA2avTilingInfo, a2avCcTiling)));
    }

    __aicore__ inline uint32_t RankSize() const
    {
        return static_cast<uint32_t>(tilingData_->legacyTiling.taskTilingInfo.epWorldSize);
    }

    __aicore__ inline uint32_t ExpertNum() const
    {
        return static_cast<uint32_t>(tilingData_->legacyTiling.taskTilingInfo.e);
    }

    __aicore__ inline uint32_t BatchExpertNum() const
    {
        return tilingData_->legacyTiling.taskTilingInfo.expertNum;
    }

    __aicore__ inline uint32_t BatchCount() const
    {
        return tilingData_->legacyTiling.taskTilingInfo.totalLoopCount;
    }

    __aicore__ inline uint32_t GetSendRows(uint32_t expertIdx, uint32_t peer) const
    {
        return static_cast<uint32_t>(tilingData_->legacyTiling.taskTilingInfo.sendCnt[peer * ExpertNum() + expertIdx]);
    }

    __aicore__ inline uint32_t GetBatchExpertNum(uint32_t batch) const
    {
        const uint32_t start = batch * BatchExpertNum();
        return (start + BatchExpertNum() > ExpertNum()) ? ExpertNum() - start : BatchExpertNum();
    }

    __aicore__ inline uint64_t GetBatchTokenCount(uint32_t batch) const
    {
        uint64_t tokens = 0;
        const uint32_t start = batch * BatchExpertNum();
        const uint32_t expertNum = GetBatchExpertNum(batch);
        for (uint32_t jj = 0U; jj < expertNum; ++jj) {
            for (uint32_t rank = 0U; rank < RankSize(); ++rank) {
                tokens += GetSendRows(start + jj, rank);
            }
        }
        return tokens;
    }

    __aicore__ inline void BuildBatchTables(uint32_t start, uint32_t expertNum, uint32_t rankSize, uint64_t n1)
    {
        __gm__ int64_t* groupList = reinterpret_cast<__gm__ int64_t*>(groupListGm_);
        __gm__ uint64_t* cGroupOffsetTable = reinterpret_cast<__gm__ uint64_t*>(cGroupOffsetTableGm_);
        __gm__ uint64_t* bGroupOffsetTable = reinterpret_cast<__gm__ uint64_t*>(bGroupOffsetTableGm_);

        for (uint32_t jj = 0U; jj < expertNum; ++jj) {
            for (uint32_t rank = 0U; rank < rankSize; ++rank) {
                groupList[jj * rankSize + rank] = static_cast<int64_t>(GetSendRows(start + jj, rank));
            }
        }

        uint64_t rankTotal[GMM_A2AV_MAX_RANK_NUM] = {0};
        for (uint32_t jj = 0U; jj < expertNum; ++jj) {
            for (uint32_t rank = 0U; rank < rankSize; ++rank) {
                rankTotal[rank] += GetSendRows(start + jj, rank);
            }
        }
        uint64_t expertRunning[GMM_A2AV_MAX_RANK_NUM] = {0};
        for (uint32_t rank = 1U; rank < rankSize; ++rank) {
            expertRunning[rank] = expertRunning[rank - 1] + rankTotal[rank - 1] * n1;
        }
        for (uint32_t jj = 0U; jj < expertNum; ++jj) {
            for (uint32_t rank = 0U; rank < rankSize; ++rank) {
                const uint32_t groupIdx = jj * rankSize + rank;
                cGroupOffsetTable[groupIdx] = expertRunning[rank];
                expertRunning[rank] += static_cast<uint64_t>(GetSendRows(start + jj, rank)) * n1;
            }
        }

        const uint64_t perExpertW = tilingData_->legacyTiling.taskTilingInfo.H1 * n1;
        for (uint32_t jj = 0U; jj < expertNum; ++jj) {
            for (uint32_t rank = 0U; rank < rankSize; ++rank) {
                const uint32_t groupIdx = jj * rankSize + rank;
                bGroupOffsetTable[groupIdx] = static_cast<uint64_t>(jj) * perExpertW;
            }
        }
    }

    // The host weightNoL2Cache hint is intentionally omitted here. GetBCacheMode selects the B cache hint per group.
    template <typename GmmTiling>
    __aicore__ inline void FillGmmTiling(GmmTiling& out, const GroupedTilingData& in, uint32_t groupNum,
                                         uint8_t groupListType)
    {
        out.groupNum = groupNum;
        out.m = in.m;
        out.n = in.n;
        out.k = in.k;
        out.baseM = in.baseM;
        out.baseN = in.baseN;
        out.baseK = in.baseK;
        const uint64_t smallerK = in.kAL1 < in.kBL1 ? in.kAL1 : in.kBL1;
        const uint32_t effectiveK = static_cast<uint32_t>((smallerK + in.baseK - 1U) / in.baseK * in.baseK);
        out.kAL1 = effectiveK;
        out.kBL1 = effectiveK;
        out.scaleKL1 = in.scaleKL1;
        out.isBias = in.isBias;
        out.dbL0C = in.dbL0C;
        out.l1BufferStage = Blaze::Gemm::DOUBLE_BUFFER_COUNT;
        out.groupListType = groupListType;
    }

    __aicore__ inline void RunExpertMatmul(uint32_t batch, uint64_t tokenPrefix)
    {
        const uint32_t rankSize = RankSize();
        const uint32_t expertNum = GetBatchExpertNum(batch);
        const uint32_t groupNum = expertNum * rankSize;
        const uint32_t start = batch * BatchExpertNum();
        const uint64_t h1 = tilingData_->legacyTiling.taskTilingInfo.H1;
        const uint64_t n1 = tilingData_->legacyTiling.taskTilingInfo.N1;

        BuildBatchTables(start, expertNum, rankSize, n1);

        const int64_t maxM = static_cast<int64_t>(tilingData_->apaceGmmTiling.m);
        typename GmmKernel::GMMTiling gmmTiling{};
        FillGmmTiling(gmmTiling, tilingData_->apaceGmmTiling, groupNum, GROUP_LIST_TYPE_LENGTH);

        typename GmmKernel::Params params{};
        params.problemShape = ProblemShape{maxM, static_cast<int64_t>(n1), static_cast<int64_t>(h1), 0};

        params.mmadAddrs.aGmAddr = xGm_ + tokenPrefix * h1 * sizeof(AType);
        params.mmadAddrs.bGmAddr = weightGm_ + static_cast<uint64_t>(start) * h1 * n1 * sizeof(BType);
        params.mmadAddrs.cGmAddr = gmmOutputGm_ + tokenPrefix * n1 * sizeof(CType);
        params.mmadAddrs.biasGmAddr = nullptr;
        params.groupListGmAddr = groupListGm_;
        params.gmmParams = gmmTiling;
        params.groupOffsetTables = {};
        params.groupOffsetTables.cGroupAddrTable = reinterpret_cast<const __gm__ uint64_t*>(cGroupOffsetTableGm_);
        params.groupOffsetTables.bGroupAddrTable = reinterpret_cast<const __gm__ uint64_t*>(bGroupOffsetTableGm_);

        {
            GmmKernel kernel;
            kernel(params);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void RunSharedMatmul()
    {
        if (tilingData_->legacyTiling.taskTilingInfo.BS == 0U || tilingData_->legacyTiling.taskTilingInfo.H2 == 0U ||
            tilingData_->legacyTiling.taskTilingInfo.N2 == 0U) {
            return;
        }
        const uint64_t m = tilingData_->legacyTiling.taskTilingInfo.BS;
        const uint64_t n = tilingData_->legacyTiling.taskTilingInfo.N2;
        const uint64_t k = tilingData_->legacyTiling.taskTilingInfo.H2;
        typename MmKernel::GMMTiling mmTiling{};
        FillGmmTiling(mmTiling, tilingData_->apaceSharedGmmTiling, 1U, GROUP_LIST_TYPE_OFFSET);

        typename MmKernel::Params params{};
        params.problemShape =
            ProblemShape{static_cast<int64_t>(m), static_cast<int64_t>(n), static_cast<int64_t>(k), 0};
        params.mmadAddrs.aGmAddr = mmXGm_;
        params.mmadAddrs.bGmAddr = mmWeightGm_;
        params.mmadAddrs.cGmAddr = mmYGm_;
        params.mmadAddrs.biasGmAddr = nullptr;
        params.groupListGmAddr = mmGroupListGm_;
        params.gmmParams = mmTiling;
        params.groupOffsetTables = {};

        {
            MmKernel kernel;
            kernel(params);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void PrepareBatchCommunication(uint32_t batch, MC2KernelTemplate::A2avCommParams& commParams)
    {
        const uint32_t localExpertCount = ExpertNum();
        const uint32_t rankDim = RankSize();
        const uint64_t n1 = tilingData_->legacyTiling.taskTilingInfo.N1;
        const int32_t* sendCounts = tilingData_->legacyTiling.taskTilingInfo.sendCnt;
        const int32_t* recvCounts = tilingData_->legacyTiling.taskTilingInfo.recvCnt;
        const uint32_t start = batch * BatchExpertNum();
        const uint32_t batchExpertCount = GetBatchExpertNum(batch);

        for (uint32_t i = 0U; i < rankDim; i++) {
            commParams.sendCnt[i] = 0UL;
            commParams.recvCnt[i] = 0UL;
            for (uint32_t expertIdx = start; expertIdx < start + batchExpertCount; expertIdx++) {
                commParams.sendCnt[i] += static_cast<uint64_t>(sendCounts[expertIdx + i * localExpertCount]) * n1;
                commParams.recvCnt[i] += static_cast<uint64_t>(recvCounts[expertIdx + i * localExpertCount]) * n1;
            }
        }

        uint64_t batchStartOffset = 0UL;
        for (uint32_t i = 0U; i < start; i++) {
            for (uint32_t j = 0U; j < rankDim; j++) {
                batchStartOffset += static_cast<uint64_t>(sendCounts[i + j * localExpertCount]);
            }
        }
        batchStartOffset *= n1;
        commParams.sendOffset[0] = batchStartOffset;
        uint64_t rankRunningOffset = 0UL;
        for (uint32_t i = 1U; i < rankDim; i++) {
            for (uint32_t expertIdx = start; expertIdx < start + batchExpertCount; expertIdx++) {
                rankRunningOffset += static_cast<uint64_t>(sendCounts[expertIdx + (i - 1) * localExpertCount]) * n1;
            }
            commParams.sendOffset[i] = batchStartOffset + rankRunningOffset;
        }

        commParams.recvOffset[0] = 0UL;
        for (uint32_t i = 0U; i < start; i++) {
            commParams.recvOffset[0] += static_cast<uint64_t>(recvCounts[i]) * n1;
        }
        for (uint32_t i = 1U; i < rankDim; i++) {
            commParams.recvOffset[i] = commParams.recvOffset[i - 1];
            for (uint32_t j = 0U; j < localExpertCount; j++) {
                commParams.recvOffset[i] +=
                    static_cast<uint64_t>(recvCounts[start + (i - 1) * localExpertCount + j]) * n1;
            }
        }
    }

    __aicore__ inline void SubmitBatch(uint32_t batch)
    {
        MC2KernelTemplate::A2avCommParams commParams;
        PrepareBatchCommunication(batch, commParams);
        a2avHandles_[submitted_] = hccl_.template AlltoAllV<true>(
            gmmOutputGm_, commParams.sendCnt, commParams.sendOffset, Y_HCCL_DATA_TYPE, yGm_, commParams.recvCnt,
            commParams.recvOffset, Y_HCCL_DATA_TYPE, static_cast<uint8_t>(1));
        submitted_++;
    }

    __aicore__ inline void WaitAll()
    {
        for (uint32_t i = 0U; i < submitted_; ++i) {
            hccl_.Wait(a2avHandles_[i]);
        }
    }

    __aicore__ inline void Finalize()
    {
        if (submitted_ > 0U) {
            hccl_.Finalize();
        }
    }

    __aicore__ inline void SyncAicCores()
    {
        AscendC::CrossCoreSetFlag<0, PIPE_FIX>(AIC_SYNC_EVENT_ID);
        AscendC::CrossCoreWaitFlag(AIC_SYNC_EVENT_ID);
    }

    const TilingDataType* tilingData_{nullptr};
    AscendC::Hccl<ServerType> hccl_;
    AscendC::HcclHandle a2avHandles_[GMM_A2AV_MAX_BATCH_NUM]{};
    uint32_t submitted_{0};

    GM_ADDR xGm_{nullptr};
    GM_ADDR weightGm_{nullptr};
    GM_ADDR mmXGm_{nullptr};
    GM_ADDR mmWeightGm_{nullptr};
    GM_ADDR yGm_{nullptr};
    GM_ADDR mmYGm_{nullptr};
    GM_ADDR gmmOutputGm_{nullptr};
    GM_ADDR groupListGm_{nullptr};
    GM_ADDR cGroupOffsetTableGm_{nullptr};
    GM_ADDR bGroupOffsetTableGm_{nullptr};
    GM_ADDR mmGroupListGm_{nullptr};
};

} // namespace Apace
