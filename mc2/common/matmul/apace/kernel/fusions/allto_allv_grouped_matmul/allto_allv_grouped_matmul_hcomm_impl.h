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
 * \file allto_allv_grouped_mat_mul_hcomm_impl.h
 * \brief AIC-only HCCL AllToAllV + Blaze non-quant GroupedMatMul implementation.
 */

#pragma once

#include "lib/hccl/hccl.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/block/block_scheduler_gmm_swat_with_tail_split.h"
#include "../../matmul/grouped_matmul/gmm_kernel.h"
#include "../../../tiling/grouped_matmul_tiling/gmm_tiling_data.h"

namespace Apace {

template <typename T>
constexpr AscendC::HcclDataType GetA2avGmmFpDataType()
{
    if constexpr (AscendC::IsSameType<T, half>::value) {
        return AscendC::HCCL_DATA_TYPE_FP16;
    } else {
        return AscendC::HCCL_DATA_TYPE_BFP16;
    }
}

template <typename TilingDataType, typename AType, typename BType, typename CType, bool TransB, bool TransMmB,
          AscendC::HcclServerType ServerType>
class AllToAllvGmmHcommImpl {
public:
    explicit __aicore__ inline AllToAllvGmmHcommImpl(const TilingDataType* tilingData)
        : tilingData_(tilingData)
    {}

    __aicore__ inline void Init(GM_ADDR gmmX, GM_ADDR gmmWeight, GM_ADDR mmX, GM_ADDR mmWeight, GM_ADDR gmmY,
                                GM_ADDR mmY, GM_ADDR permuteOut, GM_ADDR workspace)
    {
        if ASCEND_IS_AIV {
            return;
        }
        xGM_ = gmmX;
        weightGM_ = gmmWeight;
        mmXGM_ = mmX;
        mmWeightGM_ = mmWeight;
        yGM_ = gmmY;
        mmYGM_ = mmY;
        const uint64_t dataRecvBytes =
            AlignUp(static_cast<uint64_t>(tilingData_->taskTilingInfo.A) * tilingData_->taskTilingInfo.H1 *
                        static_cast<uint64_t>(sizeof(AType)),
                    WORKSPACE_ALIGN);
        const uint32_t expertTotalNum = ExpertNum();
        const uint32_t rankSize = RankSize();
        dataRecvGM_ = tilingData_->isPermuteOut ? permuteOut : workspace;
        sparseGroupListGM_ = workspace + dataRecvBytes;
        aGroupOffsetTableGM_ = sparseGroupListGM_ + rankSize * expertTotalNum * 2U * sizeof(int64_t);
        mmGroupListGM_ = aGroupOffsetTableGM_ + rankSize * expertTotalNum * sizeof(uint64_t);
        BuildGroupLists();

        hccl_.InitV2(AscendC::GetHcclContext<0>(), &tilingData_->hcclA2avTilingInfo.hcclInitTiling);
        hccl_.SetCcTilingV2(static_cast<uint64_t>(offsetof(TilingDataType, hcclA2avTilingInfo)) +
                            static_cast<uint64_t>(offsetof(decltype(tilingData_->hcclA2avTilingInfo), a2avCcTiling)));
    }

    __aicore__ inline void Run()
    {
        if ASCEND_IS_AIV {
            return;
        }
        const uint32_t batchExpertNum = BatchExpertNum();
        const uint32_t expertTotalNum = ExpertNum();
        const uint32_t batchCount = (expertTotalNum + batchExpertNum - 1U) / batchExpertNum;
        // 提交方式改造：由“每批 等待->再提交下一批”改为“先把多批一次性下发，再逐批 等待->计算”。
        // 窗口 inFlight = min(总批数, MAX_INFLIGHT_BATCH)：
        //   - 批数 <= MAX_INFLIGHT_BATCH 时为“全量一次提交”，所有 AllToAllV 先全部在飞；
        //   - 批数更多时按窗口流水，保证任意时刻不超过 MAX_INFLIGHT_BATCH 个在飞。
        // 这样通信提交不再排在 WaitBatch() 之后，批间不再出现通信引擎空档（idle）。
        const uint32_t inFlight = MinU32(batchCount, MAX_INFLIGHT_BATCH);

        for (uint32_t batch = 0U; batch < inFlight; ++batch) {
            const uint32_t startExpertIdx = batch * batchExpertNum;
            SubmitBatch(startExpertIdx, MinU32(batchExpertNum, expertTotalNum - startExpertIdx), batch);
        }
        if (tilingData_->isNeedMM) {
            RunSharedExpertMatmul();
        }

        for (uint32_t batch = 0U; batch < batchCount; ++batch) {
            const uint32_t slot = batch % inFlight;
            const uint32_t startExpertIdx = batch * batchExpertNum;
            const uint32_t actualExpertNum = MinU32(batchExpertNum, expertTotalNum - startExpertIdx);
            WaitBatch(slot);
            RunRoutedExpertMatmul(startExpertIdx, actualExpertNum);

            const uint32_t nextBatch = batch + inFlight;
            if (nextBatch < batchCount) {
                const uint32_t nextStart = nextBatch * batchExpertNum;
                SubmitBatch(nextStart, MinU32(batchExpertNum, expertTotalNum - nextStart), nextBatch % inFlight);
            }
        }

        SyncAicCores();
        hccl_.Finalize();
    }

private:
    static constexpr uint64_t WORKSPACE_ALIGN = 512U;
    static constexpr uint32_t A2AV_GMM_MAX_RANK_NUM = 256U;
    // 非阻塞 AllToAllV 在飞 handle 上限。批数 <= 该值时即为“全量一次提交”；
    // 取值与已验证的 QuantA2avCommOp 一致（GMM_A2AV_MAX_BATCH_NUM = 8）。
    static constexpr uint32_t MAX_INFLIGHT_BATCH = 8U;
    // L1 K window must be aligned to 16 elements (32B).
    static constexpr uint64_t L1_K_ALIGN_ELEMS = 16U;
    static constexpr uint16_t AIC_SYNC_EVENT_ID = 3U;
    static constexpr uint8_t GROUP_LIST_TYPE_OFFSET = 0U;
    static constexpr uint8_t GROUP_LIST_TYPE_SPARSE = 2U;
    static constexpr AscendC::HcclDataType X_HCCL_DATA_TYPE = GetA2avGmmFpDataType<AType>();

    using LayoutA = asc::te::nd_ext_layout_ptn;
    using LayoutB = AscendC::Std::conditional_t<TransB, asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn>;
    using LayoutC = asc::te::nd_ext_layout_ptn;
    using LayoutBias = asc::te::nd_ext_layout_ptn;
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerGmmSwatWithTailSplit;
    using DispatchPolicy = Blaze::Gemm::MatmulMultiBlockBasic<0, 0, Blaze::Gemm::KernelMmadMultiBlockBasic, 0>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType, LayoutA, BType, LayoutB, CType, LayoutC,
                                                    float, LayoutBias>;
    using GmmKernel = Blaze::Gemm::Kernel::GroupedMatmulKernel<ProblemShape, BlockMmad, BlockScheduler,
                                                               Blaze::Gemm::Kernel::GroupedMatmulMode::NON_QUANT>;

    using MmLayoutB = AscendC::Std::conditional_t<TransMmB, asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn>;
    using MmBlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType, LayoutA, BType, MmLayoutB, CType, LayoutC,
                                                      float, LayoutBias>;
    using MmKernel = Blaze::Gemm::Kernel::GroupedMatmulKernel<ProblemShape, MmBlockMmad, BlockScheduler,
                                                              Blaze::Gemm::Kernel::GroupedMatmulMode::NON_QUANT>;

    static __aicore__ inline uint64_t AlignUp(uint64_t value, uint64_t align)
    {
        return align == 0U ? 0U : (value + align - 1U) / align * align;
    }

    __aicore__ inline uint32_t MinU32(uint32_t lhs, uint32_t rhs) const
    {
        return lhs < rhs ? lhs : rhs;
    }

    __aicore__ inline void SyncAicCores()
    {
        AscendC::CrossCoreSetFlag<0, PIPE_FIX>(AIC_SYNC_EVENT_ID);
        AscendC::CrossCoreWaitFlag(AIC_SYNC_EVENT_ID);
    }

    __aicore__ inline uint32_t RankSize() const
    {
        return static_cast<uint32_t>(tilingData_->taskTilingInfo.epWorldSize);
    }

    __aicore__ inline uint32_t ExpertNum() const
    {
        return static_cast<uint32_t>(tilingData_->taskTilingInfo.e);
    }

    __aicore__ inline uint32_t BatchExpertNum() const
    {
        if (tilingData_->isPermuteOut) {
            return 1U;
        }
        const uint32_t batchExpertNum = static_cast<uint32_t>(tilingData_->taskTilingInfo.expertNum);
        return batchExpertNum == 0U ? 1U : batchExpertNum;
    }

    __aicore__ inline uint32_t GetSendRows(uint32_t expertIdx, uint32_t peer) const
    {
        return static_cast<uint32_t>(tilingData_->taskTilingInfo.sendCnt[peer * ExpertNum() + expertIdx]);
    }

    __aicore__ inline uint32_t GetRecvRows(uint32_t expertIdx, uint32_t peer) const
    {
        return static_cast<uint32_t>(tilingData_->taskTilingInfo.recvCnt[peer * ExpertNum() + expertIdx]);
    }

    __aicore__ inline void BuildGroupLists()
    {
        __gm__ int64_t* sparseGroupList = reinterpret_cast<__gm__ int64_t*>(sparseGroupListGM_);
        const uint32_t expertTotalNum = ExpertNum();
        const uint32_t rankSize = RankSize();
        for (uint32_t expert = 0U; expert < expertTotalNum; ++expert) {
            for (uint32_t peer = 0U; peer < rankSize; ++peer) {
                const uint32_t segment = expert * rankSize + peer;
                sparseGroupList[segment * 2U] = static_cast<int64_t>(expert);
                sparseGroupList[segment * 2U + 1U] = static_cast<int64_t>(GetRecvRows(expert, peer));
            }
        }
        BuildGroupOffsetTables();
        *reinterpret_cast<__gm__ int64_t*>(mmGroupListGM_) = static_cast<int64_t>(tilingData_->taskTilingInfo.BS);
        SyncAicCores();
    }

    __aicore__ inline void BuildGroupOffsetTables()
    {
        __gm__ uint64_t* aOffsets = reinterpret_cast<__gm__ uint64_t*>(aGroupOffsetTableGM_);
        const uint64_t dataAxis = tilingData_->taskTilingInfo.H1;
        const uint32_t batchExpertNum = BatchExpertNum();
        const uint32_t expertTotalNum = ExpertNum();
        const uint32_t rankSize = RankSize();
        uint64_t batchBaseRow = 0U;
        for (uint32_t start = 0U; start < expertTotalNum; start += batchExpertNum) {
            const uint32_t actualExpertNum = MinU32(batchExpertNum, expertTotalNum - start);
            uint64_t rankBaseRow = batchBaseRow;
            for (uint32_t peer = 0U; peer < rankSize; ++peer) {
                uint64_t expertRowOffset = rankBaseRow;
                for (uint32_t e = 0U; e < actualExpertNum; ++e) {
                    const uint32_t expert = start + e;
                    const uint32_t segment = expert * rankSize + peer;
                    aOffsets[segment] = expertRowOffset * dataAxis;
                    expertRowOffset += GetRecvRows(expert, peer);
                }
                rankBaseRow = expertRowOffset;
            }
            batchBaseRow = rankBaseRow;
        }
    }

    __aicore__ inline uint64_t GetExpertStartRow(uint32_t expertIdx) const
    {
        uint64_t rows = 0U;
        for (uint32_t previous = 0U; previous < expertIdx; ++previous) {
            for (uint32_t peer = 0U; peer < RankSize(); ++peer) {
                rows += GetRecvRows(previous, peer);
            }
        }
        return rows;
    }

    __aicore__ inline void PrepareBatchCommunication(uint32_t startExpertIdx, uint32_t expertNum)
    {
        const uint64_t dataAxis = tilingData_->taskTilingInfo.H1;
        uint64_t sendPeerBaseRow = 0U;
        uint64_t recvRowOffset = GetExpertStartRow(startExpertIdx);

        for (uint32_t peer = 0U; peer < RankSize(); ++peer) {
            uint64_t sendExpertOffset = 0U;
            uint64_t sendPeerRows = 0U;
            for (uint32_t e = 0U; e < ExpertNum(); ++e) {
                const uint64_t rows = GetSendRows(e, peer);
                if (e < startExpertIdx) {
                    sendExpertOffset += rows;
                }
                sendPeerRows += rows;
            }

            uint64_t sendRows = 0U;
            uint64_t recvRows = 0U;
            for (uint32_t e = 0U; e < expertNum; ++e) {
                sendRows += GetSendRows(startExpertIdx + e, peer);
                recvRows += GetRecvRows(startExpertIdx + e, peer);
            }
            dataSendCount_[peer] = sendRows * dataAxis;
            dataSendOffset_[peer] = (sendPeerBaseRow + sendExpertOffset) * dataAxis;
            dataRecvCount_[peer] = recvRows * dataAxis;
            dataRecvOffset_[peer] = recvRowOffset * dataAxis;

            sendPeerBaseRow += sendPeerRows;
            recvRowOffset += recvRows;
        }
    }

    __aicore__ inline void SubmitBatch(uint32_t startExpertIdx, uint32_t expertNum, uint32_t slot)
    {
        // send/recv 计数与偏移在 AlltoAllV 下发时即被 HCCL 消费（与 hccl_a2av_op / QuantA2avCommOp 的用法一致），
        // 因此可复用同一份 dataSend*/dataRecv* 缓冲，仅按 slot 保存每批各自的 handle。
        PrepareBatchCommunication(startExpertIdx, expertNum);
        dataHandles_[slot] =
            hccl_.template AlltoAllV<true>(xGM_, dataSendCount_, dataSendOffset_, X_HCCL_DATA_TYPE, dataRecvGM_,
                                           dataRecvCount_, dataRecvOffset_, X_HCCL_DATA_TYPE);
    }

    __aicore__ inline void WaitBatch(uint32_t slot)
    {
        hccl_.Wait(dataHandles_[slot]);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void RunRoutedExpertMatmul(uint32_t startExpertIdx, uint32_t expertNum)
    {
        int64_t expertRows = 0;
        for (uint32_t e = 0U; e < expertNum; ++e) {
            for (uint32_t peer = 0U; peer < RankSize(); ++peer) {
                expertRows += static_cast<int64_t>(GetRecvRows(startExpertIdx + e, peer));
            }
        }
        if (expertRows == 0) {
            return;
        }

        const uint64_t expertStartRow = GetExpertStartRow(startExpertIdx);
        const uint64_t k = tilingData_->taskTilingInfo.H1;
        const uint64_t n = tilingData_->taskTilingInfo.N1;
        typename GmmKernel::GMMTiling gmmTiling{};
        FillGmmTiling(gmmTiling, tilingData_->gmmApaceTilingData, expertNum * RankSize(), expertRows, n, k,
                      GROUP_LIST_TYPE_SPARSE);

        typename GmmKernel::Params params{};
        params.problemShape = ProblemShape{expertRows, static_cast<int64_t>(n), static_cast<int64_t>(k), 0};
        params.mmadAddrs.aGmAddr = dataRecvGM_;
        params.mmadAddrs.bGmAddr = weightGM_;
        params.mmadAddrs.cGmAddr = yGM_ + expertStartRow * n * sizeof(CType);
        params.mmadAddrs.biasGmAddr = nullptr;
        params.groupListGmAddr = sparseGroupListGM_ + startExpertIdx * RankSize() * 2U * sizeof(int64_t);
        params.gmmParams = gmmTiling;
        params.groupOffsetTables.aGroupAddrTable =
            reinterpret_cast<const __gm__ uint64_t*>(aGroupOffsetTableGM_) + startExpertIdx * RankSize();

        {
            GmmKernel kernel;
            kernel(params);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void RunSharedExpertMatmul()
    {
        typename MmKernel::GMMTiling mmTiling{};
        const uint64_t m = tilingData_->taskTilingInfo.BS;
        const uint64_t n = tilingData_->taskTilingInfo.N2;
        const uint64_t k = tilingData_->taskTilingInfo.H2;
        FillGmmTiling(mmTiling, tilingData_->mmApaceTilingData, 1U, m, n, k, GROUP_LIST_TYPE_OFFSET);

        typename MmKernel::Params params{};
        params.problemShape =
            ProblemShape{static_cast<int64_t>(m), static_cast<int64_t>(n), static_cast<int64_t>(k), 0};
        params.mmadAddrs.aGmAddr = mmXGM_;
        params.mmadAddrs.bGmAddr = mmWeightGM_;
        params.mmadAddrs.cGmAddr = mmYGM_;
        params.mmadAddrs.biasGmAddr = nullptr;
        params.groupListGmAddr = mmGroupListGM_;
        params.gmmParams = mmTiling;
        params.groupOffsetTables = {};

        {
            MmKernel kernel;
            kernel(params);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    template <typename GmmTiling>
    __aicore__ inline void FillGmmTiling(GmmTiling& out, const GroupedTilingData& in, uint32_t groupNum, int64_t m,
                                         int64_t n, int64_t k, uint8_t groupListType)
    {
        out.groupNum = groupNum;
        out.m = m;
        out.n = n;
        out.k = k;
        out.baseM = in.baseM;
        out.baseN = in.baseN;
        out.baseK = in.baseK;
        // host 下发的是 min(stepK * baseK, k) 裸值；L1 K 窗口需 16 元素(32B)对齐，且至少覆盖一个 baseK 分块。
        const uint64_t kAL1 = AlignUp(in.kAL1, L1_K_ALIGN_ELEMS);
        const uint64_t kBL1 = AlignUp(in.kBL1, L1_K_ALIGN_ELEMS);
        out.kAL1 = static_cast<uint32_t>(kAL1 < in.baseK ? in.baseK : kAL1);
        out.kBL1 = static_cast<uint32_t>(kBL1 < in.baseK ? in.baseK : kBL1);
        out.scaleKL1 = 0U;
        out.isBias = in.isBias;
        out.dbL0C = in.dbL0C == 0U ? 1U : in.dbL0C;
        // GMM tiling 引擎按双缓冲计算 stepK/depth；kernel 侧固定使用 2 stage。
        out.l1BufferStage = 2U;
        out.groupListType = groupListType;
    }

private:
    const TilingDataType* tilingData_{nullptr};
    AscendC::Hccl<ServerType> hccl_;
    AscendC::HcclHandle dataHandles_[MAX_INFLIGHT_BATCH]{};

    GM_ADDR xGM_{nullptr};
    GM_ADDR weightGM_{nullptr};
    GM_ADDR yGM_{nullptr};
    GM_ADDR mmXGM_{nullptr};
    GM_ADDR mmWeightGM_{nullptr};
    GM_ADDR mmYGM_{nullptr};
    GM_ADDR dataRecvGM_{nullptr};
    GM_ADDR sparseGroupListGM_{nullptr};
    GM_ADDR aGroupOffsetTableGM_{nullptr};
    GM_ADDR mmGroupListGM_{nullptr};

    uint64_t dataSendCount_[A2AV_GMM_MAX_RANK_NUM] = {0};
    uint64_t dataSendOffset_[A2AV_GMM_MAX_RANK_NUM] = {0};
    uint64_t dataRecvCount_[A2AV_GMM_MAX_RANK_NUM] = {0};
    uint64_t dataRecvOffset_[A2AV_GMM_MAX_RANK_NUM] = {0};
};

} // namespace Apace
