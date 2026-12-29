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
 * \file quant_matmul_reduce_scatter_ubmem_impl.h
 * \brief ReduceScatter post-processing for QuantMatmulReduceScatter.
 */

#pragma once

#include "apace/core/aiv_comm/collective_comm_context.h"
#include "apace/core/aiv_comm/barrier/barrier_ubmem.h"
#include "apace/utils/apace_constant.h"
#include "quant_matmul_reduce_scatter_tiling_data.h"
#include "../../matmul/quant_batch_matmul/mc2_kernel_qbmm_mx_mix.h"
#include "tensor_api/experimental/vector_ops.h"
#include "apace/core/aiv_compute/asc_tensor_api_vector_compute.h"

namespace Apace {

using namespace AscendC;
using namespace Blaze::Gemm;

constexpr static uint64_t UB_ALIGN_BYTES = 32UL;
constexpr int32_t FLAG_ID_NUM_ONE = 1;
constexpr uint32_t DOUBLE_BUFFER_NUM_TWO = 2;
// 避开 epilogue/ReduceAdd 的 UB 使用区
constexpr uint32_t ENTRY_BARRIER_UB_OFFSET = 192U * 1024U;
constexpr uint32_t ENTRY_EPOCH_UB_OFFSET = ENTRY_BARRIER_UB_OFFSET + UB_ALIGN_BYTES;
// barrierBuf 前部为 TeamBarrier，64KB 起为状态握手槽
constexpr uint64_t STATUS_WIN_OFFSET = 64UL * 1024UL;
constexpr uint32_t BARRIER_FLAG_INT64_ELEMS = AivComm::BARRIER_FLAG_SIZE / sizeof(int64_t);

template <typename ProblemShape, class BlockMmad, class BlockEpilogue, class BlockScheduler>
class QuantMatmulReduceScatterImpl {
public:
    using KernelImpl = Kernel::Mc2QbmmMxUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using CType = typename BlockEpilogue::TypeC;
    using LayoutC = typename BlockMmad::LayoutC;
    using LayoutStatus = asc::te::nd_ext_layout_ptn;

    using MakeLayoutUB = asc::te::frame_layout_format<asc::te::nd_ext_layout_ptn, asc::te::layout_trait_default<CType>>;
    using CopyMakerGM2UB = decltype(asc::te::make_copy(asc::te::copy_gm_to_ub{}));
    using CopyMakerUB2GM = decltype(asc::te::make_copy(asc::te::copy_ub_to_gm{}));

    struct Params {
        typename KernelImpl::Params matmulKernelParams;
        GM_ADDR yGM{nullptr};
        GM_ADDR ubmemContext{nullptr};
    };

    __aicore__ inline QuantMatmulReduceScatterImpl() {}
    __aicore__ inline ~QuantMatmulReduceScatterImpl() {}

    __aicore__ inline void operator()(Params& params)
    {
        if ASCEND_IS_AIV {
            InitCommContext(params);
            EntryBarrier();
        }
        KernelImpl kernel;
        kernel(params.matmulKernelParams);

        if ASCEND_IS_AIV {
            ReduceAddInit(params);
            ReduceAddProcess();
        }
    }

private:
    __aicore__ inline void InitCommContext(const Params& params);
    __aicore__ inline void EntryBarrier();
    __aicore__ inline int64_t ReadBarrierEpoch();
    __aicore__ inline void ReduceAddInit(const Params& params);
    __aicore__ inline void ReduceAddProcess();
    __aicore__ inline void WriteStatusToWin();
    __aicore__ inline void ReadStatus();
    __aicore__ inline void ReadRemoteDataAdd();
    __aicore__ inline void SplitToCore(const uint32_t curSendCnt, const uint32_t curUseAivNum, const uint32_t coreId,
                                       uint32_t& startId, uint32_t& endId, uint32_t& sendNum);

private:
    __gm__ AivComm::CommUbmemContextPair* ctxPair_{nullptr};
    __gm__ AivComm::CommUbmemContext* winContext_{nullptr};
    __gm__ AivComm::CommUbmemContext* barrierCtx_{nullptr};
    AivComm::TeamBarrier teamBarrier_;
    int64_t epoch_{0};
    uint32_t rankId_{0};
    uint32_t coreVid_{0};
    uint32_t tpWorldSize_{0};
    uint64_t m_{0};
    uint64_t n_{0};
    GM_ADDR yGM_{0};

    CopyMakerGM2UB copyGM2UB_ = asc::te::make_copy(asc::te::copy_gm_to_ub{});
    CopyMakerUB2GM copyUB2GM_ = asc::te::make_copy(asc::te::copy_ub_to_gm{});
};

template <typename ProblemShape, class BlockMmad, class BlockEpilogue, class BlockScheduler>
__aicore__ inline void QuantMatmulReduceScatterImpl<ProblemShape, BlockMmad, BlockEpilogue,
                                                    BlockScheduler>::InitCommContext(const Params& params)
{
    ctxPair_ = (__gm__ AivComm::CommUbmemContextPair*)params.ubmemContext;
    winContext_ = &(ctxPair_->dataCtx);
    barrierCtx_ = &(ctxPair_->barrierCtx);
    rankId_ = winContext_->rankId;
    coreVid_ = AscendC::GetBlockIdx();
    tpWorldSize_ = winContext_->rankSize;
}

template <typename ProblemShape, class BlockMmad, class BlockEpilogue, class BlockScheduler>
__aicore__ inline void
QuantMatmulReduceScatterImpl<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>::EntryBarrier()
{
    auto barrierUb = asc::te::make_mem_ptr<asc::te::location::ub, uint8_t>(ENTRY_BARRIER_UB_OFFSET);
    teamBarrier_.Init(barrierUb.get(), barrierCtx_, tpWorldSize_, coreVid_);
    teamBarrier_.CrossDevice();
    if (coreVid_ < tpWorldSize_) {
        epoch_ = ReadBarrierEpoch();
    }
    AscendC::SyncAll<true>();
}

template <typename ProblemShape, class BlockMmad, class BlockEpilogue, class BlockScheduler>
__aicore__ inline int64_t
QuantMatmulReduceScatterImpl<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>::ReadBarrierEpoch()
{
    __gm__ int64_t* counterGm = reinterpret_cast<__gm__ int64_t*>(
        barrierCtx_->commBufferAddrs[rankId_] + static_cast<uint64_t>(tpWorldSize_) * AivComm::BARRIER_FLAG_SIZE +
        static_cast<uint64_t>(coreVid_) * AivComm::BARRIER_FLAG_SIZE);
    auto layoutStatus = asc::te::frame_layout_format<LayoutStatus, int64_t>{}(1, BARRIER_FLAG_INT64_ELEMS);
    auto ubEpochTensor = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::ub, int64_t>(ENTRY_EPOCH_UB_OFFSET), layoutStatus);
    auto gmEpochTensor = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(counterGm), layoutStatus);

    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(FLAG_ID_NUM_ONE);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(FLAG_ID_NUM_ONE);
    asc::te::copy(copyGM2UB_, ubEpochTensor, gmEpochTensor);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(FLAG_ID_NUM_ONE);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(FLAG_ID_NUM_ONE);

    auto epochUb = asc::te::make_mem_ptr<asc::te::location::ub, uint8_t>(ENTRY_EPOCH_UB_OFFSET);
    return *reinterpret_cast<__ubuf__ int64_t*>(epochUb.get());
}

template <typename ProblemShape, class BlockMmad, class BlockEpilogue, class BlockScheduler>
__aicore__ inline void QuantMatmulReduceScatterImpl<ProblemShape, BlockMmad, BlockEpilogue,
                                                    BlockScheduler>::ReduceAddInit(const Params& params)
{
    m_ = static_cast<uint64_t>(asc::te::get<MNK_M>(params.matmulKernelParams.problemShape));
    n_ = static_cast<uint64_t>(asc::te::get<MNK_N>(params.matmulKernelParams.problemShape));
    yGM_ = params.yGM;
}

template <typename ProblemShape, class BlockMmad, class BlockEpilogue, class BlockScheduler>
__aicore__ inline void
QuantMatmulReduceScatterImpl<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>::ReduceAddProcess()
{
    SyncAll<true>();
    WriteStatusToWin();
    ReadStatus();
    SyncAll<true>();

    ReadRemoteDataAdd();
}

template <typename ProblemShape, class BlockMmad, class BlockEpilogue, class BlockScheduler>
__aicore__ inline void
QuantMatmulReduceScatterImpl<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>::SplitToCore(
    const uint32_t curSendCnt, const uint32_t curUseCoreNum, const uint32_t coreId, uint32_t& startId, uint32_t& endId,
    uint32_t& sendNum)
{
    sendNum = curSendCnt / curUseCoreNum;
    uint32_t remainderNum = curSendCnt % curUseCoreNum;
    startId = sendNum * coreId;
    if (coreId < remainderNum) {
        sendNum += 1;
        startId += coreId;
    } else {
        startId += remainderNum;
    }
    endId = startId + sendNum;
}

template <typename ProblemShape, class BlockMmad, class BlockEpilogue, class BlockScheduler>
__aicore__ inline void
QuantMatmulReduceScatterImpl<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>::ReadRemoteDataAdd()
{
    uint32_t startRowId = 0;
    uint32_t endRowId = 0;
    uint32_t rowNum = 0;
    uint32_t tokenIndex = 0;
    if (tpWorldSize_ == 0) {
        return;
    }
    uint64_t tpRankM = tpWorldSize_ == 0 ? m_ : (m_ / tpWorldSize_);
    SplitToCore(tpRankM, GetBlockNum() * 2, coreVid_, startRowId, endRowId, rowNum);

    auto layoutTensorC = asc::te::frame_layout_format<LayoutC, CType>{}(m_, n_);
    auto layoutTensorY = asc::te::frame_layout_format<LayoutC, CType>{}(tpRankM, n_);
    auto gmC = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>((
                                        __gm__ CType*)(winContext_->commBufferAddrs[rankId_] +
                                                       APACE_MTE_STATE_WIN_SIZE + rankId_ * APACE_EP_RANK_OFFSET_STEP)),
                                    layoutTensorC);
    auto gmY = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>((__gm__ CType*)yGM_), layoutTensorY);

    uint64_t rowPaddedBytes =
        Blaze::Gemm::CeilDiv(static_cast<uint64_t>(n_ * sizeof(CType)), UB_ALIGN_BYTES) * UB_ALIGN_BYTES;
    uint64_t paddingN = rowPaddedBytes / sizeof(CType);

    const uint64_t sumFp32Offset = 0;
    const uint64_t inputBaseOffset = paddingN * sizeof(float);
    auto vectorLayout = asc::te::make_layout(asc::te::make_shape(paddingN));

    if (tpWorldSize_ <= 4) {
        // 全量预取：一次性搬入ranksize份单行数据，MTE2流水不断
        const uint64_t scratchFp32Offset = inputBaseOffset + tpWorldSize_ * paddingN * sizeof(CType);
        const uint64_t sumBf16Offset = scratchFp32Offset + paddingN * sizeof(float);
        auto sumFp32UbVecTensor =
            asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, float>(sumFp32Offset), vectorLayout);
        auto scratchFp32UbVecTensor =
            asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, float>(scratchFp32Offset), vectorLayout);
        auto sumBf16UbTensor = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, CType>(sumBf16Offset),
                                                    MakeLayoutUB{}(1, paddingN));
        auto sumBf16UbVecTensor =
            asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, CType>(sumBf16Offset), vectorLayout);

        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(FLAG_ID_NUM_ONE);
        for (uint32_t tileIdx = 0; tileIdx < rowNum; ++tileIdx) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(FLAG_ID_NUM_ONE);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(FLAG_ID_NUM_ONE);
            tokenIndex = startRowId + tileIdx;

            for (uint32_t tpIndex = 0; tpIndex < tpWorldSize_; ++tpIndex) {
                uint32_t mPos = tokenIndex + tpIndex * tpRankM;
                const uint64_t inputOffset = inputBaseOffset + tpIndex * paddingN * sizeof(CType);
                auto ubTensor = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, CType>(inputOffset),
                                                     MakeLayoutUB{}(1, paddingN));
                auto gmTensor = gmC.slice(asc::te::make_coord(mPos, 0), asc::te::make_shape(1, n_));
                asc::te::copy(copyGM2UB_, ubTensor, gmTensor);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(FLAG_ID_NUM_ONE);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(FLAG_ID_NUM_ONE);

            for (uint32_t tpIndex = 0; tpIndex < tpWorldSize_; ++tpIndex) {
                const uint64_t inputOffset = inputBaseOffset + tpIndex * paddingN * sizeof(CType);
                auto ubVecTensor = asc::te::make_tensor(
                    asc::te::make_mem_ptr<asc::te::location::ub, CType>(inputOffset), vectorLayout);
                if (tpIndex == 0) { // 第一份数据直接覆盖sum，其余做add
                    cast_reg_loop(ubVecTensor, sumFp32UbVecTensor, paddingN); // src, dst
                } else {
                    cast_reg_loop(ubVecTensor, scratchFp32UbVecTensor, paddingN); // src, dst
                    AscendC::PipeBarrier<PIPE_V>();
                    compute_add(sumFp32UbVecTensor, scratchFp32UbVecTensor, sumFp32UbVecTensor, paddingN);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(FLAG_ID_NUM_ONE);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(FLAG_ID_NUM_ONE);

            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(FLAG_ID_NUM_ONE);
            auto gmOutTensor = gmY.slice(asc::te::make_coord(tokenIndex, 0), asc::te::make_shape(1, n_));
            AscendC::PipeBarrier<PIPE_V>();
            cast_reg_loop(sumFp32UbVecTensor, sumBf16UbVecTensor, paddingN); // src, dst
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(FLAG_ID_NUM_ONE);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(FLAG_ID_NUM_ONE);
            asc::te::copy(copyUB2GM_, gmOutTensor, sumBf16UbTensor);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(FLAG_ID_NUM_ONE);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(FLAG_ID_NUM_ONE);
    } else {
        // ranksize >= 4时double buffer：每两份数据搬入就做一次计算，然后循环
        const uint64_t scratchFp32Offset = inputBaseOffset + DOUBLE_BUFFER_NUM_TWO * paddingN * sizeof(CType);
        const uint64_t sumBf16Offset = scratchFp32Offset + paddingN * sizeof(float);
        auto sumFp32UbVecTensor =
            asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, float>(sumFp32Offset), vectorLayout);
        auto scratchFp32UbVecTensor =
            asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, float>(scratchFp32Offset), vectorLayout);
        auto sumBf16UbTensor = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, CType>(sumBf16Offset),
                                                    MakeLayoutUB{}(1, paddingN));
        auto sumBf16UbVecTensor =
            asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, CType>(sumBf16Offset), vectorLayout);

        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(FLAG_ID_NUM_ONE);
        for (uint32_t tileIdx = 0; tileIdx < rowNum; ++tileIdx) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(FLAG_ID_NUM_ONE);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(FLAG_ID_NUM_ONE);
            tokenIndex = startRowId + tileIdx;

            for (uint32_t groupStart = 0; groupStart < tpWorldSize_; groupStart += DOUBLE_BUFFER_NUM_TWO) {
                for (uint32_t offsetIdx = 0; offsetIdx < DOUBLE_BUFFER_NUM_TWO; ++offsetIdx) {
                    uint32_t tpIndex = groupStart + offsetIdx;
                    if (tpIndex >= tpWorldSize_) {
                        break;
                    }
                    uint32_t mPos = tokenIndex + tpIndex * tpRankM;
                    const uint64_t inputOffset = inputBaseOffset + offsetIdx * paddingN * sizeof(CType);
                    auto ubTensor = asc::te::make_tensor(
                        asc::te::make_mem_ptr<asc::te::location::ub, CType>(inputOffset), MakeLayoutUB{}(1, paddingN));
                    auto gmTensor = gmC.slice(asc::te::make_coord(mPos, 0), asc::te::make_shape(1, n_));
                    asc::te::copy(copyGM2UB_, ubTensor, gmTensor);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(FLAG_ID_NUM_ONE);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(FLAG_ID_NUM_ONE);

                for (uint32_t offsetIdx = 0; offsetIdx < DOUBLE_BUFFER_NUM_TWO; ++offsetIdx) {
                    uint32_t tpIndex = groupStart + offsetIdx;
                    if (tpIndex >= tpWorldSize_) {
                        break;
                    }
                    const uint64_t inputOffset = inputBaseOffset + offsetIdx * paddingN * sizeof(CType);
                    auto ubVecTensor = asc::te::make_tensor(
                        asc::te::make_mem_ptr<asc::te::location::ub, CType>(inputOffset), vectorLayout);
                    if (tpIndex == 0) {
                        cast_reg_loop(ubVecTensor, sumFp32UbVecTensor, paddingN); // src, dst
                    } else {
                        cast_reg_loop(ubVecTensor, scratchFp32UbVecTensor, paddingN); // src, dst
                        AscendC::PipeBarrier<PIPE_V>();
                        compute_add(sumFp32UbVecTensor, scratchFp32UbVecTensor, sumFp32UbVecTensor, paddingN);
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(FLAG_ID_NUM_ONE);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(FLAG_ID_NUM_ONE);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(FLAG_ID_NUM_ONE);
            auto gmOutTensor = gmY.slice(asc::te::make_coord(tokenIndex, 0), asc::te::make_shape(1, n_));
            AscendC::PipeBarrier<PIPE_V>();
            cast_reg_loop(sumFp32UbVecTensor, sumBf16UbVecTensor, paddingN); // src, dst
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(FLAG_ID_NUM_ONE);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(FLAG_ID_NUM_ONE);
            asc::te::copy(copyUB2GM_, gmOutTensor, sumBf16UbTensor);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(FLAG_ID_NUM_ONE);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(FLAG_ID_NUM_ONE);
    }
}

template <typename ProblemShape, class BlockMmad, class BlockEpilogue, class BlockScheduler>
__aicore__ inline void
QuantMatmulReduceScatterImpl<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>::WriteStatusToWin()
{
    if (coreVid_ >= tpWorldSize_) {
        return;
    }
    auto layoutStatus = asc::te::frame_layout_format<LayoutStatus, int64_t>{}(1, BARRIER_FLAG_INT64_ELEMS);
    auto ubStatusTensor = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, int64_t>(0), layoutStatus);
    auto gmStatusTensor = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::gm>(
            reinterpret_cast<__gm__ int64_t*>(barrierCtx_->commBufferAddrs[coreVid_] + STATUS_WIN_OFFSET +
                                              static_cast<uint64_t>(rankId_) * AivComm::BARRIER_FLAG_SIZE)),
        layoutStatus);

    auto statusUb = asc::te::make_mem_ptr<asc::te::location::ub, uint8_t>(0);
    *reinterpret_cast<__ubuf__ int64_t*>(statusUb.get()) = epoch_;
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(FLAG_ID_NUM_ONE);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(FLAG_ID_NUM_ONE);
    asc::te::copy(copyUB2GM_, gmStatusTensor, ubStatusTensor);
}

template <typename ProblemShape, class BlockMmad, class BlockEpilogue, class BlockScheduler>
__aicore__ inline void
QuantMatmulReduceScatterImpl<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>::ReadStatus()
{
    if (coreVid_ >= tpWorldSize_) {
        return;
    }

    uint32_t ubStatusOffset = UB_ALIGN_BYTES * 1;
    auto layoutStatus = asc::te::frame_layout_format<LayoutStatus, int64_t>{}(1, BARRIER_FLAG_INT64_ELEMS);
    auto ubStatusTensor =
        asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, int64_t>(ubStatusOffset), layoutStatus);
    auto gmStatusTensor = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::gm>(
            reinterpret_cast<__gm__ int64_t*>(barrierCtx_->commBufferAddrs[rankId_] + STATUS_WIN_OFFSET +
                                              static_cast<uint64_t>(coreVid_) * AivComm::BARRIER_FLAG_SIZE)),
        layoutStatus);
    auto statusUb = asc::te::make_mem_ptr<asc::te::location::ub, uint8_t>(ubStatusOffset);

    int64_t flag = -1;
    while (flag != epoch_) {
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(FLAG_ID_NUM_ONE);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(FLAG_ID_NUM_ONE);
        asc::te::copy(copyGM2UB_, ubStatusTensor, gmStatusTensor);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(FLAG_ID_NUM_ONE);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(FLAG_ID_NUM_ONE);
        flag = *reinterpret_cast<__ubuf__ int64_t*>(statusUb.get());
    }
}

} // namespace Apace
