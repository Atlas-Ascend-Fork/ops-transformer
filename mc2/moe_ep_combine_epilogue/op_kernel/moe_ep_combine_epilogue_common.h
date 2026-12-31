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
 * \file moe_ep_combine_epilogue_common.h
 * \brief Window initialization and completion protocol shared by Combine Epilogue kernels.
 */
#ifndef MOE_EP_COMBINE_EPILOGUE_COMMON_H
#define MOE_EP_COMBINE_EPILOGUE_COMMON_H

#if __has_include("version/asc_devkit_version.h") && __has_include("version/hcomm_version.h")
#include "version/asc_devkit_version.h"
#include "version/hcomm_version.h"

#if (ASC_DEVKIT_VERSION_NUM >= 90200000) && (HCOMM_VERSION_NUM >= 90200000)
#define ENABLE_MOE_EP_COMBINE_EPILOGUE_KERNEL
#endif

#endif

#if ASC_DEVKIT_MAJOR >= 9
#include "basic_api/kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

#include "kernel_tiling/kernel_tiling.h"
#include "adv_api/reduce/reduce.h"
#include "adv_api/reduce/sum.h"
#include <cstddef>
#include "../../common/op_kernel/mc2_distribute_base.h"
#include "../../common/op_kernel/mc2_kernel_utils.h"
#include "../../common/op_kernel/mc2_kernel_context.h"
#include "../../common/moe/op_kernel/moe_ep_exception_dump_writer.h"
#include "../../common/moe/op_kernel/moe_shared_jetty_context.h"
#include "../../common/moe/op_kernel/moe_ep_send_completion.h"

#include "moe_ep_combine_epilogue_tiling_key.h"
#include "moe_ep_combine_epilogue_tiling.h"

namespace MoeEpCombineEpilogueImpl {

#if defined(ENABLE_MOE_EP_COMBINE_EPILOGUE_KERNEL)

using namespace AscendC;

static constexpr uint32_t WIN_ADDR_ALIGN = 512;
constexpr uint64_t UB_ALIGN = 32UL;
constexpr uint32_t STATE_OFFSET = 32U;
constexpr uint64_t ALIGNED_LEN_256 = 256UL;

class MoeEpCombineCompletion {
public:
    template <typename Context, bool ClosOnly>
    __aicore__ inline void Init(GM_ADDR context, GM_ADDR tilingGM, TPipe* pipe,
                                const MoeEpCombineEpilogueInfo* tilingData);

    template <bool ClosOnly>
    __aicore__ inline void WaitForCompletion();

    template <typename Context>
    __aicore__ inline void DrainChannels();

    __aicore__ inline GM_ADDR GetDataWindowAddr() const;
    __aicore__ inline GM_ADDR GetFlagWindowAddr() const;
    __aicore__ inline uint32_t GetChannelCount() const;
    __aicore__ inline uint32_t GetEpRankId() const;
    __aicore__ inline void RecordWaitDone();
    __aicore__ inline void RecordOutputDone();

    template <bool ClosOnly>
    __aicore__ inline uint32_t GetCompletionChannelCount();

private:
    TPipe* tpipe_{nullptr};
    GM_ADDR mc2Context_{nullptr};
    GM_ADDR flagsWin_{nullptr};
    GM_ADDR dataWin_{nullptr};
    uint32_t epRankId_{0}; // Local EP rank executing Combine Epilogue, i.e. the receiver rank.
    uint32_t epWorldSize_{0};
    uint32_t combineChannelCount_{1};
    uint32_t aivNum_{0};
    uint32_t aivId_{0};
    MoeEpExceptionDump::MoeEpCoreDiagWriter diagWriter_;
    TBuf<> stateBuf_;
    TBuf<> waitSumBuf_;

    __aicore__ inline bool WaitDispatch(uint32_t completionChannelCount);

    __aicore__ inline void ClearCompletionFlags();
};

template <typename Context, bool ClosOnly>
__aicore__ inline void MoeEpCombineCompletion::Init(GM_ADDR context, GM_ADDR tilingGM, TPipe* pipe,
                                                    const MoeEpCombineEpilogueInfo* tilingData)
{
    tpipe_ = pipe;
    aivId_ = GetBlockIdx();
    aivNum_ = tilingData->aivNum;
    epWorldSize_ = tilingData->cfg.epWorldSize;
    mc2Context_ = context;
    auto ctx = reinterpret_cast<__gm__ Context*>(context);
    epRankId_ = ctx->epRankId;
    if constexpr (ClosOnly) {
        combineChannelCount_ = ctx->sharedJettyNum;
    } else {
        combineChannelCount_ = ctx->channelsPerRank == 0U ? 1U : ctx->channelsPerRank;
    }
    GM_ADDR localWin = reinterpret_cast<GM_ADDR>(ctx->epHcclBuffer[epRankId_]);
    dataWin_ = localWin + tilingData->combineDataWinOffset;
    flagsWin_ = localWin + tilingData->combineStateWinOffset;
#if defined(ASCENDC_OOM) && ASCENDC_OOM == 1
    OOMCheckAddrRange<uint8_t>(tilingGM, sizeof(MoeEpCombineEpilogueTilingData));
    OOMCheckAddrRange<uint8_t>(localWin, tilingData->totalWinSizeEp);
#endif
    constexpr size_t metadataOffset = offsetof(MoeEpCombineEpilogueTilingData, moeEpCombineEpilogueInfo) +
                                      offsetof(MoeEpCombineEpilogueInfo, dumpMetadata);
    MoeEpExceptionDump::WriteMetadata<Context>(context, tilingGM + metadataOffset);
    diagWriter_.Init<Context>(context, MOE_EP_CORE_DIAG_COMBINE_EPILOGUE, tpipe_);
    diagWriter_.RunPosRecord(MOE_EP_COMBINE_EPILOGUE_RUN_POS_INIT_DONE);
}

template <bool ClosOnly>
__aicore__ inline void MoeEpCombineCompletion::WaitForCompletion()
{
    uint32_t completionChannelCount = GetCompletionChannelCount<ClosOnly>();
    uint32_t totalFlagCount = epWorldSize_ * combineChannelCount_;
    uint32_t flagBufferBytes = totalFlagCount * STATE_OFFSET;
    tpipe_->InitBuffer(stateBuf_, flagBufferBytes);
    tpipe_->InitBuffer(waitSumBuf_, UB_ALIGN);
    if (aivId_ == 0U) {
        while (!WaitDispatch(completionChannelCount)) {
        }
        ClearCompletionFlags();
    }
    SyncAll<true>();
    diagWriter_.RunPosRecord(MOE_EP_COMBINE_EPILOGUE_RUN_POS_WAIT_DONE);
}

template <typename Context>
__aicore__ inline void MoeEpCombineCompletion::DrainChannels()
{
    MoeEpCompletion::DrainChannels(reinterpret_cast<__gm__ Context*>(mc2Context_), epWorldSize_, tpipe_);
}

__aicore__ inline GM_ADDR MoeEpCombineCompletion::GetDataWindowAddr() const
{
    return dataWin_;
}

__aicore__ inline GM_ADDR MoeEpCombineCompletion::GetFlagWindowAddr() const
{
    return flagsWin_;
}

__aicore__ inline uint32_t MoeEpCombineCompletion::GetChannelCount() const
{
    return combineChannelCount_;
}

__aicore__ inline uint32_t MoeEpCombineCompletion::GetEpRankId() const
{
    return epRankId_;
}

__aicore__ inline void MoeEpCombineCompletion::RecordWaitDone()
{
    diagWriter_.RunPosRecord(MOE_EP_COMBINE_EPILOGUE_RUN_POS_WAIT_DONE);
}

__aicore__ inline void MoeEpCombineCompletion::RecordOutputDone()
{
    diagWriter_.RunPosRecord(MOE_EP_COMBINE_EPILOGUE_RUN_POS_OUTPUT_DONE);
}

template <bool ClosOnly>
__aicore__ inline uint32_t MoeEpCombineCompletion::GetCompletionChannelCount()
{
    if constexpr (ClosOnly) {
        return combineChannelCount_;
    }
    if (aivNum_ < epWorldSize_) {
        return 1U;
    }
    uint32_t maxChannelAivNum = epWorldSize_ * combineChannelCount_;
    if (aivNum_ > maxChannelAivNum) {
        return combineChannelCount_;
    }
    uint32_t baseGroupSize = aivNum_ / epWorldSize_;
    uint32_t remainder = aivNum_ % epWorldSize_;
    return baseGroupSize + ((epRankId_ < remainder) ? 1U : 0U);
}

__aicore__ inline bool MoeEpCombineCompletion::WaitDispatch(uint32_t completionChannelCount)
{
    LocalTensor<uint32_t> stateTensor = stateBuf_.Get<uint32_t>();
    LocalTensor<uint32_t> waitSum = waitSumBuf_.Get<uint32_t>();

    uint32_t totalFlagCount = epWorldSize_ * combineChannelCount_;
    GlobalTensor<uint32_t> stateGMTensor;
    stateGMTensor.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(flagsWin_));
    DataCopyParams params = {static_cast<uint16_t>(totalFlagCount), 1U,
                             static_cast<uint16_t>((WIN_ADDR_ALIGN - UB_ALIGN) / UB_ALIGN), 0U};
    DataCopy(stateTensor, stateGMTensor, params);
    SyncFunc<AscendC::HardEvent::MTE2_V>();
    uint32_t shape[] = {totalFlagCount, UB_ALIGN / sizeof(uint32_t)};
    ReduceSum<uint32_t, AscendC::Pattern::Reduce::RA, false>(waitSum, stateTensor, shape, true);
    SyncFunc<AscendC::HardEvent::V_S>();
    uint32_t expectedFlagSum = epWorldSize_ * completionChannelCount;
    return waitSum.GetValue(0) == expectedFlagSum;
}

__aicore__ inline void MoeEpCombineCompletion::ClearCompletionFlags()
{
    LocalTensor<uint32_t> stateTensor = stateBuf_.Get<uint32_t>();
    uint32_t totalFlagCount = epWorldSize_ * combineChannelCount_;
    SyncFunc<AscendC::HardEvent::S_V>();
    Duplicate<uint32_t>(stateTensor, 0U, totalFlagCount * STATE_OFFSET / sizeof(uint32_t));
    SyncFunc<AscendC::HardEvent::V_MTE3>();

    GlobalTensor<uint32_t> stateGMTensor;
    stateGMTensor.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(flagsWin_));
    DataCopyParams clearParams = {static_cast<uint16_t>(totalFlagCount), 1U, 0U,
                                  static_cast<uint16_t>((WIN_ADDR_ALIGN - UB_ALIGN) / UB_ALIGN)};
    DataCopy(stateGMTensor, stateTensor, clearParams);
    SyncFunc<AscendC::HardEvent::MTE3_S>();
}

#endif
} // namespace MoeEpCombineEpilogueImpl
#endif // MOE_EP_COMBINE_EPILOGUE_COMMON_H
