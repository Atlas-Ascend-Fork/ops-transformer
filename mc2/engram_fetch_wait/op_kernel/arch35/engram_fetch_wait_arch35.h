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
 * \file engram_fetch_wait_arch35.h
 * \brief engram_fetch_wait算子arch35 kernel实现
 */

#ifndef ENGRAM_FETCH_WAIT_ARCH35_H
#define ENGRAM_FETCH_WAIT_ARCH35_H

#if __has_include("version/asc_devkit_version.h") && __has_include("version/hcomm_version.h")
#include "version/asc_devkit_version.h"
#include "version/hcomm_version.h"

#if (ASC_DEVKIT_VERSION_NUM >= 90200000) && (HCOMM_VERSION_NUM >= 90200000)
#define ENABLE_ENGRAM_FETCH_WAIT_KERNEL
#endif

#if ASC_DEVKIT_MAJOR >= 9
#include "basic_api/kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

#endif
#include "kernel_tiling/kernel_tiling.h"
#include "../engram_fetch_wait_tiling_data.h"
#include "../../../engram_fetch/op_kernel/engram_fetch_utils.h"
#include "adv_api/hccl/hccl.h"
#if __has_include("adv_api/hcomm/hcomm.h")
#include "adv_api/hcomm/hcomm.h"
#endif

namespace Mc2Kernel {

#if defined(ENABLE_ENGRAM_FETCH_WAIT_KERNEL)

class EngramFetchWaitArch35 {
public:
    __aicore__ inline EngramFetchWaitArch35() = default;

    __aicore__ inline void Init(GM_ADDR commContext, GM_ADDR workspaceGM, AscendC::TPipe* pipe);

    __aicore__ inline void Process();

private:
    AscendC::TPipe* tpipe_{nullptr};
    __gm__ EngramCommContext* ctxPtr_{nullptr};
    uint32_t aivId_{0};
    uint32_t rankId_{0};
    uint32_t numRanks_{0};
    uint32_t channelsPerRank_{1};

    AscendC::TBuf<> hcommBuf_;
    AscendC::TBuf<> hcommBatchBuf_;
    AscendC::Hcomm<AscendC::COMM_PROTOCOL_UBC_CTP> hcomm_;
};

__aicore__ inline void EngramFetchWaitArch35::Init(GM_ADDR commContext, GM_ADDR workspaceGM, AscendC::TPipe* pipe)
{
    tpipe_ = pipe;
    aivId_ = AscendC::GetBlockIdx();
    (void)workspaceGM;

    ctxPtr_ = (__gm__ EngramCommContext*)commContext;
    rankId_ = ctxPtr_->rankId;
    numRanks_ = ctxPtr_->rankSize;
    channelsPerRank_ = ctxPtr_->channelsPerRank;
    if (channelsPerRank_ == 0U) {
        channelsPerRank_ = 1U;
    }

    tpipe_->InitBuffer(hcommBuf_, Mc2Kernel::HCOMM_INIT_SIZE);
    AscendC::LocalTensor<uint8_t> hcommTensor = hcommBuf_.Get<uint8_t>();
    const int32_t ret = hcomm_.Init(hcommTensor, Mc2Kernel::HCOMM_INIT_SIZE);
    ENGRAM_COMM_CHECK(ret == AscendC::HCOMM_SUCCESS, "Engram wait Hcomm Init failed: ret=%d, rank=%u, aiv=%u\n", ret,
                      rankId_, aivId_);
    tpipe_->InitBuffer(hcommBatchBuf_, Mc2Kernel::ENGRAM_BATCH_BUFFER_BYTES);
}

__aicore__ inline void EngramFetchWaitArch35::Process()
{
    if ASCEND_IS_AIV {
        uint32_t totalBlocks = AscendC::GetBlockNum();
        if ((channelsPerRank_ & ENGRAM_INFER_SHARED_JETTY_FLAG) != 0U) {
            const uint32_t poolSize = channelsPerRank_ & ~ENGRAM_INFER_SHARED_JETTY_FLAG;
            ENGRAM_COMM_CHECK(poolSize > 0U && poolSize <= ENGRAM_RAIL_SHARED_JETTY_MAX,
                              "Invalid Engram inference Jetty pool size: %u\n", poolSize);
            auto* blockCount = GetDirectFetchBlockCountPtr(ctxPtr_);
            const uint32_t fetchBlocks =
                blockCount == nullptr ? 0U : static_cast<uint32_t>(AscendC::ReadGmBypassDCache(blockCount));
            uint32_t end = poolSize;
            uint32_t localOnly = poolSize;
            if (fetchBlocks > 0U && fetchBlocks <= poolSize) {
                end = fetchBlocks;
                if (fetchBlocks >= numRanks_) {
                    const auto first = GetSharedInferCoreAssignment(fetchBlocks, 0U, numRanks_, rankId_);
                    end = (numRanks_ - 1U) * first.rankGroupSize;
                } else if (rankId_ + fetchBlocks >= numRanks_) {
                    localOnly = rankId_;
                }
            }
            auto scratch = hcommBatchBuf_.Get<uint8_t>();
            for (uint32_t core = aivId_; core < end; core += totalBlocks) {
                if (core == localOnly) {
                    continue;
                }
                const uint64_t handle = ctxPtr_->multiChannelHandles[core];
                ENGRAM_COMM_CHECK(handle != 0U, "Missing Engram inference Jetty for AIV %u\n", core);
                auto batch = hcomm_.MakeBatchHandle(static_cast<AscendC::MultiChannelHandle>(handle), scratch,
                                                    ENGRAM_BATCH_BUFFER_BYTES);
                // 用首个逻辑通道的默认注册内存补齐Drain所需的内部句柄，仅更新本地batch，不发起远端请求。
                (void)hcomm_.GetHandleRef(batch, 0U, nullptr);
                const int32_t ret = hcomm_.Drain(batch);
                ENGRAM_COMM_CHECK(ret == 0, "Engram wait Drain failed: ret=%d, rank=%u, aiv=%u, jetty=%u\n", ret,
                                  rankId_, aivId_, core);
            }
            return;
        }
        // rail 共享 jetty：每个 AIV 核在自己的 jetty 队列上发读，这里按本核的 MultiChannelHandle 取底层
        // ChannelHandle 做 Drain（poll_cq 到 cqHead，只覆盖带 cqe 的 WQE，fetch 末尾那条读带 cqe）
        if (ctxPtr_->sharedJettyGroupCount > 0U) {
            const uint32_t groupCount = ctxPtr_->sharedJettyGroupCount;
            AscendC::LocalTensor<uint8_t> batchTensor = hcommBatchBuf_.Get<uint8_t>();
            for (uint32_t group = 0U; group < groupCount; ++group) {
                uint64_t multiHandle = ctxPtr_->multiChannelHandles[aivId_ * groupCount + group];
                if (multiHandle == 0U) {
                    continue;
                }
                auto batchHandle = hcomm_.MakeBatchHandle(static_cast<AscendC::MultiChannelHandle>(multiHandle),
                                                          batchTensor, Mc2Kernel::ENGRAM_BATCH_BUFFER_BYTES);
                auto& channelRef = hcomm_.GetHandleRef(batchHandle, 0U, nullptr);
                if (channelRef.channelHandle == 0U) {
                    continue;
                }
                int32_t ret = hcomm_.Drain(static_cast<AscendC::ChannelHandle>(channelRef.channelHandle));
                ENGRAM_COMM_CHECK(ret == 0, "Engram wait Drain failed: ret=%d, rank=%u, aiv=%u, group=%u\n", ret,
                                  rankId_, aivId_, group);
            }
            return;
        }
        if (totalBlocks >= numRanks_) {
            auto coreAssign = GetCoreAssignment(totalBlocks, aivId_, numRanks_, rankId_, channelsPerRank_);
            if (coreAssign.assignedRank != rankId_) {
                uint32_t globalChannelIdx = coreAssign.assignedRank * channelsPerRank_ + coreAssign.idxInRankGroup;
                if (ctxPtr_->hcommHandle[globalChannelIdx] != 0U) {
                    int32_t ret =
                        hcomm_.Drain(static_cast<AscendC::ChannelHandle>(ctxPtr_->hcommHandle[globalChannelIdx]));
                    ENGRAM_COMM_CHECK(ret == 0,
                                      "Engram wait Drain failed: ret=%d, rank=%u, aiv=%u, globalChannelIdx=%u\n", ret,
                                      rankId_, aivId_, globalChannelIdx);
                }
            }
        } else {
            uint32_t startRank = (aivId_ < numRanks_) ? aivId_ : rankId_;
            for (uint32_t ownerRank = startRank; ownerRank < numRanks_; ownerRank += totalBlocks) {
                if (ownerRank != rankId_) {
                    uint32_t globalChannelIdx = ownerRank * channelsPerRank_;
                    if (ctxPtr_->hcommHandle[globalChannelIdx] != 0U) {
                        int32_t ret =
                            hcomm_.Drain(static_cast<AscendC::ChannelHandle>(ctxPtr_->hcommHandle[globalChannelIdx]));
                        ENGRAM_COMM_CHECK(ret == 0,
                                          "Engram wait Drain failed: ret=%d, rank=%u, aiv=%u, globalChannelIdx=%u\n",
                                          ret, rankId_, aivId_, globalChannelIdx);
                    }
                }
            }
        }
    }
}

#endif

} // namespace Mc2Kernel

#endif
