/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MEGA_MOE_GMM_EPILOGUE_SYNC_H
#define MEGA_MOE_GMM_EPILOGUE_SYNC_H

#include "mega_moe_sync.h"
#include "kernel_operator.h"
#include "mega_moe_arch_policy.h"
#include "mega_moe_constants.h"
#include "../mega_moe_tiling.h"

namespace MegaMoeImpl {

constexpr uint16_t AIC_SYNC_AIV_FLAG = 4;
constexpr uint16_t AIV_SYNC_AIC_FLAG = 6;
constexpr uint16_t GMM_AIV_FLAG_OFFSET = 16U;

// 带反向 ACK 的同步链路各允许 AIC 领先 15 个逻辑 tile，计数跨 expert/wave 保留。
// 每个 tile 的所有 GM 输出完成后通知消费者，消费者处理完所有子 tile 后通知 AIC。
constexpr uint32_t GMM_MAX_PENDING_TILES = 15;

// 模式 4 的每对事件分别用于生产者发布就绪和消费者应答。
enum class GmmEventPair : uint16_t {
    MOE_GMM1 = 8,
    MOE_GMM2 = 10,
    SHARED_GMM1 = 12,
};

// 轮询 GM 标志直至等于期望值，两次读取之间短暂退避。
template <typename T>
__aicore__ inline void WaitUntilGmFlagEquals(__gm__ T* flagAddr, T expectedValue,
                                             int64_t pollBackoffCycles = GM_FLAG_POLL_BACKOFF_CYCLES)
{
    while (GmRead(flagAddr) != expectedValue) {
        int64_t startCycle = GetDeviceCycle();
        while (GetDeviceCycle() - startCycle < pollBackoffCycles) {
        }
    }
}

// 轮询 GM 中的 int32 计数直至不小于目标值，并在两次读取之间加入短暂退避。
__aicore__ inline void WaitUntilGmFlagAtLeast(__gm__ int32_t* flagAddr, int32_t targetValue)
{
    while (GmRead(flagAddr) < targetValue) {
        int64_t startCycle = GetDeviceCycle();
        while (GetDeviceCycle() - startCycle < GM_FLAG_POLL_BACKOFF_CYCLES) {
        }
    }
}

__aicore__ inline __gm__ int32_t* GetCombineSyncCounterAddress(__gm__ int32_t* expertCounterBase,
                                                               uint32_t localSyncSlotIndex)
{
    return expertCounterBase + static_cast<uint64_t>(localSyncSlotIndex) * INT_CACHELINE;
}

__aicore__ inline void BackoffBeforeGmPollRetry()
{
    const int64_t startCycle = GetDeviceCycle();
    while (GetDeviceCycle() - startCycle < GM_FLAG_POLL_BACKOFF_CYCLES) {
    }
}

// 返回首次观察到的非零值，供携带计数的 ready flag 直接使用。
template <typename FlagType>
__aicore__ inline FlagType WaitUntilGmFlagIsNonZero(__gm__ FlagType* flagAddr)
{
    FlagType value;
    while ((value = GmRead(flagAddr)) == 0) {
        BackoffBeforeGmPollRetry();
    }
    return value;
}

class ExpertCountReadySync {
public:
    template <typename BlockContext>
    __aicore__ static inline __gm__ int32_t* Address(GM_ADDR base, const BlockContext& context, uint32_t expert)
    {
        return reinterpret_cast<__gm__ int32_t*>(base) +
               (static_cast<uint64_t>(expert) * context.blockNum + context.blockIdx) * INT_CACHELINE;
    }
    __aicore__ static inline void Publish(__gm__ int32_t* flag)
    {
        GmWrite(flag, READY);
    }
    __aicore__ static inline void Wait(__gm__ int32_t* flag)
    {
        WaitUntilGmFlagIsNonZero(flag);
    }

private:
    static constexpr int32_t READY = 1;
};

class Gmm1TailDecisionSync {
public:
    __aicore__ static inline void Publish(__gm__ int32_t* flag, bool eligible)
    {
        GmWrite(flag, eligible ? ENABLED : DISABLED);
        GmDataBarrier();
    }

    __aicore__ static inline bool Wait(__gm__ int32_t* flag)
    {
        return WaitUntilGmFlagIsNonZero(flag) == ENABLED;
    }

private:
    // 零为待发布状态，已发布的两种结果均可结束等待。
    static constexpr int32_t DISABLED = 1;
    static constexpr int32_t ENABLED = 2;
};

// 共享 GMM2 使用同一处 FIX 完成事件，向 Unpermute 发布逐块进度或行组计数。
class SharedGmm2TileSync {
public:
    template <bool IsShared, bool IsLayered = false, typename P>
    __aicore__ static inline SharedGmm2TileSync ForProducer(const P* p, __gm__ int32_t* rowCounters, uint32_t first,
                                                            uint32_t tiles)
    {
        auto* progress = ProgressAddress<IsShared, IsLayered>(p);
        if (first >= tiles) {
            NotifyIdle(progress, tiles);
        }
        return {progress, rowCounters, IsShared && !IsLayered && p != nullptr};
    }

    template <bool IsShared, bool IsLayered = false, typename P>
    __aicore__ static inline __gm__ int32_t* ProgressAddress(const P* p)
    {
#ifdef MEGA_MOE_ARCH35_DEVICE
        if constexpr (IsShared && !IsLayered) {
            if (p != nullptr && p->tilingData->pairedUnpermuteBatchRows != 0U) {
                return p->workspace.layout.mte.sync.sharedGmm2TileProgressByCube.template get_ptr<int32_t>(
                           p->workspace.base) +
                       MegaMoeHardwarePolicy::GetAicBlockIdx() * INT_CACHELINE;
            }
        }
#endif
        return nullptr;
    }

    __aicore__ static inline void NotifyIdle(__gm__ int32_t* progress, uint32_t tiles)
    {
        if (progress != nullptr) {
            Publish(progress, tiles);
        }
    }

    __aicore__ static inline uint32_t WaitForTile(__gm__ int32_t* progress, uint32_t observed, uint32_t tile)
    {
        if (observed > tile) {
            return observed;
        }
        while ((observed = GmRead(progress)) <= tile) {
            BackoffBeforeGmPollRetry();
        }
        return observed;
    }

    __aicore__ static inline void WaitForRow(__gm__ int32_t* counter, uint32_t tiles)
    {
        WaitUntilGmFlagEquals(counter, static_cast<int32_t>(tiles));
    }

    __aicore__ inline void Submit(uint32_t row, uint32_t tile)
    {
        if (!delay_ && progress_ == nullptr) {
            PipeFence<PIPE_FIX, PIPE_S, SYNC_EVENT_ID0>();
            PublishRow(row);
            return;
        }
        Retire();
        PipeNotify<PIPE_FIX, PIPE_S>(event_);
        pending_ = true;
        pendingRow_ = row;
        pendingTile_ = tile;
        if (!delay_) {
            Retire();
        }
    }

    // 等待在途分块的 FIX 写回完成。逐块归并时，向配对 AIV 发布本 Cube 已写回的分块序号加一。
    // 整行归并时，将该分块所属行组的完成块数加一。
    __aicore__ inline void Retire()
    {
        if (pending_) {
            PipeWait<PIPE_FIX, PIPE_S>(event_);
            if (progress_ != nullptr) {
                Publish(progress_, pendingTile_);
            } else {
                PublishRow(pendingRow_);
            }
            event_ = event_ == SYNC_EVENT_ID1 ? SYNC_EVENT_ID2 : SYNC_EVENT_ID1;
            pending_ = false;
        }
    }

private:
    __aicore__ inline SharedGmm2TileSync(__gm__ int32_t* progress, __gm__ int32_t* rowCounters, bool delay)
        : progress_(progress),
          rowCounters_(rowCounters),
          delay_(delay)
    {}

    __aicore__ static inline void Publish(__gm__ int32_t* progress, uint32_t tile)
    {
        // 清零表示尚未发布。错过较早通知的 AIV 仍可由绝对序号恢复首块。
        GmWrite(progress, static_cast<int32_t>(tile + 1U));
        // 同一地址反复发布绝对进度，下一次发布前须完成本次 GM 写入。
        GmDataBarrier();
    }
    __aicore__ inline void PublishRow(uint32_t row)
    {
        atomicAdd(GetCombineSyncCounterAddress(rowCounters_, row / COMBINE_TOKEN_GROUP_SIZE), int32_t(1));
    }
    __gm__ int32_t* progress_;
    __gm__ int32_t* rowCounters_;
    bool delay_;
    bool pending_{false};
    uint16_t event_{SYNC_EVENT_ID1};
    uint32_t pendingRow_{0U};
    uint32_t pendingTile_{0U};
};

#ifdef MEGA_MOE_ARCH35_DEVICE
// 每个 UB 槽的归约输入和输出分开交接，允许同槽下批搬入与上批写回重叠。
class PairedUnpermuteBufferSync {
public:
    static constexpr uint8_t BANKS = 2U;

    __aicore__ explicit inline PairedUnpermuteBufferSync(uint8_t bank)
        : input_(bank),
          output_(BANKS + bank)
    {}

    __aicore__ inline void BeginInputLoad() const
    {
        asc_lock(PIPE_MTE2, input_);
    }
    __aicore__ inline void BeginReduction() const
    {
        asc_unlock(PIPE_MTE2, input_);
        asc_lock(PIPE_V, input_);
        asc_lock(PIPE_V, output_);
    }
    __aicore__ inline void BeginWriteback() const
    {
        asc_unlock(PIPE_V, output_);
        asc_unlock(PIPE_V, input_);
        asc_lock(PIPE_MTE3, output_);
    }
    __aicore__ inline void EndWriteback() const
    {
        asc_unlock(PIPE_MTE3, output_);
    }
    __aicore__ static inline void DrainWritebacks()
    {
        // 阶段退出前等待全部输出到达 GM，下一阶段即可复用整片 UB。
        PipeFence<PIPE_MTE3, PIPE_S, SYNC_EVENT_ID3>();
    }

private:
    uint8_t input_;
    uint8_t output_;
};
#endif

__aicore__ inline void NotifyCube(uint16_t value = 0)
{
    SyncIntraArrive<PIPE_V>(AIV_SYNC_AIC_FLAG + value);
}

__aicore__ inline void WaitForVector(uint16_t value = 0)
{
    SyncIntraWait<PIPE_FIX>(AIV_SYNC_AIC_FLAG + value);
}

__aicore__ inline void NotifyVector(uint16_t value = 0)
{
    SyncIntraArrive<PIPE_FIX>(AIC_SYNC_AIV_FLAG + value);
}

__aicore__ inline void WaitForCube(uint16_t value = 0)
{
    SyncIntraWait<PIPE_V>(AIC_SYNC_AIV_FLAG + value);
}

// UB 状态由调用方持有，在通知点推进，跨专家、跨波次持续有效。
class Gmm1UbActivationSync {
public:
    __aicore__ explicit inline Gmm1UbActivationSync(uint16_t& pingpongIdx)
        : pingpongIdx_(pingpongIdx)
    {}

    __aicore__ inline Gmm1UbActivationSync(int32_t& submittedTiles, uint16_t& pingpongIdx)
        : pingpongIdx_(pingpongIdx),
          submittedTiles_(&submittedTiles)
    {}

    __aicore__ inline void WaitForActivation()
    {
        // 首次填满双缓冲后，复用槽位前等待 Activation 完成。
        if (*submittedTiles_ >= static_cast<int32_t>(DOUBLE_BUFFER)) {
            WaitForVector(pingpongIdx_);
        }
    }

    __aicore__ inline void NotifyActivation()
    {
        NotifyVector(pingpongIdx_);
        ++(*submittedTiles_);
        pingpongIdx_ = 1U - pingpongIdx_;
    }

    __aicore__ inline void WaitForGmm1()
    {
        WaitForCube(pingpongIdx_);
    }

    __aicore__ inline void NotifyGmm1()
    {
        NotifyCube(pingpongIdx_);
        pingpongIdx_ = 1U - pingpongIdx_;
    }

    __aicore__ static inline void EndSync(int32_t vecSetSyncCom, uint16_t pingpongIdx)
    {
        if (vecSetSyncCom == 0) {
            return;
        }
        if constexpr (g_coreType == AscendC::AIC) {
            if (vecSetSyncCom == 1) {
                WaitForVector(1U - pingpongIdx);
            } else {
                WaitForVector(pingpongIdx);
                WaitForVector(1U - pingpongIdx);
            }
        }
    }

private:
    uint16_t& pingpongIdx_;
    int32_t* submittedTiles_ = nullptr; // Required only for AIC submission.
};

// GMM1 -> Activation：A8W8/A4W4 使用 AIV0，A8W4 使用 AIV1。
class Gmm1ActivationSync {
public:
    __aicore__ explicit inline Gmm1ActivationSync(uint16_t activationSubBlockIdx,
                                                  GmmEventPair eventPair = GmmEventPair::MOE_GMM1)
        : aivFlagOffset_(activationSubBlockIdx * GMM_AIV_FLAG_OFFSET),
          gmm1FinishedFlag_(static_cast<uint16_t>(eventPair)),
          activationFinishedFlag_(gmm1FinishedFlag_ + 1U)
    {}

    // AIC：提交前预留额度。累计第 16 个 tile 起，每次消费一个 ACK；已到达的 ACK 可直接通过。
    // 在标量流水限制提交数量，使无需再次从 MTE2 加载的任务也遵守同一上限。
    __aicore__ inline void WaitForActivation()
    {
        if (pendingTiles_ == GMM_MAX_PENDING_TILES) {
            SyncIntraWait<PIPE_S>(activationFinishedFlag_ + aivFlagOffset_);
            --pendingTiles_;
        }
        ++pendingTiles_;
    }

    // AIC：整个交织 tile 的 Fixpipe 已提交，由 FIX 通知 Activation 读取 GM。
    __aicore__ inline void NotifyActivation()
    {
        SyncIntraArrive<PIPE_FIX>(gmm1FinishedFlag_ + aivFlagOffset_);
    }

    // AIV：在 MTE2 读取 GMM1 结果前等待。
    __aicore__ inline void WaitForGmm1()
    {
        SyncIntraWait<PIPE_MTE2>(gmm1FinishedFlag_);
    }

    // AIV：整个逻辑 tile 的 Activation/量化输出写回后，归还一个额度。
    __aicore__ inline void NotifyGmm1()
    {
        SyncIntraArrive<PIPE_MTE3>(activationFinishedFlag_);
    }

    // 主流程末尾统一排空；独立事件允许 ACK 跨过后续共享计算保留。
    __aicore__ inline void EndSync()
    {
        if constexpr (g_coreType == AscendC::AIC) {
            while (pendingTiles_ != 0U) {
                SyncIntraWait<PIPE_S>(activationFinishedFlag_ + aivFlagOffset_);
                --pendingTiles_;
            }
        }
    }

private:
    // Mode 4：AIC 的 flagId 加 16 选择 AIV1；AIV 使用本地 flagId。
    const uint16_t aivFlagOffset_;
    const uint16_t gmm1FinishedFlag_;
    const uint16_t activationFinishedFlag_;
    uint32_t pendingTiles_ = 0; // 已提交的 tile 数减去 AIC 已消费的 Activation 完成通知数。
};

#ifdef MEGA_MOE_ARCH35_DEVICE
// AIC 的 FIX 完成后，由 AIV0 的 Scalar 发布 GM 行组就绪计数。
// 仅使用 AIV0 侧的 10 号 FIX 通知，与权重的 0/1 号标志、AIV1 的 Combine 同步独立。
// 逐 tile 供权与上一 tile 的就绪发布交错进行，将未消费 FIX 通知限制在两个 tile 窗口内。
class Gmm2RowReadyRelay {
public:
    static constexpr uint16_t FIX_FINISHED_FLAG = static_cast<uint16_t>(GmmEventPair::MOE_GMM2);

    __aicore__ inline void NotifyFix()
    {
        SyncIntraArrive<PIPE_FIX>(FIX_FINISHED_FLAG);
    }

    __aicore__ inline void WaitForFix()
    {
        SyncIntraWait<PIPE_S>(FIX_FINISHED_FLAG);
    }
};
#endif

// GMM2 -> 非量化 Combine：arch35 使用 AIV1，arch92 使用唯一 AIV，事件和计数独立于 GMM1/Activation。
template <uint16_t CombineSubBlockIdx>
class Gmm2CombineSyncForSubBlock {
private:
    static constexpr uint16_t GMM2_FINISHED_FLAG = static_cast<uint16_t>(GmmEventPair::MOE_GMM2);
    static constexpr uint16_t COMBINE_FINISHED_FLAG = GMM2_FINISHED_FLAG + 1U;
    static constexpr uint16_t COMBINE_AIV_FLAG_OFFSET = CombineSubBlockIdx * GMM_AIV_FLAG_OFFSET;

public:
#ifdef MEGA_MOE_ARCH35_DEVICE
    // 每个切片返回前由 AIV0 接收完全部 FIX 通知并发布 GM ready，中继不保存反向 ACK 额度。
    Gmm2RowReadyRelay rowReadyRelay{};
#endif
    // AIC：提交前预留额度。累计第 16 个 tile 起，每次消费一个 ACK；已到达的 ACK 可直接通过。
    // 在标量流水限制提交数量，使无需再次从 MTE2 加载的任务也遵守同一上限。
    __aicore__ inline void WaitForCombine()
    {
        if (pendingTiles_ == GMM_MAX_PENDING_TILES) {
            SyncIntraWait<PIPE_S>(COMBINE_FINISHED_FLAG + COMBINE_AIV_FLAG_OFFSET);
            --pendingTiles_;
        }
        ++pendingTiles_;
    }

    __aicore__ inline void NotifyCombine()
    {
        SyncIntraArrive<PIPE_FIX>(GMM2_FINISHED_FLAG + COMBINE_AIV_FLAG_OFFSET);
    }

    __aicore__ inline void WaitForGmm2()
    {
        SyncIntraWait<PIPE_MTE2>(GMM2_FINISHED_FLAG);
    }

    // Combine AIV 输出写回后，归还一个额度。
    __aicore__ inline void NotifyGmm2()
    {
        SyncIntraArrive<PIPE_MTE3>(COMBINE_FINISHED_FLAG);
    }

    __aicore__ inline void EndSync()
    {
        if constexpr (g_coreType == AscendC::AIC) {
            while (pendingTiles_ != 0U) {
                SyncIntraWait<PIPE_S>(COMBINE_FINISHED_FLAG + COMBINE_AIV_FLAG_OFFSET);
                --pendingTiles_;
            }
        }
    }

private:
    uint32_t pendingTiles_ = 0;
};

#if defined(MEGA_MOE_ARCH92_DEVICE)
using Gmm2CombineSync = Gmm2CombineSyncForSubBlock<0U>;
#else
using Gmm2CombineSync = Gmm2CombineSyncForSubBlock<1U>;
#endif

} // namespace MegaMoeImpl
#endif
