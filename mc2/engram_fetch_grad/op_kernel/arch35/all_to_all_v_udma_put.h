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
 * \file all_to_all_v_udma_put.h
 * \brief AllToAllv(变长) PUT 模式实现 - 基于 hcomm WriteWithNotifyNbi
 */

#ifndef ALL_TO_ALL_V_UDMA_PUT_H
#define ALL_TO_ALL_V_UDMA_PUT_H

#include "kernel_operator.h"
#include "adv_api/hccl/hccl.h"
#include "../../../common/moe/op_kernel/moe_engram_checks.h"
#include "../../../common/moe/op_kernel/moe_engram_window.h"
#include "../../../common/moe/op_kernel/moe_engram_train_shared_jetty.h"

namespace Mc2Kernel {

using namespace AscendC;

struct AllToAllvConfig {
    uint32_t rankId{0};
    uint32_t rankSize{0};
    uint32_t channelsPerRank{1};
    uint64_t winSize{0};                         // 通信窗口总容量(字节)
    uint32_t numSlots{EngramWindow::GRAD_SLOTS}; // 每 rank 窗口槽数(发送窗口深度单位)
    uint64_t rowBytes{0};                        // 单行字节数

    GM_ADDR srcGM{0};        // 发送源(本 rank 已就绪的变长数据, 按 sdispl 索引)
    GM_ADDR dstGM{0};        // 接收目的(按 rdispl 索引落盘)
    GM_ADDR sendCountsGM{0}; // [rankSize] int32: 发往各 peer 的行数
    GM_ADDR recvCountsGM{0}; // [rankSize] int32: 从各 peer 收到的行数
    GM_ADDR sdisplsGM{0};    // [rankSize] int64: 发送源内各 peer 段起始行号
    GM_ADDR rdisplsGM{0};    // [rankSize] int64: 接收目的内各 peer 段起始行号

    GM_ADDR creditScratchGM{0}; // credit 异步读暂存区

    // 窗口头保留字节数: [0, headReserveBytes) 为调用方的专用区(如跨kernel屏障槽),
    // a2a 的计数区/数据区从该偏移起布局。默认 0 = 占满全窗(与旧版布局一致)。
    // 同一窗口若被多个 kernel 复用, 各 kernel 的 headReserveBytes 必须一致。
    uint64_t headReserveBytes{0};
};

static constexpr uint32_t ALLTOALLV_COUNTER_SLOT_BYTES = EngramWindow::COUNTER_BYTES;
static constexpr uint32_t ALLTOALLV_UB_ALIGN = 32U; // UB/窗口 32B 对齐单位
static constexpr int32_t ALLTOALLV_CREDIT_SENTINEL = -1;
static constexpr uint32_t ALLTOALLV_MAX_PENDING = 8U; // 每 job 暂存未排空句柄的上限(攒满一批再统一 Drain)
static constexpr uint32_t ALLTOALLV_MAX_COPY_BYTES = 65504U; // 单次 DataCopy 块上限
static constexpr uint32_t ALLTOALLV_RETRY_COUNT = 3U;        // NBI 写失败重试
static constexpr int32_t RECV_WAIT_SPIN_LIMIT = 20000000; // 接收等对端写槽/多阶段握手等待共用自旋上限
static constexpr int64_t ALLTOALLV_STAGE_UNBOUNDED = static_cast<int64_t>(0x7FFFFFFFFFFFFFFFLL); // 单阶段：落地不设上界

// a2a 槽写 WQE 配置, 必须与 hcomm 默认(URMA_DEFAULT_CFG)一致: odr=5(RO)+fence=1+cqe=1。
// cqe=1: hcomm URMA 的 SQ 环槽位仅随 CQE 消费释放(PollCqImpl 中 sqTail 只按 CQE 的
// entryIdx 前跳), cqe=0 时 outstanding 只增不减, PollCqWhenSqOverflow 失去背压, 大流量下
// curHead 环回覆写引擎未取走的 WQE → 引擎执行损坏 WQE, 且 Drain 不再等待在途写。
// odr=5: WQE 内 data+notify 为同一 WQE 的前后段(引擎天然保序), 跨 WQE 强序(odr=6)对
// 每通道数十个 MB 级 WQE 的大流量既无必要也未经仓库验证, 一律用默认 RO。
static constexpr AscendC::UrmaWqeEntry ALLTOALLV_URMA_FENCE_CFG = {
    .odr = 5,
    .fence = 1,
    .se = 0,
    .cqe = 1,
    .inlineEn = 0,
};

using EngramGradSharedJetty = EngramSharedJetty<ALLTOALLV_URMA_FENCE_CFG.odr>;

template <AscendC::HardEvent event>
__aicore__ inline void AllToAllvSyncFunc(AscendC::TPipe& pipe)
{
    int32_t eventID = static_cast<int32_t>(pipe.FetchEventID(event));
    AscendC::SetFlag<event>(eventID);
    AscendC::WaitFlag<event>(eventID);
}

class AllToAllvPut {
public:
    __aicore__ inline AllToAllvPut() = default;

    __aicore__ inline void Init(const AllToAllvConfig& config, __gm__ const EngramCommContext* context,
                                AscendC::Hcomm<COMM_PROTOCOL_UBC_CTP>& comm, AscendC::LocalTensor<int32_t> statusUb,
                                AscendC::LocalTensor<uint8_t> copyPing, AscendC::LocalTensor<uint8_t> copyPong,
                                AscendC::TPipe* pipe, EngramGradSharedJetty* sharedJetty)
    {
        config_ = config;
        context_ = context;
        comm_ = &comm;
        statusUb_ = statusUb; // credit/计数器读写 UB 视图
        copyPing_ = copyPing; // copyPing/copyPong 本地段拷贝的 UB 乒乓
        copyPong_ = copyPong;
        pipe_ = pipe;
        sharedJetty_ = sharedJetty;
        localWinBase_ = (GM_ADDR)context_->commBuffer[config_.rankId];
        pendingHandleCount_ = 0;
        creditReadInFlight_ = false;

        evtMte2ToMte3_[0] = static_cast<int32_t>(pipe_->FetchEventID(HardEvent::MTE2_MTE3));
        evtMte2ToMte3_[1] = static_cast<int32_t>(pipe_->FetchEventID(HardEvent::MTE2_MTE3));
        evtMte3ToMte2_[0] = static_cast<int32_t>(pipe_->FetchEventID(HardEvent::MTE3_MTE2));
        evtMte3ToMte2_[1] = static_cast<int32_t>(pipe_->FetchEventID(HardEvent::MTE3_MTE2));
    }

    __aicore__ inline void InitJobs(uint32_t jobBudget, uint32_t jobIndex)
    {
        CheckEngramJobBudget(jobBudget);
        // jobBudget a2a 总 job 数(= 参与 a2a 的核数)
        // jobIndex 本核在 a2a 域内的编号(发送 job 为前缀 [0, sendCnt), 接收为其后)
        jobIndex_ = jobIndex;
        uint32_t maxPipelinesPerRank =
            (config_.numSlots < config_.channelsPerRank) ? config_.numSlots : config_.channelsPerRank;
        // a2a 总 job 数 = rankSize 个 send job + (rankSize-1) 个 recv job
        const uint32_t totalJobSlots = EngramWindow::GradJobSlots(config_.rankSize);
        // 每 rank 的 核份额 = 预算 / (R + (R-1))
        pipelinesPerRank_ = EngramWindow::GradPipelines(jobBudget, config_.rankSize, maxPipelinesPerRank);
        uint32_t sendJobs = jobBudget * config_.rankSize / totalJobSlots;
        // 整除floor，故需要再判断下是否真的大于，否则限制
        if (sendJobs > pipelinesPerRank_ * config_.rankSize) {
            sendJobs = pipelinesPerRank_ * config_.rankSize; // job 多于流水线无意义
        }
        sendJobCnt_ = sendJobs;
        recvJobCnt_ = jobBudget - sendJobs;
        DeriveLayout(); // 布局推导
    }

    __aicore__ inline void UseDirectGradientPayload(uint64_t earlyWriteEnd)
    {
        directPayload_ = true;
        earlyWriteEnd_ = earlyWriteEnd;
    }

    __aicore__ inline void SetStage(int64_t base, int64_t end, uint32_t bufIdx = 0U)
    {
        stageBase_ = base;
        stageEnd_ = end;
        stageBufRowOff_ = static_cast<int64_t>(bufIdx) * stageBufRows_;
    }
    __aicore__ inline void SetStageBufferRows(int64_t rowsPerBuf)
    {
        stageBufRows_ = rowsPerBuf;
    }
    __aicore__ inline bool RecvFinished() const
    {
        return recvFinished_;
    }
    // 本次暂停时该 job 已落地的 dense 行末尾(不含)：跨阶段边界的槽整槽读入，故可能超过 stageEnd
    __aicore__ inline int64_t PausedLandedEnd() const
    {
        return pauseLandedEnd_;
    }

    // dense 落地行号 -> 落地环地址：块内相对行号 + 本块所在半区起始行
    __aicore__ inline GM_ADDR StageDst(int64_t denseRow) const
    {
        return config_.dstGM + static_cast<uint64_t>(denseRow - stageBase_ + stageBufRowOff_) * config_.rowBytes;
    }

    // 本 rank 自发行（dst == self）非直读路径：只拷当前阶段范围内的行，其余行由溢出块阶段从 gradSorted 延迟拷贝
    __aicore__ inline void CopySelfRowsToStage(int64_t dstDense, int64_t srcDense, uint32_t rows)
    {
        int64_t room = stageEnd_ - dstDense;
        uint32_t rowsNow = (room >= static_cast<int64_t>(rows)) ? rows : (room > 0 ? static_cast<uint32_t>(room) : 0U);
        if (rowsNow == 0U) {
            return;
        }
        LocalCopy(StageDst(dstDense), config_.srcGM + static_cast<uint64_t>(srcDense) * config_.rowBytes,
                  static_cast<uint64_t>(rowsNow) * config_.rowBytes);
    }

    __aicore__ inline uint32_t Pipelines() const
    {
        return pipelinesPerRank_;
    }

    __aicore__ inline GM_ADDR LocalWindow() const
    {
        return localWinBase_;
    }

    __aicore__ inline uint64_t FirstLaneSlotOffset(uint32_t source, uint32_t lane) const
    {
        uint64_t slot =
            static_cast<uint64_t>(source) * config_.numSlots + lane * (config_.numSlots / pipelinesPerRank_);
        return tokenDataOffset_ + slot * tokenSlotSize_;
    }

    __aicore__ inline bool CanReadLaneSlot(uint32_t source, uint32_t lane, uint32_t rows) const
    {
        // 保持发送端原始环形布局，单次写不会跨 lane。
        // 排除更快对端下一轮前向 count exchange 可能触碰的槽。
        return directPayload_ && rows > 0U && rows <= maxTokensPerSlot_ && tokenSlotSize_ >= config_.rowBytes &&
               FirstLaneSlotOffset(source, lane) >= earlyWriteEnd_;
    }

    __aicore__ inline void ClearCounters(AscendC::LocalTensor<int32_t> zeroUb)
    {
        if (jobIndex_ != 0U) {
            return;
        }
        uint32_t cleanElements = config_.rankSize * pipelinesPerRank_ * ALLTOALLV_COUNTER_SLOT_BYTES / sizeof(int32_t);
        uint32_t totalCleanElements = 2U * cleanElements;
        Duplicate<int32_t>(zeroUb, 0, totalCleanElements);
        AllToAllvSyncFunc<HardEvent::V_MTE3>(*pipe_);
        GlobalTensor<int32_t> countersGM;
        countersGM.SetGlobalBuffer((__gm__ int32_t*)(localWinBase_ + tokenWriteOffset_));
        DataCopy(countersGM, zeroUb, totalCleanElements);
        AllToAllvSyncFunc<HardEvent::MTE3_S>(*pipe_);
    }

    __aicore__ inline void SendPhase()
    {
        pendingHandleCount_ = 0;
        if (jobIndex_ >= sendJobCnt_) {
            return; // 非 send job不参与发送
        }
        uint32_t totalSendWorkUnits = config_.rankSize * pipelinesPerRank_;
        // send核可能小于send任务数，需要取余方式
        for (uint32_t wIdx = jobIndex_ % totalSendWorkUnits; wIdx < totalSendWorkUnits; wIdx += sendJobCnt_) {
            uint32_t dstRank = wIdx % config_.rankSize;
            uint32_t pipelineIdx =
                wIdx / config_.rankSize; // 例如16个核，前8个负责0-7rank，后8个也负责0-7rank，只是不同的pipelineIdx

            GlobalTensor<int32_t> sSlotGM;
            sSlotGM.SetGlobalBuffer((__gm__ int32_t*)(config_.sendCountsGM + dstRank * ALLTOALLV_UB_ALIGN));
            DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(sSlotGM);
            int32_t totalSendCount = sSlotGM.GetValue(0);

            GlobalTensor<int64_t> sDisplSlotGM;
            sDisplSlotGM.SetGlobalBuffer((__gm__ int64_t*)(config_.sdisplsGM + dstRank * ALLTOALLV_UB_ALIGN));
            DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(sDisplSlotGM);
            int64_t sdispl = sDisplSlotGM.GetValue(0); // 前缀和

            // send前缀和+要send的count数
            int32_t baseShare = totalSendCount / static_cast<int32_t>(pipelinesPerRank_);
            int32_t mySendCount = baseShare;
            int64_t mySdispl = sdispl + static_cast<int64_t>(pipelineIdx) * baseShare;
            if (pipelineIdx == pipelinesPerRank_ - 1U) {
                mySendCount = totalSendCount - static_cast<int32_t>(pipelineIdx) * baseShare;
            }

            if (mySendCount <= 0) {
                continue;
            }
            // 目标卡为本卡走localcopy
            if (dstRank == config_.rankId) {
                if (directPayload_) {
                    continue; // UnsortGrad 已写最终 self lane 目的端。
                }
                GlobalTensor<int64_t> rDisplSlotGM;
                rDisplSlotGM.SetGlobalBuffer(
                    (__gm__ int64_t*)(config_.rdisplsGM + config_.rankId * ALLTOALLV_UB_ALIGN));
                DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(rDisplSlotGM);
                int64_t rdispl = rDisplSlotGM.GetValue(0);
                int64_t myRdispl = rdispl + static_cast<int64_t>(pipelineIdx) * baseShare;
                CopySelfRowsToStage(myRdispl, mySdispl, static_cast<uint32_t>(mySendCount));
                continue;
            }
            SendUnitRemote(dstRank, pipelineIdx, mySendCount, mySdispl);
        }
    }

    // 读对端 recvCount/rdispl 并折算本流水线接收量，返回本流水线 GM 基址（行偏移）
    __aicore__ inline int64_t LoadRecvPipelineBase(uint32_t srcRank, uint32_t pipelineIdx, uint32_t& pipelineRecvCount)
    {
        GlobalTensor<int32_t> rSlotGM;
        rSlotGM.SetGlobalBuffer((__gm__ int32_t*)(config_.recvCountsGM + srcRank * sizeof(int32_t)));
        DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(rSlotGM);
        int32_t recvCount = rSlotGM.GetValue(0);

        GlobalTensor<int64_t> rDisplSlotGM;
        rDisplSlotGM.SetGlobalBuffer((__gm__ int64_t*)(config_.rdisplsGM + srcRank * ALLTOALLV_UB_ALIGN));
        DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(rDisplSlotGM);
        int64_t rdispl = rDisplSlotGM.GetValue(0);

        int32_t baseShare = recvCount / static_cast<int32_t>(pipelinesPerRank_);
        pipelineRecvCount = (pipelineIdx == pipelinesPerRank_ - 1U) ?
                                static_cast<uint32_t>(recvCount - static_cast<int32_t>(pipelineIdx) * baseShare) :
                                static_cast<uint32_t>(baseShare);
        return rdispl + static_cast<int64_t>(pipelineIdx) * baseShare;
    }

    // 无空隙大批量拷贝：连续 batchSlots 个槽一次拷到 recvGrad
    __aicore__ inline __attribute__((always_inline)) void CopySlotsNoSlack(uint64_t slotAreaBase, int64_t pipelineBase,
                                                                           uint32_t pipelineReceived,
                                                                           uint32_t localReadCnt, uint32_t pipelineIdx,
                                                                           uint32_t slotsPerSender, uint32_t batchSlots,
                                                                           uint32_t& slotsRead, uint32_t& tokensRead)
    {
        // 无间隙，且批量处理的槽数据没超过还剩余部分，可以一次性copy处理
        uint32_t totalTokens = batchSlots * maxTokensPerSlot_;
        uint32_t firstSegIdx = localReadCnt % slotsPerSender;
        uint32_t firstSlotIdx = pipelineIdx * slotsPerSender + firstSegIdx;
        uint64_t firstSlotOffset = slotAreaBase + static_cast<uint64_t>(firstSlotIdx) * tokenSlotSize_;

        LocalCopy(StageDst(pipelineBase + static_cast<int64_t>(pipelineReceived)), localWinBase_ + firstSlotOffset,
                  static_cast<uint64_t>(totalTokens) * config_.rowBytes); // 读槽数据到recvGrad
        slotsRead = batchSlots;
        tokensRead = totalTokens;
    }

    // 逐槽拷贝（槽间存在脏数据空隙）
    __aicore__ inline __attribute__((always_inline)) void CopySlotsPerSlot(uint64_t slotAreaBase, int64_t pipelineBase,
                                                                           uint32_t pipelineReceived,
                                                                           uint32_t localReadCnt, uint32_t pipelineIdx,
                                                                           uint32_t slotsPerSender, uint32_t batchSlots,
                                                                           uint32_t remaining, uint32_t& slotsRead,
                                                                           uint32_t& tokensRead)
    {
        while (slotsRead < batchSlots) {
            uint32_t segIdx = (localReadCnt + slotsRead) % slotsPerSender;
            uint32_t slotGlobalIdx = pipelineIdx * slotsPerSender + segIdx;
            uint64_t slotOffset = slotAreaBase + static_cast<uint64_t>(slotGlobalIdx) * tokenSlotSize_;

            uint32_t thisTokens = maxTokensPerSlot_;
            if (tokensRead + thisTokens > remaining) {
                thisTokens = remaining - tokensRead;
            }

            LocalCopy(StageDst(pipelineBase + static_cast<int64_t>(pipelineReceived + tokensRead)),
                      localWinBase_ + slotOffset, static_cast<uint64_t>(thisTokens) * config_.rowBytes);

            tokensRead += thisTokens;
            slotsRead++; // 一个一个slot挨着处理
        }
    }

    __aicore__ inline void DrainSenderSlots(uint32_t srcRank, uint32_t pipelineIdx, int64_t pipelineBase,
                                            uint32_t pipelineRecvCount, uint32_t resumeReceived,
                                            uint32_t resumeLocalReadCnt)
    {
        uint32_t slotsPerSender = config_.numSlots / pipelinesPerRank_;
        uint64_t slotAreaBase = tokenDataOffset_ + static_cast<uint64_t>(srcRank) * config_.numSlots * tokenSlotSize_;

        uint32_t pipelineReceived = resumeReceived;
        uint32_t localReadCnt = resumeLocalReadCnt;
        // 多阶段下窗口直读 lane 若跨越阶段末尾，整槽直读会越过落地环末尾，改走精确落地路径(读入环内，credit 按整槽归还)
        bool readFromSlot = CanReadLaneSlot(srcRank, pipelineIdx, pipelineRecvCount) &&
                            (stageEnd_ == ALLTOALLV_STAGE_UNBOUNDED ||
                             pipelineBase + static_cast<int64_t>(pipelineRecvCount) <= stageEnd_);
        int64_t denseNext = pipelineBase + static_cast<int64_t>(pipelineReceived);
        // 没收完就一直while收
        while (pipelineReceived < pipelineRecvCount) {
            if (!readFromSlot && stageEnd_ != ALLTOALLV_STAGE_UNBOUNDED) {
                DrainStageSlots(slotAreaBase, srcRank, pipelineIdx, slotsPerSender, pipelineRecvCount, denseNext,
                                pipelineReceived, localReadCnt);
                return;
            }
            uint32_t remaining = pipelineRecvCount - pipelineReceived;
            int32_t remoteWriteCnt = ReadLocalCounter(tokenWriteOffset_, srcRank, pipelineIdx); // 对端写的槽数
            // 如果对端写的槽数不够我读，就while等待新槽到达
            int32_t spin = 0;
            while (remoteWriteCnt <= 0 || static_cast<uint32_t>(remoteWriteCnt) <= localReadCnt) {
                remoteWriteCnt = ReadLocalCounter(tokenWriteOffset_, srcRank, pipelineIdx);
                if (++spin > RECV_WAIT_SPIN_LIMIT) {
                    ascendc_assert(false,
                                   "a2a recv starve(single): src=%u lane=%u readCnt=%u writeCnt=%d recvCnt=%u "
                                   "recv=%u base=%lld stageEnd=%lld job=%u",
                                   srcRank, pipelineIdx, localReadCnt, remoteWriteCnt, pipelineRecvCount,
                                   pipelineReceived, static_cast<long long>(pipelineBase),
                                   static_cast<long long>(stageEnd_), jobIndex_);
                    AscendC::Trap();
                }
            }

            uint32_t availSlots = static_cast<uint32_t>(remoteWriteCnt) - localReadCnt;
            uint32_t remainingChunks = (remaining + maxTokensPerSlot_ - 1U) / maxTokensPerSlot_;
            uint32_t localSlotIdx = localReadCnt % slotsPerSender;
            uint32_t maxBatchFromHere = slotsPerSender - localSlotIdx; // 从当前槽到本流水线槽组末尾的槽数
            // 算这一批能连续读几个槽batchSlots
            uint32_t batchSlots = availSlots;
            if (batchSlots > remainingChunks) {
                batchSlots = remainingChunks;
            }
            if (batchSlots > maxBatchFromHere) {
                batchSlots = maxBatchFromHere;
            }

            uint32_t slotsRead = 0;
            uint32_t tokensRead = 0;

            // 接受的slot数据无空隙时大批量拷贝, 否则逐槽（因为存在脏数据）
            bool noSlotSlack = (tokenSlotSize_ == static_cast<uint64_t>(maxTokensPerSlot_) * config_.rowBytes);
            if (readFromSlot) {
                // Use the existing notification loop and credit publication for this lane.
                // Scatter reads the only slot after the original communication join.
                tokensRead = pipelineRecvCount;
                slotsRead = 1U;
            } else if (noSlotSlack && batchSlots < remainingChunks) {
                CopySlotsNoSlack(slotAreaBase, pipelineBase, pipelineReceived, localReadCnt, pipelineIdx,
                                 slotsPerSender, batchSlots, slotsRead, tokensRead);
            } else {
                CopySlotsPerSlot(slotAreaBase, pipelineBase, pipelineReceived, localReadCnt, pipelineIdx,
                                 slotsPerSender, batchSlots, remaining, slotsRead, tokensRead);
            }

            localReadCnt += slotsRead; // recv消费值更新
            pipelineReceived += tokensRead;
            denseNext += static_cast<int64_t>(tokensRead);
            WriteLocalCounter(
                tokenReadOffset_, srcRank, pipelineIdx,
                static_cast<int32_t>(localReadCnt)); // 记录recv消费值到本rank窗口的credit位置，便于发送卡读
        }
    }

    // 多阶段精确落地：按批读入
    __aicore__ inline void DrainStageSlots(uint64_t slotAreaBase, uint32_t srcRank, uint32_t pipelineIdx,
                                           uint32_t slotsPerSender, uint32_t pipelineRecvCount, int64_t& denseNext,
                                           uint32_t& pipelineReceived, uint32_t& localReadCnt)
    {
        const bool noSlotSlack = (tokenSlotSize_ == static_cast<uint64_t>(maxTokensPerSlot_) * config_.rowBytes);
        while (pipelineReceived < pipelineRecvCount) {
            int64_t room = stageEnd_ - denseNext;
            if (room <= 0) {
                recvPaused_ = true;
                resumeWIdx_ = resumeWIdxCur_;
                pauseRecvCount_ = pipelineReceived;
                pauseLocalReadCnt_ = localReadCnt;
                pauseLandedEnd_ = stageEnd_;
                return;
            }
            uint32_t remaining = pipelineRecvCount - pipelineReceived;
            if (static_cast<int64_t>(remaining) > room) {
                remaining = static_cast<uint32_t>(room);
            }
            uint32_t availSlots = 1U; // 半槽续读时该槽已完整写入，只需继续本槽
            if (partialRows_ == 0U) { // 新槽需等对端写计数；一次读取后按可用整槽数成批拷贝
                int32_t remoteWriteCnt = ReadLocalCounter(tokenWriteOffset_, srcRank, pipelineIdx);
                int32_t spin = 0;
                while (remoteWriteCnt <= 0 || static_cast<uint32_t>(remoteWriteCnt) <= localReadCnt) {
                    remoteWriteCnt = ReadLocalCounter(tokenWriteOffset_, srcRank, pipelineIdx);
                    if (++spin > RECV_WAIT_SPIN_LIMIT) {
                        ascendc_assert(false,
                                       "a2a recv starve(stage): src=%u lane=%u readCnt=%u writeCnt=%d "
                                       "recvCnt=%u recv=%u denseNext=%lld stageEnd=%lld job=%u",
                                       srcRank, pipelineIdx, localReadCnt, remoteWriteCnt, pipelineRecvCount,
                                       pipelineReceived, static_cast<long long>(denseNext),
                                       static_cast<long long>(stageEnd_), jobIndex_);
                        AscendC::Trap();
                    }
                }
                availSlots = static_cast<uint32_t>(remoteWriteCnt) - localReadCnt;
            }
            uint32_t segIdx = localReadCnt % slotsPerSender;
            // 批内槽数：可用整槽数，且不跨本流水线槽组末尾(窗口内槽组首尾不连续)
            uint32_t batchSlots = slotsPerSender - segIdx;
            if (availSlots < batchSlots) {
                batchSlots = availSlots;
            }
            // 本批行数：从断点起不超过批内整槽行数、本 (src,lane) 剩余行数(末槽可能不满)与阶段余量
            uint32_t laneRowsLeft = pipelineRecvCount - localReadCnt * maxTokensPerSlot_ - partialRows_;
            uint32_t batchRows = batchSlots * maxTokensPerSlot_ - partialRows_;
            if (batchRows > laneRowsLeft) {
                batchRows = laneRowsLeft;
            }
            if (batchRows > remaining) {
                batchRows = remaining;
            }
            uint64_t slotArea = slotAreaBase + static_cast<uint64_t>(pipelineIdx * slotsPerSender) * tokenSlotSize_;
            uint64_t srcBase = slotArea + static_cast<uint64_t>(segIdx) * tokenSlotSize_ +
                               static_cast<uint64_t>(partialRows_) * config_.rowBytes;
            if (noSlotSlack || batchSlots == 1U) {
                LocalCopy(StageDst(denseNext), localWinBase_ + srcBase,
                          static_cast<uint64_t>(batchRows) * config_.rowBytes);
            } else {
                // 槽间有脏数据空隙：逐槽拷贝，但对端计数只读一次
                uint32_t rowsLeft = batchRows;
                uint32_t off = partialRows_;
                uint32_t slot = segIdx;
                while (rowsLeft > 0U) {
                    uint32_t thisTokens = maxTokensPerSlot_ - off;
                    if (thisTokens > rowsLeft) {
                        thisTokens = rowsLeft;
                    }
                    LocalCopy(StageDst(denseNext + static_cast<int64_t>(batchRows - rowsLeft)),
                              localWinBase_ + slotArea + static_cast<uint64_t>(slot) * tokenSlotSize_ +
                                  static_cast<uint64_t>(off) * config_.rowBytes,
                              static_cast<uint64_t>(thisTokens) * config_.rowBytes);
                    rowsLeft -= thisTokens;
                    off = 0U;
                    slot++;
                }
            }
            uint32_t rowsDone = partialRows_ + batchRows;
            uint32_t fullSlots = rowsDone / maxTokensPerSlot_;
            partialRows_ = rowsDone % maxTokensPerSlot_;
            localReadCnt += fullSlots;
            pipelineReceived += batchRows;
            denseNext += static_cast<int64_t>(batchRows);
            if (fullSlots > 0U) {
                WriteLocalCounter(tokenReadOffset_, srcRank, pipelineIdx, static_cast<int32_t>(localReadCnt));
            }
        }
    }

    __aicore__ inline void RecvPhase()
    {
        if (jobIndex_ < sendJobCnt_ || jobIndex_ >= sendJobCnt_ + recvJobCnt_) {
            return; // 非 recv job 不参与接收
        }
        if (recvFinished_) {
            return; // 多阶段：已全部收完，不得重复消费(credit/槽已被记为消费)
        }
        recvPaused_ = false; // 续收：上一轮的暂停标记失效，本轮是否再暂停由 DrainSenderSlots 重新判定
        uint32_t recvJobIdx = jobIndex_ - sendJobCnt_;
        uint32_t totalWorkUnits = (config_.rankSize - 1U) * pipelinesPerRank_;
        uint32_t wIdx = recvJobIdx;
        uint32_t resumeReceived = 0U;
        uint32_t resumeLocalReadCnt = 0U;
        if (hasResume_) { // 多阶段暂停后的断点：继续同一个 (src, lane)
            wIdx = resumeWIdx_;
            resumeReceived = pauseRecvCount_;
            resumeLocalReadCnt = pauseLocalReadCnt_;
            hasResume_ = false;
        }
        for (; wIdx < totalWorkUnits; wIdx += recvJobCnt_) {
            uint32_t adjustedSrcRank = wIdx / pipelinesPerRank_;
            uint32_t srcRank = (adjustedSrcRank >= config_.rankId) ? (adjustedSrcRank + 1U) : adjustedSrcRank;
            uint32_t pipelineIdx = wIdx % pipelinesPerRank_;

            uint32_t pipelineRecvCount = 0;
            int64_t pipelineBase = LoadRecvPipelineBase(srcRank, pipelineIdx, pipelineRecvCount);
            if (pipelineRecvCount == 0U && resumeReceived == 0U) {
                continue;
            }
            resumeWIdxCur_ = wIdx;
            if (resumeReceived == 0U) {
                partialRows_ = 0U; // 从 (src, lane) 起点开始，无半槽断点
            }
            DrainSenderSlots(srcRank, pipelineIdx, pipelineBase, pipelineRecvCount, resumeReceived, resumeLocalReadCnt);
            if (recvPaused_) {
                hasResume_ = true;
                return;
            }
            resumeReceived = 0U;
            resumeLocalReadCnt = 0U;
        }
        recvFinished_ = true;
    }

    __aicore__ inline void Drain()
    {
        if (sharedJetty_ != nullptr) {
            sharedJetty_->Drain();
            return;
        }
        for (uint32_t i = 0; i < pendingHandleCount_; i++) {
            int32_t ret = comm_->Drain(pendingHandles_[i]);
            ENGRAM_COMM_CHECK(ret == 0, "Drain failed, ret=%d, rankId=%u, jobIdx=%u\n", ret, config_.rankId, jobIndex_);
        }
        pendingHandleCount_ = 0;
    }

    // 延迟一拍流水: 本轮 MTE2 读入新块, 同时 MTE3 写出上一块(pending), 读写重叠
    __aicore__ inline void CopyPingPongTiles(GlobalTensor<uint8_t>& srcGm, GlobalTensor<uint8_t>& dstGm, uint64_t len)
    {
        LocalTensor<uint8_t> buf0 = copyPing_;
        LocalTensor<uint8_t> buf1 = copyPong_;

        DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};

        uint64_t off = 0;
        uint32_t tileIdx = 0;
        uint64_t pendingOff = 0;
        uint32_t pendingLen = 0;
        uint32_t pendingBufIdx = 0;
        bool hasPendingMte3 = false;

        while (off < len) {
            uint32_t thisLen =
                (len - off > ALLTOALLV_MAX_COPY_BYTES) ? ALLTOALLV_MAX_COPY_BYTES : static_cast<uint32_t>(len - off);
            uint32_t bufIdx = tileIdx % 2U;
            LocalTensor<uint8_t>& buf = (bufIdx == 0U) ? buf0 : buf1;

            if (tileIdx >= 2U) {
                AscendC::WaitFlag<HardEvent::MTE3_MTE2>(evtMte3ToMte2_[bufIdx]);
            }

            DataCopyExtParams mte2Params{1U, thisLen, 0U, 0U, 0U};
            DataCopyPad(buf, srcGm[off], mte2Params, pad);
            AscendC::SetFlag<HardEvent::MTE2_MTE3>(evtMte2ToMte3_[bufIdx]);

            if (hasPendingMte3) {
                AscendC::WaitFlag<HardEvent::MTE2_MTE3>(evtMte2ToMte3_[pendingBufIdx]);
                LocalTensor<uint8_t>& pendBuf = (pendingBufIdx == 0U) ? buf0 : buf1;
                DataCopyExtParams mte3Params{1U, pendingLen, 0U, 0U, 0U};
                DataCopyPad(dstGm[pendingOff], pendBuf, mte3Params);
                AscendC::SetFlag<HardEvent::MTE3_MTE2>(evtMte3ToMte2_[pendingBufIdx]);
            }

            pendingOff = off;
            pendingLen = thisLen;
            pendingBufIdx = bufIdx;
            hasPendingMte3 = true;

            off += thisLen;
            tileIdx++;
        }

        if (hasPendingMte3) {
            AscendC::WaitFlag<HardEvent::MTE2_MTE3>(evtMte2ToMte3_[pendingBufIdx]);
            LocalTensor<uint8_t>& pendBuf = (pendingBufIdx == 0U) ? buf0 : buf1;
            DataCopyExtParams mte3Params{1U, pendingLen, 0U, 0U, 0U};
            DataCopyPad(dstGm[pendingOff], pendBuf, mte3Params);
            AscendC::SetFlag<HardEvent::MTE3_MTE2>(evtMte3ToMte2_[pendingBufIdx]);
        }

        uint32_t last = (tileIdx - 1U) % 2U;
        AscendC::WaitFlag<HardEvent::MTE3_MTE2>(evtMte3ToMte2_[last]);
        if (tileIdx >= 2U) {
            AscendC::WaitFlag<HardEvent::MTE3_MTE2>(evtMte3ToMte2_[last ^ 1U]);
        }
    }

    __aicore__ inline void LocalCopy(GM_ADDR dst, GM_ADDR src, uint64_t len)
    {
        // 本地数据段拷贝: GM→UB→GM pingpong
        if (len == 0) {
            return;
        }

        GlobalTensor<uint8_t> srcGm;
        GlobalTensor<uint8_t> dstGm;
        srcGm.SetGlobalBuffer((__gm__ uint8_t*)src);
        dstGm.SetGlobalBuffer((__gm__ uint8_t*)dst);

        CopyPingPongTiles(srcGm, dstGm, len);
    }

private:
    // 窗口(commBuffer): barrier 标志区 -> write 计数器区 -> read credit 区 -> 数据槽区
    __aicore__ inline void DeriveLayout()
    {
        const auto layout = EngramWindow::GradLayout(config_.winSize, config_.rankSize, pipelinesPerRank_,
                                                     config_.headReserveBytes, config_.numSlots, config_.rowBytes);
        tokenWriteOffset_ = config_.headReserveBytes + layout.counterRegionBytes;
        tokenReadOffset_ = tokenWriteOffset_ + layout.counterRegionBytes;
        tokenDataOffset_ = layout.dataOffset;
        tokenSlotSize_ = layout.tokenSlotBytes;
        maxTokensPerSlot_ = layout.rowsPerSlot;
        CheckEngramGradSlots(maxTokensPerSlot_);
    }

    __aicore__ inline GM_ADDR GetRemoteWinAddr(uint32_t dstRank, uint64_t offset)
    {
        return (GM_ADDR)context_->commBuffer[dstRank] + offset;
    }

    __aicore__ inline uint64_t GetCommHandle(uint32_t dstRank, uint32_t pipelineIdx)
    {
        if (sharedJetty_ != nullptr) {
            return 0U;
        }
        uint32_t channelIdx = pipelineIdx;
        if (channelIdx >= config_.channelsPerRank) {
            channelIdx = 0U;
        }
        return context_->hcommHandle[dstRank * config_.channelsPerRank + channelIdx];
    }

    // 读本卡窗口的 write 计数区（对端写过来的槽数）
    __aicore__ inline int32_t ReadLocalCounter(uint64_t counterOffset, uint32_t srcRank, uint32_t pipelineIdx)
    {
        __gm__ int32_t* counterAddr = reinterpret_cast<__gm__ int32_t*>(
            localWinBase_ + counterOffset +
            (static_cast<uint64_t>(srcRank) * pipelinesPerRank_ + pipelineIdx) * ALLTOALLV_COUNTER_SLOT_BYTES);
        return AscendC::ReadGmBypassDCache(counterAddr);
    }

    // 写本卡窗口的 read credit 区（本卡已消费的槽数）
    __aicore__ inline void WriteLocalCounter(uint64_t counterOffset, uint32_t peerRank, uint32_t pipelineIdx,
                                             int32_t value)
    {
        LocalTensor<int32_t> valLocal = statusUb_;
        valLocal.SetValue(0, value);
        AllToAllvSyncFunc<HardEvent::S_MTE3>(*pipe_);

        GM_ADDR counterAddr =
            localWinBase_ + counterOffset +
            (static_cast<uint64_t>(peerRank) * pipelinesPerRank_ + pipelineIdx) * ALLTOALLV_COUNTER_SLOT_BYTES;
        GlobalTensor<int32_t> counterGM;
        counterGM.SetGlobalBuffer((__gm__ int32_t*)counterAddr);
        DataCopyParams valParams = {1U, static_cast<uint16_t>(ALLTOALLV_UB_ALIGN), 0U, 0U};
        DataCopyPad(counterGM, valLocal, valParams);
        AllToAllvSyncFunc<HardEvent::MTE3_S>(*pipe_);
    }

    __aicore__ inline void PrefetchCreditCounter(uint32_t dstRank, uint32_t pipelineIdx)
    {
        if (creditReadInFlight_) {
            return;
        }

        GM_ADDR scratchAddr = config_.creditScratchGM + static_cast<uint64_t>(jobIndex_) * ALLTOALLV_UB_ALIGN;
        LocalTensor<int32_t> sentinelLocal = statusUb_;
        sentinelLocal.SetValue(0, ALLTOALLV_CREDIT_SENTINEL);
        AllToAllvSyncFunc<HardEvent::S_MTE3>(*pipe_);
        GlobalTensor<int32_t> scratchGM;
        scratchGM.SetGlobalBuffer((__gm__ int32_t*)scratchAddr);
        DataCopyParams sentinelParams = {1U, static_cast<uint16_t>(ALLTOALLV_UB_ALIGN), 0U, 0U};
        DataCopyPad(scratchGM, sentinelLocal, sentinelParams);
        AllToAllvSyncFunc<HardEvent::MTE3_S>(*pipe_);

        GM_ADDR remoteCounterAddr =
            GetRemoteWinAddr(dstRank, tokenReadOffset_) +
            (static_cast<uint64_t>(config_.rankId) * pipelinesPerRank_ + pipelineIdx) * ALLTOALLV_COUNTER_SLOT_BYTES;
        uint64_t handle = GetCommHandle(dstRank, pipelineIdx);
        int32_t ret = sharedJetty_ != nullptr ?
                          sharedJetty_->ReadCredit(dstRank, scratchAddr, remoteCounterAddr, sizeof(int32_t)) :
                          comm_->ReadNbi(handle, scratchAddr, remoteCounterAddr, sizeof(int32_t));
        ENGRAM_COMM_CHECK(ret == 0, "CreditRead launch failed, ret=%d, rankId=%u, dstRank=%u\n", ret, config_.rankId,
                          dstRank);
        creditReadInFlight_ = true;
    }

    __aicore__ inline int32_t CompleteCreditCounter()
    {
        GM_ADDR scratchAddr = config_.creditScratchGM + static_cast<uint64_t>(jobIndex_) * ALLTOALLV_UB_ALIGN;
        GlobalTensor<int32_t> scratchGM;
        scratchGM.SetGlobalBuffer((__gm__ int32_t*)scratchAddr);
        LocalTensor<int32_t> creditLocal = statusUb_;
        int32_t value = ALLTOALLV_CREDIT_SENTINEL;
        while (value == ALLTOALLV_CREDIT_SENTINEL) {
            DataCopyExtParams cpParams{1U, static_cast<uint32_t>(ALLTOALLV_UB_ALIGN), 0U, 0U, 0U};
            DataCopyPadExtParams<int32_t> cpPad{false, 0, 0, 0};
            DataCopyPad(creditLocal, scratchGM, cpParams, cpPad);
            AllToAllvSyncFunc<HardEvent::MTE2_S>(*pipe_);
            value = creditLocal.GetValue(0);
        }
        creditReadInFlight_ = false;
        return value;
    }

    __aicore__ inline void RetireCreditCounter()
    {
        if (!creditReadInFlight_) {
            return;
        }
        (void)CompleteCreditCounter();
    }

    // 信用检查：窗口将满时预取/等待对端消费计数
    __aicore__ inline void WaitSlotCredit(uint32_t dstRank, uint32_t pipelineIdx, uint32_t localWriteCnt,
                                          int32_t& remoteReadCnt)
    {
        uint32_t slotsPerSender = config_.numSlots / pipelinesPerRank_;
        if (!creditReadInFlight_ && localWriteCnt + 1U >= static_cast<uint32_t>(remoteReadCnt) + slotsPerSender) {
            // 即将满，先读credit，异步发起一次"读对端窗口 credit 计数格"的 RDMA（ReadNbi），结果落到 scratch
            // 后立刻返回不等完成
            PrefetchCreditCounter(dstRank, pipelineIdx);
        }
        while (localWriteCnt >= static_cast<uint32_t>(remoteReadCnt) &&
               localWriteCnt - static_cast<uint32_t>(remoteReadCnt) >= slotsPerSender) {
            PrefetchCreditCounter(dstRank, pipelineIdx);
            remoteReadCnt = CompleteCreditCounter(); // 等待credit读完成
        }
    }

    // 发送一个槽（拼块 ≤ maxTokensPerSlot_），NBI 写失败重试；返回本槽 token 数
    __aicore__ inline uint32_t SendOneSlot(uint64_t handle, uint32_t dstRank, uint32_t pipelineIdx, int64_t sdispl,
                                           int32_t sendCount, uint32_t totalSent, uint32_t localWriteCnt)
    {
        uint32_t slotsPerSender = config_.numSlots / pipelinesPerRank_;
        uint32_t remaining = static_cast<uint32_t>(sendCount) - totalSent;
        uint32_t chunkLen = (remaining > maxTokensPerSlot_) ? maxTokensPerSlot_ : remaining;
        ascendc_assert(chunkLen != 0U, "SendUnitRemote chunkLen is 0");

        uint64_t slotBase = static_cast<uint64_t>(config_.rankId) * config_.numSlots * tokenSlotSize_;
        uint64_t slotIdx = static_cast<uint64_t>(pipelineIdx) * slotsPerSender +
                           (static_cast<uint64_t>(localWriteCnt) % slotsPerSender);
        uint64_t slotOffset = tokenDataOffset_ + slotBase + slotIdx * tokenSlotSize_;
        GM_ADDR remoteSlotAddr = GetRemoteWinAddr(dstRank, slotOffset);
        GM_ADDR srcAddr = config_.srcGM + static_cast<uint64_t>(sdispl + totalSent) * config_.rowBytes;
        uint64_t dataBytes = static_cast<uint64_t>(chunkLen) * config_.rowBytes;

        GM_ADDR remoteCounterAddr =
            GetRemoteWinAddr(dstRank, tokenWriteOffset_) +
            (static_cast<uint64_t>(config_.rankId) * pipelinesPerRank_ + pipelineIdx) * ALLTOALLV_COUNTER_SLOT_BYTES;
        const uint64_t notify = static_cast<uint64_t>(localWriteCnt + 1);
        int32_t ret = 0;
        // 沿用反向AllToAllv的重试策略，仅重试未成功入队的槽写，提交或排空失败不重放。
        for (uint32_t attempt = 0; attempt <= ALLTOALLV_RETRY_COUNT; ++attempt) {
            ret = sharedJetty_ != nullptr ?
                      sharedJetty_->WriteNotify(dstRank, remoteSlotAddr, srcAddr, dataBytes, remoteCounterAddr, notify,
                                                chunkLen == remaining) :
                      comm_->WriteWithNotifyNbi<true, PIPE_S, PIPE_MTE3, ALLTOALLV_URMA_FENCE_CFG>(
                          handle, remoteSlotAddr, srcAddr, dataBytes, remoteCounterAddr, notify);
            if (ret == 0) {
                break;
            }
        }
        ENGRAM_COMM_CHECK(ret == 0, "WriteWithNotifyNbi failed after %u retries, ret=%d, rankId=%u, dstRank=%u\n",
                          ALLTOALLV_RETRY_COUNT, ret, config_.rankId, dstRank);
        return chunkLen;
    }

    // 句柄暂存：数组满时排空后追加本通道句柄
    __aicore__ inline void PushPendingHandle(uint64_t handle)
    {
        if (pendingHandleCount_ >= ALLTOALLV_MAX_PENDING) {
            Drain();
        }
        ascendc_assert(pendingHandleCount_ < ALLTOALLV_MAX_PENDING, "pendingHandles overflow: count=%u, max=%u",
                       pendingHandleCount_, ALLTOALLV_MAX_PENDING);
        pendingHandles_[pendingHandleCount_] = handle;
        pendingHandleCount_++;
    }

    __aicore__ inline void SendUnitRemote(uint32_t dstRank, uint32_t pipelineIdx, int32_t sendCount, int64_t sdispl)
    {
        if (sharedJetty_ != nullptr) {
            sharedJetty_->InitIfNeeded(*pipe_, *comm_, context_, jobIndex_);
        }
        uint64_t handle = GetCommHandle(dstRank, pipelineIdx);
        uint32_t totalSent = 0;
        uint32_t localWriteCnt = 0; // 本端已经发送的槽数
        int32_t remoteReadCnt = 0;  // 对端消费的槽数
        // 当已经发送的小于需要发送的任务，就while循环
        while (totalSent < static_cast<uint32_t>(sendCount)) {
            WaitSlotCredit(dstRank, pipelineIdx, localWriteCnt, remoteReadCnt);
            uint32_t chunkLen = SendOneSlot(handle, dstRank, pipelineIdx, sdispl, sendCount, totalSent, localWriteCnt);
            localWriteCnt++;
            totalSent += chunkLen;
        }
        RetireCreditCounter(); // 最后一次credit可能预取成功导致没有执行complete，此处complete兜底
        if (sharedJetty_ != nullptr) {
            sharedJetty_->Submit();
        } else {
            PushPendingHandle(handle);
        }
    }

    AllToAllvConfig config_;
    EngramGradSharedJetty* sharedJetty_{nullptr};
    __gm__ const EngramCommContext* context_{nullptr};
    AscendC::Hcomm<COMM_PROTOCOL_UBC_CTP>* comm_{nullptr};
    AscendC::LocalTensor<int32_t> statusUb_;
    AscendC::LocalTensor<uint8_t> copyPing_;
    AscendC::LocalTensor<uint8_t> copyPong_;
    AscendC::TPipe* pipe_{nullptr};
    GM_ADDR localWinBase_{0};

    uint32_t jobIndex_{0};
    uint32_t pipelinesPerRank_{1};

    uint64_t tokenWriteOffset_{0};
    uint64_t tokenReadOffset_{0};
    uint64_t tokenDataOffset_{0};
    uint64_t tokenSlotSize_{0};
    uint32_t maxTokensPerSlot_{1};

    bool directPayload_{false};
    uint64_t earlyWriteEnd_{0U};
    // 多阶段落地状态（仅接收 job 使用）
    int64_t stageBase_{0};
    int64_t stageEnd_{ALLTOALLV_STAGE_UNBOUNDED};
    int64_t stageBufRows_{0};   // 落地环每个半区行数(0 = 单缓冲)
    int64_t stageBufRowOff_{0}; // 当前块所在半区在落地环内的起始行
    bool recvPaused_{false};
    bool recvFinished_{false};
    bool hasResume_{false};
    uint32_t resumeWIdx_{0};
    uint32_t resumeWIdxCur_{0};
    uint32_t pauseRecvCount_{0};
    uint32_t pauseLocalReadCnt_{0};
    int64_t pauseLandedEnd_{0};
    uint32_t partialRows_{0}; // 多阶段：当前槽(localReadCnt 对应槽)已读行数，>0 表示半槽断点(该槽尚未归还 credit)
    uint64_t pendingHandles_[ALLTOALLV_MAX_PENDING]{0};
    uint32_t pendingHandleCount_{0};
    bool creditReadInFlight_{false};
    int32_t evtMte2ToMte3_[2] = {0, 0};
    int32_t evtMte3ToMte2_[2] = {0, 0};

public:
    uint32_t sendJobCnt_{1};
    uint32_t recvJobCnt_{1};
};

} // namespace Mc2Kernel

#endif
