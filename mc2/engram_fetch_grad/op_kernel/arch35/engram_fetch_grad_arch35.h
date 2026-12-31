/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ENGRAM_FETCH_GRAD_ARCH35_H
#define ENGRAM_FETCH_GRAD_ARCH35_H

#if __has_include("version/asc_devkit_version.h") && __has_include("version/hcomm_version.h")
#include "version/asc_devkit_version.h"
#include "version/hcomm_version.h"

#if (ASC_DEVKIT_VERSION_NUM >= 90200000) && (HCOMM_VERSION_NUM >= 90200000)
#define ENABLE_ENGRAM_FETCH_GRAD_KERNEL
#endif

#endif

#if ASC_DEVKIT_MAJOR >= 9
#include "basic_api/kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

#include "kernel_tiling/kernel_tiling.h"
#include "../../../common/moe/op_kernel/engram_window.h"
#include "../engram_fetch_grad_tiling_data.h"
#include "../engram_fetch_grad_utils.h"
#include "adv_api/hccl/hccl.h"
#if __has_include("adv_api/hcomm/hcomm.h")
#include "adv_api/hcomm/hcomm.h"
#endif

#include "engram_fetch_grad_unique.h"
#include "sort/sort_lib.h"
#if defined(ENABLE_ENGRAM_FETCH_GRAD_KERNEL)
#include "all_to_all_v_udma_put.h"
#endif
#include "adv_api/reduce/sum.h"

namespace Mc2Kernel {

#if defined(ENABLE_ENGRAM_FETCH_GRAD_KERNEL)

using namespace AscendC;

// 核内多流水同步暂保留 SetFlag/WaitFlag（950 代际存量口径），后续迭代迁移 AscendC::Mutex。
template <AscendC::HardEvent event>
__aicore__ inline void EngramFetchGradSyncFunc()
{
    int32_t eventID = static_cast<int32_t>(GetTPipePtr()->FetchEventID(event));
    AscendC::SetFlag<event>(eventID);
    AscendC::WaitFlag<event>(eventID);
}

class EngramFetchGradArch35 {
public:
    __aicore__ inline EngramFetchGradArch35() = default;

    __aicore__ inline void Init(GM_ADDR commContext, GM_ADDR gradFetched, GM_ADDR perm, GM_ADDR sendCounts,
                                GM_ADDR recvCounts, GM_ADDR recvLocalEntry, GM_ADDR numRecv, GM_ADDR gradUniqueOut,
                                GM_ADDR uniqueLocalEntryOut, GM_ADDR numUniqueOut, GM_ADDR workspaceGM, TPipe* pipe,
                                const EngramFetchGradTilingData* tilingData);

    __aicore__ inline void Process();

private:
    __aicore__ inline void WriteNbiChecked(uint64_t handle, GM_ADDR dst, GM_ADDR src, uint64_t len);
    __aicore__ inline void DrainChecked(uint64_t handle);
    __aicore__ inline void UnsortGrad();
    __aicore__ inline void UnsortGradUnaligned(GlobalTensor<int32_t>& permGM, int64_t start, int64_t end);
    __aicore__ inline void UnsortGradAligned(int64_t start, int64_t end);
    __aicore__ inline void StoreGradPingPong(LocalTensor<uint8_t>& buf0, LocalTensor<uint8_t>& buf1, int32_t curBuf,
                                             int64_t base0, uint32_t n0, bool& stored0, bool& stored1);
    __aicore__ inline void ReduceRequestGrad();
    struct RunCut {
        int64_t run;
        int64_t start;
        int64_t end; // start == end for a whole-run boundary
    };
    __aicore__ inline RunCut FindRunCut(LocalTensor<int32_t> starts, int64_t target, int64_t maxRun);
    __aicore__ inline void ReduceGradPart(int64_t run, int64_t start, int64_t end, uint32_t capacity);
    __aicore__ inline void MergeGradParts(int64_t run, int64_t firstCore);
    __aicore__ inline void ReduceWholeRuns(int64_t lo, int64_t hi, uint32_t capacity, GlobalTensor<int32_t> offsets,
                                           bool cached = false);
    __aicore__ inline void ReduceGradTile(int64_t base, uint32_t begin, uint32_t stop, LocalTensor<uint8_t>& buf,
                                          uint32_t capacity);
    __aicore__ inline uint32_t LoadRunRows(int64_t pos, int64_t end, LocalTensor<uint8_t>& buf, uint32_t capacity);
    __aicore__ inline void StoreGradRows(int64_t base, uint32_t count, LocalTensor<uint8_t> buf);
    template <bool Reduce = false>
    __aicore__ inline uint32_t LoadGradChunk(int64_t pos, int64_t end, LocalTensor<uint8_t>& buf, int32_t bufIdx,
                                             LocalTensor<int32_t>& idxUb, uint32_t tokensPerBuf);
    __aicore__ inline void StoreGradChunk(int64_t base, uint32_t count, LocalTensor<uint8_t>& buf, int32_t bufIdx);
    __aicore__ inline void InitFlagsAndDispls(uint32_t numRecv);
    __aicore__ inline void LoadTilingData(const EngramFetchGradTilingData* tilingData);
    __aicore__ inline void CalcWorkSpaceOffset(const EngramFetchGradTilingData* tilingData);
    __aicore__ inline void InitBuffers();
    __aicore__ inline uint32_t CalcTempBufferBytes(uint32_t statusBufSize);
    __aicore__ inline void CalcFullRowBufferBytes();
    __aicore__ inline void AssertScatterBufferCapacity();
    __aicore__ inline void SetAllToAllvConfig();
    __aicore__ inline void RunSortPhase(uint32_t numRecv);
    __aicore__ inline bool RunExchangeAndSortPhase(uint32_t numRecv, bool countInSortGroup);
    __aicore__ inline void RunScatterStage(uint32_t numRecv, bool countInSortGroup);
    __aicore__ inline void PrepareScatterUb();
    __aicore__ inline void InitStageScratch();
    __aicore__ inline void RecvStageLoop(uint32_t numRecv); // 接收 job：收满一阶段(整槽对齐) → 握手 → 续收
    __aicore__ inline void RunMultiStageScatter(uint32_t numRecv); // sort 核：round0 整段散射 + 逐溢出块处理
    struct StageScatterArgs {
        uint32_t numRecv;
        GM_ADDR entryGM;
        GM_ADDR uniqueEntryGM;
        GM_ADDR numUniqueGM;
        GM_ADDR gradUniqueGM;
        GM_ADDR ringGM;
        GM_ADDR sortCompanionGM;
        GM_ADDR coreStartGM;
        GM_ADDR segCountGM;
        bool writeOutputs;
    };
    __aicore__ inline StageScatterArgs MakeStageScatterArgs(uint32_t numRecv, GM_ADDR ringGM, bool writeOutputs) const
    {
        return StageScatterArgs{numRecv, recvLocalEntryGM_, uniqueLocalEntryOutGM_, numUniqueOutGM_, gradUniqueOutGM_,
                                ringGM,  sortCompanionGM_,  coreStartGM_,           segCountGM_,     writeOutputs};
    }
    __aicore__ inline void RunStageScatterWorkers(const StageScatterArgs& args);
    __aicore__ inline void CopySelfRowsToRing(int64_t base, int64_t end, GM_ADDR ringGM);
    __aicore__ inline void StageCountAdd(uint32_t slot);
    __aicore__ inline int32_t StageReadCounter(uint32_t slot);
    __aicore__ inline void StageWaitCount(uint32_t slot, int32_t target);
    __aicore__ inline void StageWaitJobsLanded(int64_t end); // 逐接收 job 确认本块已全部落地
    __aicore__ inline void StagePublishRound(int64_t landedEnd);
    __aicore__ inline void SortGroupBarrier();
    __aicore__ inline void PrepareGradientPayload(uint32_t numRecv);
    __aicore__ inline void StoreSelfLanes(int64_t base, uint32_t count, const LocalTensor<uint8_t>& buf);
    __aicore__ inline void RemapGradientCompanion(uint32_t numRecv);
    __aicore__ inline void RunScatterCount(uint32_t numRecv);
    __aicore__ inline void CrossRankBarrierIssue();
    __aicore__ inline void CrossRankBarrierWait();

    __aicore__ inline void WaitAllStatusFlags(GM_ADDR statusWinBase, uint32_t expectCount);
    __aicore__ inline void ClearStatusFlags(GM_ADDR statusWinBase);
    __aicore__ inline uint64_t GetCommHandle(uint32_t dstRank, uint32_t pipelineIdx);
    __aicore__ inline GM_ADDR GetRemoteWinAddr(uint32_t dstRank, uint64_t offset);

    // ══ 核分区掩盖 ══
    __aicore__ inline void InitCorePartition();
    __aicore__ inline void SoftBarrier();         // sort 子集软屏障(每代一页)
    __aicore__ inline void InitSortBarrierArea(); // 屏障页区初始清零(core0, 一次性)
    GM_ADDR gradFetchedGM_{nullptr};
    GM_ADDR permGM_{nullptr};
    GM_ADDR recvLocalEntryGM_{nullptr};
    GM_ADDR sourceEntriesGM_{nullptr};
    GM_ADDR runStartsGM_{nullptr};
    GM_ADDR runTotalsGM_{nullptr};
    GM_ADDR numRecvGM_{nullptr};
    GM_ADDR gradUniqueOutGM_{nullptr};
    GM_ADDR uniqueLocalEntryOutGM_{nullptr};
    GM_ADDR numUniqueOutGM_{nullptr};
    GM_ADDR workspaceGM_{nullptr};
    __gm__ EngramCommContext* ctxPtr_{nullptr};

    uint32_t aivId_{0};
    uint32_t totalBlocks_{1};
    uint32_t rankId_{0};
    uint32_t numRanks_{0};
    uint32_t channelsPerRank_{1};
    int32_t numEntriesPerRank_{0};
    int64_t numTokens_{0};
    int64_t requestRows_{0};
    bool dedup_{false};
    bool promote_{false};
    int64_t hiddenBytes_{0};
    int64_t hiddenDim_{0};
    int64_t totalRecv_{0};
    int64_t stageRows_{0}; // 落地环半区行数（tiling 下发；chunkRows==0 时为整段落地缓冲行数，行为与旧版一致）
    int64_t chunkRows_{0}; // 多阶段每块行数(= stageRows，块 k 落在半区 k&1)；0 = 单阶段
    int32_t inputDtype_{0};
    int32_t outputDtype_{0};
    uint64_t winSize_{0};
    uint64_t ubSize_{0};
    uint32_t gradSubBatch_{Mc2Kernel::GRAD_SUB_BATCH};
    uint32_t uniqueEntryBytes_{0};

    uint32_t numSendCores_{0};
    uint32_t numRecvCores_{0};
    bool isSender_{false};
    bool isReceiver_{false};
    bool isFlagCore_{false};

    GM_ADDR gradSortedGM_{nullptr};
    GM_ADDR recvGradGM_{nullptr};
    GM_ADDR sendCountsGM_{nullptr};
    GM_ADDR recvCountsGM_{nullptr};
    GM_ADDR sdisplsGM_{nullptr};
    GM_ADDR rdisplsGM_{nullptr};
    GM_ADDR counterScratchGM_{nullptr};
    GM_ADDR flagScratchGM_{nullptr};
    GM_ADDR segCountGM_{nullptr};
    GM_ADDR coreStartGM_{nullptr};
    GM_ADDR sortCompanionGM_{nullptr};
    GM_ADDR sortWorkspaceGm_{nullptr};
    GM_ADDR stageSyncGM_{nullptr}; // 多阶段 sort 核 ↔ 接收 job 的握手计数区
    int64_t stageAccumRows_{0};    // 非 fp32 输出多阶段：fp32 部分和表行数(unique 数上界)，0=不需要
    GM_ADDR stageAccumGM_{nullptr}; // stageAccum[compactIdx][hidden] fp32，全部块散射后统一量化写回 gradUnique
    bool directPayload_{false};
    // recvGrad 按落地环申请：chunkRows==0 时 stageRows 行(单阶段)，否则 STAGE_BUF_NUM × stageRows 行(双缓冲)
    int64_t selfSendStart_{0};
    int64_t selfRecvStart_{0};
    uint32_t selfRows_{0};
    static constexpr uint32_t MAP_CUTS = 64U;
    static constexpr uint32_t MAP_TILE_ROWS = 1024U;
    static constexpr uint32_t MAP_VF_ROWS = 64U;
    static constexpr uint32_t CROSS_KERNEL_RESERVED_SLOTS = 2U;  // 窗口头跨kernel保留槽区数(fwd/bwd各占1槽)
    static constexpr uint32_t FORWARD_INDICES_REGION_COUNT = 2U; // indices write/read
    static constexpr uint32_t FORWARD_SEND_COUNT_REGION_COUNT = 1U;
    // 前向窗口固定区：2 个跨kernel保留槽(第2个即countFlag) + indices写读/sendCount。
    static constexpr uint32_t FORWARD_FIXED_REGION_COUNT =
        CROSS_KERNEL_RESERVED_SLOTS + FORWARD_INDICES_REGION_COUNT + FORWARD_SEND_COUNT_REGION_COUNT;
    // 前向 token write/read 两个计数区，宽度随每 rank 通道数放大。
    static constexpr uint32_t FORWARD_TOKEN_REGION_COUNT = 2U;

    uint32_t sortNumTileData_{0U}; // SortLib tile 元素数
    uint32_t sortTmpUbSize_{0U};   // SortLib AscendC::Sort 临时 UB
    uint32_t aivNumTiling_{0U};    // tiling 侧平台核数(策略换算基准; 运行期实际核数=totalBlocks_)
    uint32_t sortCoreCnt_{0U};     // tiling 决定的 sort 参与核数(编排策略, 运行期钳位执行)
    uint32_t chunkElems_{0U};

    TBuf<> entryBuf_;
    TBuf<> gradBuf_;
    AscendC::TPipe* tpipe_{nullptr};
    int32_t eventMte2ToMte3_[2] = {0, 0}; // UnsortGrad/LoadGradChunk 乒乓事件(LocalCopy 事件归 allToAllv_)
    int32_t eventMte3ToMte2_[2] = {0, 0};
    Mc2Kernel::AllToAllvPut allToAllv_; // 变长全交换模块(pipelinesPerRank/窗口布局/credit 协议内聚)
    TBuf<> hcommBuf_;
    EngramGradSharedJetty sharedJetty_;
    bool useSharedJetty_{false};
    TBuf<> statusBuf_;
    TBuf<> tempBuf_;
    TBuf<> runStartsBuf_;
    TBuf<> indicesBuf_;
    uint32_t indicesBufElements_{0};
    uint32_t unsortBatch_{0};
    TBuf<> castFp32Buf_;
    TBuf<> accumBuf_;
    uint32_t statusBufBytes_{0U};
    uint32_t tempBufBytes_{0U};
    uint32_t indicesBufBytes_{0U};
    uint32_t castBufBytes_{0U};
    uint32_t accumBufBytes_{0U};

    AscendC::Hcomm<COMM_PROTOCOL_UBC_CTP> hcomm_;
    EngramFetchGradUnique::EngramFetchGradUnique uniqueScatter_;

    bool isAllToAllvCore_{false};
    bool isSortCore_{false};
    bool useCorePartition_{false};
    uint32_t sortCoreIdx_{0};
    uint32_t sortCoreBase_{0};
    uint32_t numSortCores_{0};
    static constexpr uint32_t SOFT_BARRIER_MAX_GENS = 16U;
    static constexpr uint32_t SOFT_BARRIER_SPIN_PAUSE_ITERS = 64U; // 软屏障自旋等待的单轮空转拍数(降低GM轮询总线压力)
    static constexpr uint32_t RADIX_TRIM_MIN_ACTIVE_CORES = 12U; // 活跃核数低于此值不裁radix轮(小场景裁轮无收益)
    static constexpr uint32_t RADIX_BITS_PER_ROUND = 8U; // 每轮LSD排序按1字节=8bit

    uint32_t softBarrierGen_{0};
    uint32_t softBarrierPageInts_{0};
    GM_ADDR sortBarrierGM_{nullptr};

    bool multiStage_{false}; // numRecv > 2×chunkRows：按 dense 行区间分块落地(双缓冲环)，逐块散射累加（整段排序已完成）
    uint32_t stageBarrierGen_{0}; // 多阶段 sort 核组内屏障代数（计数单调递增，无需复位）
    static constexpr uint32_t STAGE_SYNC_BYTES = 1024U;
    static constexpr uint32_t STAGE_SYNC_MAX_RECV_JOBS = 96U; // LANDED_BASE + 96 ≤ 128，不与 SORT_BAR/计数槽重叠
    // stageSync 计数区槽位（int32 下标；REPORT/DONE/SORT_BAR 计数槽按 32B 间隔，LANDED 按 int32 连续）
    static constexpr uint32_t STAGE_SYNC_REPORT = 0U;    // 接收 job 每轮汇报次数
    static constexpr uint32_t STAGE_SYNC_DONE = 8U;      // sort 核每轮完成次数
    static constexpr uint32_t STAGE_SYNC_SORT_BAR = 24U; // sort 核组内屏障计数
    static constexpr uint32_t STAGE_SYNC_LANDED_BASE =
        32U; // [32, 32+numRecvCores) 各接收 job 已落地 dense 行末尾(sort 核逐 job 等待 >= 本块末尾)
    static constexpr uint32_t STAGE_SYNC_SPIN_PAUSE_ITERS = 64U;
    static constexpr int32_t STAGE_SYNC_SPIN_LIMIT = RECV_WAIT_SPIN_LIMIT; // 与 a2a 接收等待共用同一自旋上限

    friend struct EngramSortSoftBarrier;
};

struct EngramSortSoftBarrier {
    EngramFetchGradArch35* self;
    __aicore__ inline void operator()() const
    {
        self->SoftBarrier();
    }
};

__aicore__ inline void EngramFetchGradArch35::WriteNbiChecked(uint64_t handle, GM_ADDR dst, GM_ADDR src, uint64_t len)
{
    int32_t ret = hcomm_.WriteNbi(handle, dst, src, len);
    ENGRAM_COMM_CHECK(ret == 0, "WriteNbi failed, ret=%d, rankId=%u, aivId=%u\n", ret, rankId_, aivId_);
}

__aicore__ inline void EngramFetchGradArch35::DrainChecked(uint64_t handle)
{
    int32_t ret = hcomm_.Drain(handle);
    ENGRAM_COMM_CHECK(ret == 0, "Drain failed, ret=%d, rankId=%u, aivId=%u\n", ret, rankId_, aivId_);
}

__aicore__ inline uint64_t EngramFetchGradArch35::GetCommHandle(uint32_t dstRank, uint32_t pipelineIdx)
{
    uint32_t channelIdx = pipelineIdx;
    if (channelIdx >= channelsPerRank_) {
        channelIdx = 0U;
    }
    return ctxPtr_->hcommHandle[dstRank * channelsPerRank_ + channelIdx];
}

// 跨 rank barrier 用(窗口地址 = commBuffer[dst] + offset)
__aicore__ inline GM_ADDR EngramFetchGradArch35::GetRemoteWinAddr(uint32_t dstRank, uint64_t offset)
{
    return (GM_ADDR)ctxPtr_->commBuffer[dstRank] + offset;
}

__aicore__ inline void EngramFetchGradArch35::WaitAllStatusFlags(GM_ADDR statusWinBase, uint32_t expectCount)
{
    int32_t sumOfFlag = 0;
    int32_t compareFlag = static_cast<int32_t>(expectCount);
    while (sumOfFlag != compareFlag) {
        sumOfFlag = 0;
        for (uint32_t i = 0; i < numRanks_; i++) {
            __gm__ int32_t* slotPtr = (__gm__ int32_t*)(statusWinBase + i * STATE_OFFSET);
            sumOfFlag += AscendC::ReadGmBypassDCache(slotPtr);
        }
    }
}

__aicore__ inline void EngramFetchGradArch35::ClearStatusFlags(GM_ADDR statusWinBase)
{
    LocalTensor<int32_t> cleanTensor = statusBuf_.Get<int32_t>();
    Duplicate<int32_t>(cleanTensor, 0, numRanks_ * STATE_OFFSET / sizeof(int32_t));
    EngramFetchGradSyncFunc<HardEvent::V_MTE3>();
    GlobalTensor<int32_t> statusGM;
    statusGM.SetGlobalBuffer((__gm__ int32_t*)statusWinBase);
    DataCopy(statusGM, cleanTensor, numRanks_ * STATE_OFFSET / sizeof(int32_t));
    EngramFetchGradSyncFunc<HardEvent::MTE3_S>();
}

__aicore__ inline static uint32_t AlignRowStride(uint32_t hiddenBytes)
{
    return (hiddenBytes + Mc2Kernel::UB_ALIGN - 1U) / Mc2Kernel::UB_ALIGN * Mc2Kernel::UB_ALIGN;
}

__aicore__ inline static uint32_t MaxGradRowsPerPing(uint32_t hiddenBytes, uint32_t gradSubBatch)
{
    uint32_t maxByPong = Mc2Kernel::GRAD_PING_BYTES / AlignRowStride(hiddenBytes);
    if (maxByPong < 1U) {
        maxByPong = 1U;
    }
    if (maxByPong > gradSubBatch) {
        maxByPong = gradSubBatch;
    }
    return maxByPong;
}

__aicore__ inline static uint32_t CastBufBytes(uint32_t hiddenDim, uint32_t maxByPong)
{
    uint32_t fp32RowStride =
        (hiddenDim * sizeof(float) + Mc2Kernel::UB_ALIGN - 1U) / Mc2Kernel::UB_ALIGN * Mc2Kernel::UB_ALIGN;
    return Ceil(fp32RowStride * maxByPong * 2U, UB_ALIGN) * UB_ALIGN;
}

__aicore__ inline static uint32_t AccumBufBytes(uint32_t hiddenDim)
{
    return Ceil(hiddenDim * sizeof(float), UB_ALIGN) * UB_ALIGN * Mc2Kernel::ACCUM_BUF_COPIES;
}

__aicore__ inline static uint32_t UniqueEntryBytes(uint32_t hiddenDim, int32_t outputDtype)
{
    uint32_t bytes = Mc2Kernel::FLUSH_CAST_HEAD_BYTES;
    if (outputDtype != Mc2Kernel::ENGRAM_DT_FLOAT) {
        uint32_t castHalfBytes =
            (hiddenDim * 2U + Mc2Kernel::UB_ALIGN - 1U) / Mc2Kernel::UB_ALIGN * Mc2Kernel::UB_ALIGN;
        bytes += 2U * castHalfBytes;
    }
    return bytes;
}

__aicore__ inline void EngramFetchGradArch35::LoadTilingData(const EngramFetchGradTilingData* tilingData)
{
    numEntriesPerRank_ = tilingData->numEntriesPerRank;
    numTokens_ = tilingData->numTokens;
    requestRows_ = numTokens_;
    dedup_ = tilingData->dedupMode != 0U;
    promote_ = dedup_ && tilingData->outputDtype != Mc2Kernel::ENGRAM_DT_FLOAT;
    hiddenBytes_ = tilingData->hiddenBytes;
    hiddenDim_ = tilingData->hiddenDim;
    totalRecv_ = tilingData->totalRecv;
    stageRows_ = tilingData->stageRows;
    chunkRows_ = tilingData->chunkRows;
    stageAccumRows_ = tilingData->stageAccumRows;
    inputDtype_ = tilingData->inputDtype;
    outputDtype_ = tilingData->outputDtype;
    ubSize_ = tilingData->ubSize;
    winSize_ = tilingData->commBufferSize;
    gradSubBatch_ = tilingData->gradSubBatch; // 一次GM加载到累加的粒度，scatter 阶段子批行数上限
    sortNumTileData_ = tilingData->sortNumTileData;
    sortTmpUbSize_ = tilingData->sortTmpUbSize;
    chunkElems_ = tilingData->chunkElems; // 行太大时切分多 chunk；元素数由 host 按 UB 池预算自适应下发（2 的幂，≥128）
    aivNumTiling_ = tilingData->aivNum;
    sortCoreCnt_ = tilingData->sortCoreCnt;

    ascendc_assert(aivNumTiling_ != 0U && sortCoreCnt_ != 0U && gradSubBatch_ != 0U,
                   "invalid tiling: aivNum=%u, sortCoreCnt=%u, gradSubBatch=%u", aivNumTiling_, sortCoreCnt_,
                   gradSubBatch_);

    // ub装不下时需要按chunk处理
    if (chunkElems_ > 0U) {
        uint32_t chunkFp32Stride =
            (chunkElems_ * sizeof(float) + Mc2Kernel::UB_ALIGN - 1U) / Mc2Kernel::UB_ALIGN * Mc2Kernel::UB_ALIGN;
        castBufBytes_ = (inputDtype_ != Mc2Kernel::ENGRAM_DT_FLOAT) ? chunkFp32Stride : 0U;
        accumBufBytes_ = Mc2Kernel::ACCUM_BUF_COPIES * chunkFp32Stride; // 累加行双缓冲份数单一权威
        // 必要的unique阶段大小; 非 fp32 输出再加 cast staging 双缓冲
        uniqueEntryBytes_ = Mc2Kernel::FLUSH_CAST_HEAD_BYTES +
                            ((outputDtype_ != Mc2Kernel::ENGRAM_DT_FLOAT) ? 2U * chunkFp32Stride : 0U);
    }
}

// 64 位安全向上对齐: Ceil 模板按 (T a, T b) 推导, 大尺寸乘积(如 totalRecv*hiddenBytes 可达 2^32)
// 与 uint32 的 UB_ALIGN 混用时 T 退化为 uint32, 乘积被截断为 0, 导致 recvGrad 区段大小算成 0、
// 后续区段整体塌缩进 a2a 接收落盘范围(踩踏 companion/计数区) —— 大流量用例数值错乱与
// 内核野地址崩溃的根因。布局计算一律走本 64 位版本。
__aicore__ inline static uint64_t AlignUpU64(uint64_t bytes, uint64_t align)
{
    return (bytes + align - 1U) / align * align;
}

// Match the six aligned regions in the host CalcRadixSortSegsBytes.
__aicore__ inline static uint64_t GradRadixWorkspaceBytes(uint64_t tiles, uint64_t tileElements, uint64_t rows)
{
    constexpr uint64_t countBytes = SORT_RADIX_BIN_NUM * SORT_RADIX_ROUNDS * SORT_RADIX_COUNT_BYTES;
    const uint64_t globalCounts = AlignUpU64(countBytes, UB_ALIGN);
    const uint64_t tileCounts = AlignUpU64(tiles * countBytes, UB_ALIGN);
    const uint64_t keys = AlignUpU64(rows * SORT_RADIX_COUNT_BYTES, UB_ALIGN);
    const uint64_t histograms =
        SORT_RADIX_HIST_ARRAY_NUM * AlignUpU64(tiles * SORT_RADIX_BIN_NUM * SORT_RADIX_HIST_ELEM_BYTES, UB_ALIGN);
    const uint64_t digits = AlignUpU64(tiles * tileElements, UB_ALIGN);
    const uint64_t indices = keys;
    return globalCounts + tileCounts + keys + histograms + digits + indices;
}

// gradSorted | recvGrad | stageSync | stageAccum | 位移和计数 | 可选排序键 | SortLib 工作区
__aicore__ inline void EngramFetchGradArch35::CalcWorkSpaceOffset(const EngramFetchGradTilingData* tilingData)
{
    uint64_t workSpaceOffset = 0;
    gradSortedGM_ = workspaceGM_ + workSpaceOffset;
    workSpaceOffset += AlignUpU64(static_cast<uint64_t>(numTokens_) * hiddenBytes_, UB_ALIGN);
    recvGradGM_ = workspaceGM_ + workSpaceOffset;
    // 多阶段-capable 配置(chunkRows>0)为双缓冲落地环：块 k 落在半区 k&1，两半区连续；单阶段运行期整块使用
    workSpaceOffset += AlignUpU64(
        static_cast<uint64_t>(stageRows_) * ((chunkRows_ > 0) ? Mc2Kernel::STAGE_BUF_NUM : 1U) * hiddenBytes_,
        UB_ALIGN);
    // 多阶段辅助区段：单阶段(chunkRows==0)时与 host 一致，全部为 0 字节，workspace 与旧版完全相同
    stageSyncGM_ = workspaceGM_ + workSpaceOffset;
    workSpaceOffset += (chunkRows_ > 0) ? STAGE_SYNC_BYTES : 0U;
    // 非 fp32 输出多阶段：跨块 unique 的 fp32 部分和表 stageAccumRows_ 行 × hiddenDim fp32(与 host 一致)
    stageAccumGM_ = workspaceGM_ + workSpaceOffset;
    workSpaceOffset +=
        (chunkRows_ > 0) ?
            AlignUpU64(static_cast<uint64_t>(stageAccumRows_) * static_cast<uint64_t>(hiddenDim_) * sizeof(float),
                       UB_ALIGN) :
            0U;
    sdisplsGM_ = workspaceGM_ + workSpaceOffset;
    workSpaceOffset += numRanks_ * UB_ALIGN;
    rdisplsGM_ = workspaceGM_ + workSpaceOffset;
    workSpaceOffset += numRanks_ * UB_ALIGN;
    counterScratchGM_ = workspaceGM_ + workSpaceOffset;
    workSpaceOffset += static_cast<uint64_t>(aivNumTiling_) * UB_ALIGN;
    flagScratchGM_ = workspaceGM_ + workSpaceOffset;
    workSpaceOffset += UB_ALIGN;
    segCountGM_ = workspaceGM_ + workSpaceOffset;
    workSpaceOffset += AlignUpU64(static_cast<uint64_t>(totalBlocks_) * sizeof(int32_t), UB_ALIGN);
    coreStartGM_ = workspaceGM_ + workSpaceOffset;
    workSpaceOffset += AlignUpU64(static_cast<uint64_t>(totalBlocks_) * sizeof(int32_t), UB_ALIGN);

    uint32_t maxSortCount = static_cast<uint32_t>(totalRecv_);
    uint64_t sortCompanionSize = AlignUpU64(static_cast<uint64_t>(maxSortCount) * sizeof(int32_t), UB_ALIGN);
    if (dedup_) {
        const auto layout = GetEngramRunLayout(numTokens_, numRanks_, totalRecv_);
        runStartsGM_ = permGM_ + layout.starts * sizeof(int32_t);
        runTotalsGM_ = permGM_ + layout.totals * sizeof(int32_t);
        sendCountsGM_ = permGM_ + layout.send * sizeof(int32_t);
        recvCountsGM_ = permGM_ + layout.recv * sizeof(int32_t);
        numRecvGM_ = runTotalsGM_ + sizeof(int32_t);
        sourceEntriesGM_ = permGM_ + layout.entries * sizeof(int32_t);
        recvLocalEntryGM_ = workspaceGM_ + workSpaceOffset;
        workSpaceOffset += sortCompanionSize;
    } else {
        sourceEntriesGM_ = recvLocalEntryGM_;
    }
    sortCompanionGM_ = workspaceGM_ + workSpaceOffset;
    workSpaceOffset += sortCompanionSize;
    sortWorkspaceGm_ = workspaceGM_ + workSpaceOffset;
    softBarrierPageInts_ = totalBlocks_ * STATE_OFFSET / sizeof(int32_t);
    sortBarrierGM_ =
        sortWorkspaceGm_ + GradRadixWorkspaceBytes(tilingData->sortTileCount, sortNumTileData_, totalRecv_);
}

// temp临时存储区，反复用于独立不同阶段
__aicore__ inline uint32_t EngramFetchGradArch35::CalcTempBufferBytes(uint32_t statusBufSize)
{
    uint32_t tempBufSize = statusBufSize;
    uint32_t entryBatchBytes = ENTRY_BATCH_CAP * sizeof(int32_t);
    if (tempBufSize < entryBatchBytes) {
        tempBufSize = entryBatchBytes;
    }
    uint32_t coreArrayBytes = Ceil(Ceil(static_cast<uint64_t>(totalBlocks_) * sizeof(int32_t), UB_ALIGN) +
                                       static_cast<uint64_t>(totalBlocks_) * sizeof(int32_t),
                                   UB_ALIGN) *
                              UB_ALIGN;
    if (tempBufSize < coreArrayBytes) {
        tempBufSize = coreArrayBytes;
    }
    uint32_t displsBatchBytes = 2U * numRanks_ * UB_ALIGN;
    if (tempBufSize < displsBatchBytes) {
        tempBufSize = displsBatchBytes;
    }
    return tempBufSize;
}

// 全行模式的 cast/accum/entry 尾部字节覆盖推导(chunk 模式已在 LoadTilingData 算好)
__aicore__ inline void EngramFetchGradArch35::CalcFullRowBufferBytes()
{
    uint32_t maxByPong = MaxGradRowsPerPing(static_cast<uint32_t>(hiddenBytes_), gradSubBatch_);
    if (chunkElems_ == 0U) {
        if (inputDtype_ != Mc2Kernel::ENGRAM_DT_FLOAT) {
            if (inputDtype_ == outputDtype_) {
                // list路径(ProcessDirectSubBatchLoopV2)整tile一次性cast的fp32暂存:
                // tile行数与gradBuf 4份半缓冲一致(kBufBytes=GRAD_PING_BYTES/2, bufRows=kBufBytes/inRowStride),
                // 行内无padding时dup累加可省掉逐行cast(实测scatterCast为最大分段)
                uint32_t listTileRows =
                    Mc2Kernel::GRAD_PING_BYTES / 2U / AlignRowStride(static_cast<uint32_t>(hiddenBytes_));
                if (listTileRows < 1U) {
                    listTileRows = 1U;
                }
                castBufBytes_ =
                    Ceil(static_cast<uint64_t>(hiddenDim_) * sizeof(float) * listTileRows, Mc2Kernel::UB_ALIGN) *
                    Mc2Kernel::UB_ALIGN;
            } else {
                castBufBytes_ = CastBufBytes(hiddenDim_, maxByPong);
            }
        } else {
            castBufBytes_ = 0U;
        }
        accumBufBytes_ = AccumBufBytes(hiddenDim_);
        uniqueEntryBytes_ = UniqueEntryBytes(hiddenDim_, outputDtype_);
    }
}

// scatter 阶段峰值容量断言(防 UB 溢出)
__aicore__ inline void EngramFetchGradArch35::AssertScatterBufferCapacity()
{
    // 交换缓冲在Reset后已释放，此处只校验RunScatterStage重新分配的缓冲。
    const uint32_t castBytes = castBufBytes_ > 0U ? castBufBytes_ : Mc2Kernel::UB_ALIGN;
    const uint64_t scatterPeak = static_cast<uint64_t>(statusBufBytes_) + tempBufBytes_ + indicesBufBytes_ +
                                 uniqueEntryBytes_ + Mc2Kernel::GRAD_BUF_BYTES + castBytes + accumBufBytes_;
    ascendc_assert(scatterPeak <= ubSize_, "scatter stage buffers overflow: need=%llu, ubSize=%llu",
                   static_cast<unsigned long long>(scatterPeak), static_cast<unsigned long long>(ubSize_));
}

__aicore__ inline void EngramFetchGradArch35::InitBuffers()
{
    const auto plan = PlanGradExchangeUb(numRanks_, totalBlocks_, hiddenBytes_, useSharedJetty_, dedup_);
    statusBufBytes_ = plan.statusBytes;
    tempBufBytes_ = CalcTempBufferBytes(statusBufBytes_);
    indicesBufBytes_ = plan.indicesBytes;
    indicesBufElements_ = indicesBufBytes_ / sizeof(int32_t);
    unsortBatch_ = plan.unsortBatch;
    if (plan.requiredBytes > ubSize_) {
        AscendC::printf("Engram grad exchange UB overflow: need=%llu, ubSize=%llu\n",
                        static_cast<unsigned long long>(plan.requiredBytes), static_cast<unsigned long long>(ubSize_));
        AscendC::Trap();
        return;
    }
    tpipe_->InitBuffer(hcommBuf_, HCOMM_INIT_SIZE);
    LocalTensor<uint8_t> hcommTensor = hcommBuf_.Get<uint8_t>();
    int32_t hcommRet = hcomm_.Init(hcommTensor, HCOMM_INIT_SIZE);
    ENGRAM_COMM_CHECK(hcommRet == AscendC::HCOMM_SUCCESS, "Engram grad Hcomm Init failed: ret=%d, rank=%u, aiv=%u\n",
                      hcommRet, rankId_, aivId_);

    tpipe_->InitBuffer(statusBuf_, statusBufBytes_);
    tpipe_->InitBuffer(tempBuf_, plan.tempBytes);
    if (plan.runBytes != 0U) {
        tpipe_->InitBuffer(runStartsBuf_, plan.runBytes);
    }
    tpipe_->InitBuffer(indicesBuf_, indicesBufBytes_);

    CalcFullRowBufferBytes();

    AssertScatterBufferCapacity();

    // 判重组表(entryBuf) + grad 加载乒乓(gradBuf)
    tpipe_->InitBuffer(entryBuf_, Mc2Kernel::ENTRY_BUF_BYTES);
    tpipe_->InitBuffer(gradBuf_, Mc2Kernel::GRAD_BUF_BYTES);
}

// allToAllv 模块的参数装配 + 绑定传输层
// (pipelinesPerRank/布局/角色在 Process 的 InitJobs 注入; 本地段拷贝乒乓复用 entryBuf/gradBuf,
//  与 UnsortGrad 相位不重叠)
__aicore__ inline void EngramFetchGradArch35::SetAllToAllvConfig()
{
    Mc2Kernel::AllToAllvConfig config;
    config.rankId = rankId_;
    config.rankSize = numRanks_;
    config.channelsPerRank = channelsPerRank_;
    config.winSize = winSize_;
    config.numSlots = NUM_SLOTS;
    config.rowBytes = static_cast<uint64_t>(hiddenBytes_);
    // 窗口头 [0, 2*nr*32B) 为跨kernel协议保留区: [0, nr*32) = 本算子跨rank屏障槽(本算子专用),
    // [nr*32, 2*nr*32) = forward 的 count-flag 区 —— 两者原本都挤在偏移0, 组合跑下
    // rank 间偏斜使 fwd/bwd 在别的 rank 窗口上并发写同一片字节, 互擦导致 forward
    // GatherRecvCounts 60s 超时(ne7239680_h256 偶发卡死根因), 分区后互不再踩。
    static_assert(STATE_OFFSET == EngramWindow::COUNTER_BYTES, "Gradient barrier stride must match the window reserve");
    config.headReserveBytes = EngramWindow::ReservedBytes(numRanks_);
    config.srcGM = gradSortedGM_;
    config.dstGM = recvGradGM_;
    config.sendCountsGM = sendCountsGM_;
    config.recvCountsGM = recvCountsGM_;
    config.sdisplsGM = sdisplsGM_;
    config.rdisplsGM = rdisplsGM_;
    config.creditScratchGM = counterScratchGM_;
    allToAllv_.Init(config, ctxPtr_, hcomm_, statusBuf_.Get<int32_t>(), entryBuf_.Get<uint8_t>(),
                    gradBuf_.Get<uint8_t>(), tpipe_, useSharedJetty_ ? &sharedJetty_ : nullptr);
}

__aicore__ inline void EngramFetchGradArch35::Init(GM_ADDR commContext, GM_ADDR gradFetched, GM_ADDR perm,
                                                   GM_ADDR sendCounts, GM_ADDR recvCounts, GM_ADDR recvLocalEntry,
                                                   GM_ADDR numRecv, GM_ADDR gradUniqueOut, GM_ADDR uniqueLocalEntryOut,
                                                   GM_ADDR numUniqueOut, GM_ADDR workspaceGM, TPipe* pipe,
                                                   const EngramFetchGradTilingData* tilingData)
{
    tpipe_ = pipe;
    // 输入
    gradFetchedGM_ = gradFetched;
    permGM_ = perm;
    sendCountsGM_ = sendCounts;
    recvCountsGM_ = recvCounts;
    recvLocalEntryGM_ = recvLocalEntry;
    numRecvGM_ = numRecv;
    gradUniqueOutGM_ = gradUniqueOut;

    // 输出
    uniqueLocalEntryOutGM_ = uniqueLocalEntryOut;
    numUniqueOutGM_ = numUniqueOut;

    workspaceGM_ = workspaceGM;
    aivId_ = GetBlockIdx();
    totalBlocks_ = GetBlockNum();

    ctxPtr_ = (__gm__ EngramCommContext*)commContext;
    rankId_ = ctxPtr_->rankId;
    numRanks_ = ctxPtr_->rankSize;
    // 必须一致性校验，否则 workspace 的 displs 区按 Host rankSize 规划而 Kernel 按 numRanks_ 写入会越界
    CheckEngramRanks(rankId_, numRanks_, tilingData->rankSize, Mc2Kernel::MAX_QP_SIZE);
    const uint32_t channels = ctxPtr_->channelsPerRank;
    useSharedJetty_ = (channels & ENGRAM_TRAIN_SHARED_JETTY_FLAG) != 0U;
    const uint32_t channelCount = channels & ~ENGRAM_TRAIN_SHARED_JETTY_FLAG;
    channelsPerRank_ = channelCount == 0U ? 1U : channelCount;

    // 加载tilingdata及相关参数设置
    LoadTilingData(tilingData);

#if defined(ASCENDC_OOM) && ASCENDC_OOM == 1
    RegisterEngramWindows(ctxPtr_->commBuffer, rankId_, numRanks_, winSize_);
#endif
    // pingpong同步id获取
    eventMte2ToMte3_[0] = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_MTE3));
    eventMte2ToMte3_[1] = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_MTE3));
    eventMte3ToMte2_[0] = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
    eventMte3ToMte2_[1] = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));

    // workspace划分计算
    ascendc_assert(totalBlocks_ <= aivNumTiling_, "AIV count exceeds workspace capacity: actual=%u, tiling=%u",
                   totalBlocks_, aivNumTiling_);
    CalcWorkSpaceOffset(tilingData);

    // UB缓冲池分配
    InitBuffers();

    uniqueScatter_.Init(aivId_, totalBlocks_, rankId_, numRanks_, numEntriesPerRank_, hiddenDim_, hiddenBytes_,
                        inputDtype_, outputDtype_, tpipe_, entryBuf_, gradBuf_, indicesBuf_, tempBuf_, statusBuf_,
                        castFp32Buf_, accumBuf_);
    uniqueScatter_.SetChunkElems(chunkElems_);

    // allToAllv 模块需要的 params 装配与初始化
    SetAllToAllvConfig();
}

template <bool Reduce>
__aicore__ inline uint32_t EngramFetchGradArch35::LoadGradChunk(int64_t pos, int64_t end, LocalTensor<uint8_t>& buf,
                                                                int32_t bufIdx, LocalTensor<int32_t>& idxUb,
                                                                uint32_t tokensPerBuf)
{
    uint32_t n = 0;
    if (end > pos) {
        n = static_cast<uint32_t>(end - pos);
        if (n > tokensPerBuf) {
            n = tokensPerBuf;
        }
    }
    if (n == 0) {
        return 0;
    }

    GlobalTensor<int32_t> permGM;
    permGM.SetGlobalBuffer((__gm__ int32_t*)permGM_);
    DataCopyExtParams cpParams{1U, static_cast<uint32_t>(n) * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
    DataCopyPadExtParams<int32_t> cpPad{false, 0, 0, 0};
    DataCopyPad(idxUb, permGM[static_cast<uint32_t>(pos)], cpParams, cpPad);
    EngramFetchGradSyncFunc<HardEvent::MTE2_S>();

    GlobalTensor<uint8_t> srcGm;
    srcGm.SetGlobalBuffer((__gm__ uint8_t*)gradFetchedGM_);
    DataCopyPadExtParams<uint8_t> gPad{false, 0, 0, 0};
    // In promoted mode gradFetched still contains 16-bit rows; hiddenBytes_
    // is the FP32 exchange stride. The legacy unsort always uses its own stride.
    const uint32_t hb32 = static_cast<uint32_t>(hiddenBytes_) / ((Reduce && promote_) ? 2U : 1U);
    LocalTensor<int64_t> offUb = tempBuf_.Get<int64_t>();
    AscendC::Cast<int64_t, int32_t>(offUb, idxUb, AscendC::RoundMode::CAST_NONE, static_cast<int32_t>(n));
    AscendC::Muls<int64_t>(offUb, offUb, static_cast<int64_t>(hb32), static_cast<int32_t>(n));
    EngramFetchGradSyncFunc<HardEvent::V_S>();
    uint32_t j = 0U;
    DataCopyExtParams one{1U, hb32, 0U, 0U, 0U};
    for (; j + 1U < n; j += 2U) {
        int64_t first = offUb.GetValue(j);
        int64_t second = offUb.GetValue(j + 1U);
        int64_t gap = second - first - hb32;
        uint64_t dst = static_cast<uint64_t>(j) * hb32;
        if (gap >= 0 && gap <= UINT32_MAX) {
            DataCopyExtParams two{2U, hb32, static_cast<uint32_t>(gap), 0U, 0U};
            DataCopyPad(buf[dst], srcGm[first], two, gPad);
        } else {
            DataCopyPad(buf[dst], srcGm[first], one, gPad);
            DataCopyPad(buf[dst + hb32], srcGm[second], one, gPad);
        }
    }
    if (j < n) {
        DataCopyPad(buf[static_cast<uint64_t>(j) * hb32], srcGm[offUb.GetValue(j)], one, gPad);
    }
    if constexpr (Reduce) {
        EngramFetchGradSyncFunc<HardEvent::MTE2_V>();
    } else {
        AscendC::SetFlag<HardEvent::MTE2_MTE3>(eventMte2ToMte3_[bufIdx]);
    }
    return n;
}

__aicore__ inline void EngramFetchGradArch35::StoreGradChunk(int64_t base, uint32_t count, LocalTensor<uint8_t>& buf,
                                                             int32_t bufIdx)
{
    AscendC::WaitFlag<HardEvent::MTE2_MTE3>(eventMte2ToMte3_[bufIdx]);
    StoreGradRows(base, count, buf);
    AscendC::SetFlag<HardEvent::MTE3_MTE2>(eventMte3ToMte2_[bufIdx]);
}

__aicore__ inline void EngramFetchGradArch35::StoreGradRows(int64_t base, uint32_t count, LocalTensor<uint8_t> buf)
{
    if (directPayload_ && selfRows_ > 0U && base < selfSendStart_ + selfRows_ && base + count > selfSendStart_) {
        StoreSelfLanes(base, count, buf);
        return;
    }

    GlobalTensor<uint8_t> dstGm;
    dstGm.SetGlobalBuffer((__gm__ uint8_t*)gradSortedGM_);
    uint64_t dstOff = static_cast<uint64_t>(base) * static_cast<uint64_t>(hiddenBytes_);
    uint64_t totalBytes = static_cast<uint64_t>(count) * static_cast<uint64_t>(hiddenBytes_);
    uint64_t srcOff = 0;
    while (totalBytes > 0) {
        uint32_t chunkBytes = (totalBytes > MAX_BLOCK_BYTES) ? MAX_BLOCK_BYTES : static_cast<uint32_t>(totalBytes);
        DataCopyExtParams sParams{1U, chunkBytes, 0U, 0U, 0U};
        DataCopyPad(dstGm[dstOff + srcOff], buf[srcOff], sParams);
        srcOff += chunkBytes;
        totalBytes -= chunkBytes;
    }
}

// 乒乓双缓冲落盘: 按 curBuf 侧选择 buf0/buf1 写 gradSorted, 并记录该路已落盘标记(循环内与收尾共用)
__aicore__ inline void EngramFetchGradArch35::StoreGradPingPong(LocalTensor<uint8_t>& buf0, LocalTensor<uint8_t>& buf1,
                                                                int32_t curBuf, int64_t base0, uint32_t n0,
                                                                bool& stored0, bool& stored1)
{
    if (curBuf == 0) {
        StoreGradChunk(base0, n0, buf0, curBuf);
        stored0 = true;
    } else {
        StoreGradChunk(base0, n0, buf1, curBuf);
        stored1 = true;
    }
}

// 非对齐/超 tile 路径: perm 分批加载, 连续 perm 段(run)合并为一次 LocalCopy
__aicore__ inline void EngramFetchGradArch35::UnsortGradUnaligned(GlobalTensor<int32_t>& permGM, int64_t start,
                                                                  int64_t end)
{
    LocalTensor<int32_t> idxUb = indicesBuf_.Get<int32_t>();
    int64_t pos = start;
    while (pos < end) {
        uint32_t batch = static_cast<uint32_t>(end - pos);
        if (batch > indicesBufElements_) {
            batch = indicesBufElements_;
        }
        DataCopyExtParams cpParams{1U, batch * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
        DataCopyPadExtParams<int32_t> cpPad{false, 0, 0, 0};
        DataCopyPad(idxUb, permGM[static_cast<uint32_t>(pos)], cpParams, cpPad);
        EngramFetchGradSyncFunc<HardEvent::MTE2_S>();

        uint32_t j = 0;
        while (j < batch) {
            int32_t runStartIdx = idxUb.GetValue(j);
            uint32_t runLen = 1;
            while (j + runLen < batch) {
                int32_t nextIdx = idxUb.GetValue(j + runLen);
                if (nextIdx == runStartIdx + static_cast<int32_t>(runLen)) {
                    runLen++;
                } else {
                    break;
                }
            }

            GM_ADDR src = gradFetchedGM_ + static_cast<uint64_t>(runStartIdx) * static_cast<uint64_t>(hiddenBytes_);
            GM_ADDR dst = gradSortedGM_ + static_cast<uint64_t>(pos + j) * static_cast<uint64_t>(hiddenBytes_);
            allToAllv_.LocalCopy(dst, src, static_cast<uint64_t>(runLen) * static_cast<uint64_t>(hiddenBytes_));

            j += runLen;
        }
        pos += batch;
    }
}

// 对齐且不超 tile 路径: LoadGradChunk 预取下一批与 StoreGradChunk 落当前批乒乓并行
__aicore__ inline void EngramFetchGradArch35::UnsortGradAligned(int64_t start, int64_t end)
{
    const uint32_t tokensPerBuf = unsortBatch_;

    LocalTensor<uint8_t> buf0 = entryBuf_.Get<uint8_t>();
    LocalTensor<uint8_t> buf1 = gradBuf_.Get<uint8_t>();
    LocalTensor<int32_t> idxUb = indicesBuf_.Get<int32_t>();

    int32_t curBuf = 0;
    int64_t pos = start;
    int64_t base0 = start;
    uint32_t n0 = LoadGradChunk(pos, end, buf0, curBuf, idxUb, tokensPerBuf);
    pos += n0;
    bool stored0 = false;
    bool stored1 = false;

    while (pos < end) {
        int32_t nxtBuf = 1 - curBuf;
        if (stored0 && nxtBuf == 0) {
            AscendC::WaitFlag<HardEvent::MTE3_MTE2>(eventMte3ToMte2_[0]);
        }
        if (stored1 && nxtBuf == 1) {
            AscendC::WaitFlag<HardEvent::MTE3_MTE2>(eventMte3ToMte2_[1]);
        }
        uint32_t n1 = (nxtBuf == 0) ? LoadGradChunk(pos, end, buf0, nxtBuf, idxUb, tokensPerBuf) :
                                      LoadGradChunk(pos, end, buf1, nxtBuf, idxUb, tokensPerBuf);
        pos += n1;

        StoreGradPingPong(buf0, buf1, curBuf, base0, n0, stored0, stored1);
        base0 += n0;
        curBuf = nxtBuf;
        n0 = n1;
    }

    StoreGradPingPong(buf0, buf1, curBuf, base0, n0, stored0, stored1);

    if (stored0) {
        AscendC::WaitFlag<HardEvent::MTE3_MTE2>(eventMte3ToMte2_[0]);
    }
    if (stored1) {
        AscendC::WaitFlag<HardEvent::MTE3_MTE2>(eventMte3ToMte2_[1]);
    }
}

// For 16-bit gradients gradBuf stages the original rows and entryBuf holds
// FP32 rows. In particular, a refill never overwrites the running FP32 sum.
__aicore__ inline uint32_t EngramFetchGradArch35::LoadRunRows(int64_t pos, int64_t end, LocalTensor<uint8_t>& buf,
                                                              uint32_t capacity)
{
    auto indices = indicesBuf_.Get<int32_t>();
    if (!promote_) {
        return LoadGradChunk<true>(pos, end, buf, 0, indices, capacity);
    }
    auto raw = gradBuf_.Get<uint8_t>();
    const uint32_t n = LoadGradChunk<true>(pos, end, raw, 0, indices, capacity);
    const uint32_t elems = n * static_cast<uint32_t>(hiddenDim_);
    auto values = buf.ReinterpretCast<float>();
    if (outputDtype_ == Mc2Kernel::ENGRAM_DT_BFLOAT16) {
        AscendC::Cast(values, raw.ReinterpretCast<bfloat16_t>(), AscendC::RoundMode::CAST_NONE, elems);
    } else {
        AscendC::Cast(values, raw.ReinterpretCast<half>(), AscendC::RoundMode::CAST_NONE, elems);
    }
    PipeBarrier<PIPE_V>();
    EngramFetchGradSyncFunc<HardEvent::V_MTE2>();
    return n;
}

// A tile contains complete consecutive runs. Only a single oversized run can span
// loads. Keep its accumulator in row zero and refill the rest of the same buffer.
__aicore__ inline void EngramFetchGradArch35::ReduceGradTile(int64_t base, uint32_t begin, uint32_t stop,
                                                             LocalTensor<uint8_t>& buf, uint32_t capacity)
{
    auto starts = runStartsBuf_.Get<int32_t>();
    const int64_t pos = starts.GetValue(begin);
    const int64_t end = starts.GetValue(stop);
    const uint32_t width = static_cast<uint32_t>(hiddenDim_);
    auto values = buf.ReinterpretCast<float>();
    uint32_t loaded = LoadRunRows(pos, end, buf, capacity);
    uint32_t first = 0;
    for (uint32_t i = begin; i < stop; ++i) {
        uint32_t limit = static_cast<uint32_t>(starts.GetValue(i + 1U) - pos);
        limit = limit < loaded ? limit : loaded;
        for (uint32_t j = first + 1U; j < limit; ++j) {
            PipeBarrier<PIPE_V>();
            AscendC::Add<float>(values[first * width], values[first * width], values[j * width], width);
        }
        first = limit;
    }
    if (pos + loaded < end) {
        auto tail = buf[static_cast<uint32_t>(hiddenBytes_)];
        for (int64_t next = pos + loaded; next < end;) {
            EngramFetchGradSyncFunc<HardEvent::V_MTE2>();
            uint32_t n = LoadRunRows(next, end, tail, capacity - 1U);
            for (uint32_t j = 1; j <= n; ++j) {
                PipeBarrier<PIPE_V>();
                AscendC::Add<float>(values, values, values[j * width], width);
            }
            next += n;
        }
    }
    EngramFetchGradSyncFunc<HardEvent::V_MTE3>();

    // Consecutive run heads are already contiguous in UB. Split the store only
    // where a duplicate leaves a hole, without moving singleton rows in UB.
    uint32_t from = begin;
    int64_t head = pos;
    for (uint32_t i = begin + 1U; i <= stop; ++i) {
        const int64_t next = starts.GetValue(i);
        if (i == stop || next - head != i - from) {
            uint32_t row = static_cast<uint32_t>(head - pos);
            StoreGradRows(base + from, i - from, buf[row * static_cast<uint32_t>(hiddenBytes_)]);
            from = i;
            head = next;
        }
    }
}

// Adjacent cores agree on the cut. Round short runs to the nearest endpoint
// (ties go left), but keep the exact row cut inside an oversized run.
__aicore__ inline EngramFetchGradArch35::RunCut EngramFetchGradArch35::FindRunCut(LocalTensor<int32_t> starts,
                                                                                  int64_t target, int64_t maxRun)
{
    if (target >= numTokens_) {
        return {requestRows_, numTokens_, numTokens_};
    }
    int64_t left = 0;
    int64_t right = requestRows_;
    while (left < right) {
        const int64_t mid = left + (right - left) / 2;
        if (starts.GetValue(mid) < target) {
            left = mid + 1;
        } else {
            right = mid;
        }
    }
    // The start offsets omit the final sentinel N.
    const int64_t next = left == requestRows_ ? numTokens_ : starts.GetValue(left);
    if (next == target) {
        return {left, next, next};
    }
    const int64_t prev = left == 0 ? -1 : starts.GetValue(left - 1);
    if (prev < 0 || prev >= target || next <= target || next > numTokens_) {
        AscendC::Trap();
        return {};
    }
    if (next - prev > maxRun) {
        return {left - 1, prev, next};
    }
    if (target - prev <= next - target) {
        return {left - 1, prev, prev};
    }
    return {left, next, next};
}

__aicore__ inline void EngramFetchGradArch35::ReduceGradPart(int64_t run, int64_t start, int64_t end, uint32_t capacity)
{
    auto starts = runStartsBuf_.Get<int32_t>();
    starts.SetValue(0, static_cast<int32_t>(start));
    starts.SetValue(1, static_cast<int32_t>(end));
    auto buf = entryBuf_.Get<uint8_t>();
    // Both run and core increase monotonically. Their sum gives distinct slots
    // even when one core contributes to two runs. Only [0, U) is sent to peers.
    ReduceGradTile(requestRows_ + run + aivId_, 0U, 1U, buf, capacity);
    if (promote_) {
        EngramFetchGradSyncFunc<HardEvent::MTE3_V>();
    }
    EngramFetchGradSyncFunc<HardEvent::MTE3_MTE2>();
}

__aicore__ inline void EngramFetchGradArch35::MergeGradParts(int64_t run, int64_t firstCore)
{
    const uint32_t width = static_cast<uint32_t>(hiddenDim_);
    const uint32_t count = static_cast<uint32_t>(aivId_ - firstCore + 1);
    GlobalTensor<float> partials;
    partials.SetGlobalBuffer((__gm__ float*)gradSortedGM_);
    auto values = entryBuf_.Get<float>();
    // A hot run can span more cores than there are rows in one UB tile.
    // Keep the accumulator in row zero and refill the rest in core order.
    const uint32_t capacity = Mc2Kernel::TILE_BYTES / static_cast<uint32_t>(hiddenBytes_);
    for (uint32_t done = 0; done < count;) {
        const uint32_t offset = done == 0U ? 0U : 1U;
        const uint32_t n = count - done < capacity - offset ? count - done : capacity - offset;
        if (done != 0U) {
            EngramFetchGradSyncFunc<HardEvent::V_MTE2>();
        }
        DataCopyExtParams cp{1U, n * width * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        DataCopyPad(values[offset * width], partials[(requestRows_ + run + firstCore + done) * width], cp, pad);
        EngramFetchGradSyncFunc<HardEvent::MTE2_V>();
        for (uint32_t j = 1; j < n + offset; ++j) {
            PipeBarrier<PIPE_V>();
            AscendC::Add<float>(values, values, values[j * width], width);
        }
        done += n;
    }
    EngramFetchGradSyncFunc<HardEvent::V_MTE3>();
    StoreGradRows(run, 1U, entryBuf_.Get<uint8_t>());
    EngramFetchGradSyncFunc<HardEvent::MTE3_S>();
}

__aicore__ inline void EngramFetchGradArch35::ReduceRequestGrad()
{
    const uint32_t capacity = unsortBatch_;
    if (capacity < 2U) {
        AscendC::Trap();
        return;
    }
    const int64_t perCore = (requestRows_ + totalBlocks_ - 1) / totalBlocks_;
    int64_t lo = aivId_ * perCore;
    int64_t hi = lo + perCore < requestRows_ ? lo + perCore : requestRows_;
    GlobalTensor<int32_t> offsets;
    offsets.SetGlobalBuffer((__gm__ int32_t*)runStartsGM_);
    // Stage the prefix only for high duplication. All cores on a rank use the
    // same predicate, including those with no work at the trailing edge.
    const int64_t rows = (numTokens_ + totalBlocks_ - 1) / totalBlocks_;
    // Split only when all partials fit in the unused tail of gradSorted.
    const bool split = totalBlocks_ > 1U && rows >= capacity && 2 * requestRows_ + totalBlocks_ <= numTokens_;
    if ((!split && requestRows_ <= totalBlocks_) || requestRows_ > numTokens_ / capacity ||
        requestRows_ > static_cast<int64_t>(Mc2Kernel::ENTRY_BUF_BYTES / sizeof(int32_t))) {
        ReduceWholeRuns(lo, hi, capacity, offsets);
        return;
    }
    const int64_t begin = split ? rows * aivId_ : numTokens_ * aivId_ / totalBlocks_;
    const int64_t end = split ? begin + rows : numTokens_ * (aivId_ + 1U) / totalBlocks_;
    // Keep the prefix in tempBuf when it fits with the implicit N sentinel.
    // entryBuf is reused for gradient rows immediately after the cut search.
    const bool cached = requestRows_ < static_cast<int64_t>(ENTRY_BATCH_CAP);
    auto cuts = cached ? runStartsBuf_.Get<int32_t>() : entryBuf_.Get<int32_t>();
    if (begin < numTokens_) {
        const uint32_t bytes = static_cast<uint32_t>(requestRows_) * sizeof(int32_t);
        DataCopyExtParams copy{1U, bytes, 0U, 0U, 0U};
        DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
        DataCopyPad(cuts, offsets, copy, pad);
        EngramFetchGradSyncFunc<HardEvent::MTE2_S>();
    }
    // FindRunCut returns the sentinel without reading cuts for idle tail cores.
    const RunCut left = FindRunCut(cuts, begin, split ? rows : numTokens_);
    const RunCut right = FindRunCut(cuts, end, split ? rows : numTokens_);
    EngramFetchGradSyncFunc<HardEvent::S_MTE2>();

    const bool continuation = left.start != left.end;
    lo = left.run + (continuation ? 1 : 0);
    ReduceWholeRuns(lo, right.run, capacity, offsets, cached);
    if (!split) {
        return;
    }
    if (continuation) {
        ReduceGradPart(left.run, begin, end < left.end ? end : left.end, capacity);
    }
    // If both cuts fall in the same run, the continuation already covered it.
    if (right.start != right.end && right.run >= lo) {
        ReduceGradPart(right.run, right.start, end, capacity);
    }
    SyncAll<true>();
    // Only the last contributor writes the final row, in ascending core order.
    if (continuation && left.end <= end) {
        MergeGradParts(left.run, left.start / rows);
    }
}

__aicore__ inline void EngramFetchGradArch35::ReduceWholeRuns(int64_t lo, int64_t hi, uint32_t capacity,
                                                              GlobalTensor<int32_t> offsets, bool cached)
{
    auto starts = runStartsBuf_.Get<int32_t>();
    auto indices = indicesBuf_.Get<int32_t>();
    int32_t slot = 0;
    bool pending[2] = {false, false};
    // Cached starts use global run indices. Streamed batches use indices relative to base.
    if (lo >= hi) {
        return;
    }
    for (int64_t base = cached ? 0 : lo; base < hi;) {
        const uint32_t count =
            (cached || (hi - base < ENTRY_BATCH_CAP)) ? static_cast<uint32_t>(hi - base) : ENTRY_BATCH_CAP - 1U;
        const bool last = base + count == requestRows_;
        if (!cached) {
            const uint32_t words = last ? count : count + 1U;
            DataCopyExtParams cp{1U, words * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
            DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
            DataCopyPad(starts, offsets[base], cp, pad);
            EngramFetchGradSyncFunc<HardEvent::MTE2_S>();
        }
        if (last) {
            starts.SetValue(count, static_cast<int32_t>(numTokens_));
        }
        for (uint32_t i = cached ? static_cast<uint32_t>(lo) : 0U; i < count;) {
            const int64_t pos = starts.GetValue(i);
            int64_t end = pos;
            uint32_t next = i;
            while (next < count) {
                int64_t limit = starts.GetValue(next + 1U);
                if (pos < 0 || limit <= end || limit > numTokens_ || (base + i == 0 && pos != 0)) {
                    AscendC::Trap();
                    return;
                }
                if (next > i && limit - pos > capacity) {
                    break;
                }
                end = limit;
                ++next;
            }
            if (promote_) {
                auto buf = entryBuf_.Get<uint8_t>();
                ReduceGradTile(base, i, next, buf, capacity);
                EngramFetchGradSyncFunc<HardEvent::MTE3_V>();
                i = next;
                continue;
            }
            if (pending[slot]) {
                AscendC::WaitFlag<HardEvent::MTE3_MTE2>(eventMte3ToMte2_[slot]);
            }
            auto buf = slot == 0 ? entryBuf_.Get<uint8_t>() : gradBuf_.Get<uint8_t>();
            if (end - pos == next - i) {
                LoadGradChunk(pos, end, buf, slot, indices, capacity);
                StoreGradChunk(base + i, next - i, buf, slot);
            } else {
                ReduceGradTile(base, i, next, buf, capacity);
                AscendC::SetFlag<HardEvent::MTE3_MTE2>(eventMte3ToMte2_[slot]);
            }
            pending[slot] = true;
            slot = 1 - slot;
            i = next;
        }
        EngramFetchGradSyncFunc<HardEvent::S_MTE2>();
        base += count;
    }
    for (int32_t b = 0; b < 2; ++b) {
        if (pending[b]) {
            AscendC::WaitFlag<HardEvent::MTE3_MTE2>(eventMte3ToMte2_[b]);
        }
    }
}

__aicore__ inline void EngramFetchGradArch35::UnsortGrad()
{
    int64_t totalPerCore = (numTokens_ + static_cast<int64_t>(totalBlocks_) - 1) / static_cast<int64_t>(totalBlocks_);
    int64_t start = static_cast<int64_t>(aivId_) * totalPerCore;
    int64_t end = start + totalPerCore;
    if (end > numTokens_) {
        end = numTokens_;
    }
    if (start >= end) {
        return;
    }

    GlobalTensor<int32_t> permGM;
    permGM.SetGlobalBuffer((__gm__ int32_t*)permGM_);

    if (unsortBatch_ == 0U) {
        UnsortGradUnaligned(permGM, start, end);
        return;
    }

    UnsortGradAligned(start, end);
}

__aicore__ inline void EngramFetchGradArch35::InitFlagsAndDispls(uint32_t numRecv)
{
    if (aivId_ != 0) {
        return;
    }

    // 填充 1 到 flagScratch(32B), 为后续 CrossRankBarrierIssue 提供核0 写入本 rank 窗口标志槽的数据源
    LocalTensor<int32_t> flagLocal = statusBuf_.Get<int32_t>();
    Duplicate<int32_t>(flagLocal, 1, STATE_OFFSET / sizeof(int32_t));
    EngramFetchGradSyncFunc<HardEvent::V_MTE3>();
    GlobalTensor<int32_t> flagInit;
    flagInit.SetGlobalBuffer((__gm__ int32_t*)flagScratchGM_);
    DataCopy(flagInit, flagLocal, STATE_OFFSET / sizeof(int32_t));
    EngramFetchGradSyncFunc<HardEvent::MTE3_S>();

    // 读两份计数进 indicesBuf: recvCounts(紧排 int32，8B)在前, sendCounts(每 rank 32B 槽)在后
    // recv紧排 | 空隙 | send(32B间隔)
    LocalTensor<int32_t> countsBuf = indicesBuf_.Get<int32_t>();
    GlobalTensor<int32_t> recvCountsGM;
    recvCountsGM.SetGlobalBuffer((__gm__ int32_t*)recvCountsGM_);
    DataCopyExtParams rcParams{1U, numRanks_ * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
    DataCopyPadExtParams<int32_t> i32Pad{false, 0, 0, 0};
    DataCopyPad(countsBuf, recvCountsGM, rcParams, i32Pad);

    uint32_t sendUbIdx = numRanks_;
    GlobalTensor<int32_t> sendCountsGM;
    sendCountsGM.SetGlobalBuffer((__gm__ int32_t*)sendCountsGM_);
    DataCopyExtParams scParams{1U, numRanks_ * UB_ALIGN, 0U, 0U, 0U};
    DataCopyPad(countsBuf[sendUbIdx * SENDCOUNT_STRIDE_RATIO], sendCountsGM, scParams, i32Pad);
    EngramFetchGradSyncFunc<HardEvent::MTE2_S>();

    // 标量前缀和算 displs: 每 rank 的发送/接收起始行号, 按 32B 槽距填成 int64 表
    int64_t sAccum = 0;
    int64_t rAccum = 0;
    static_assert(2U * MAX_QP_SIZE * UB_ALIGN <= GRAD_BUF_BYTES, "Gradient buffer must fit both displ tables");
    LocalTensor<int64_t> sdisplUb = gradBuf_.Get<int64_t>();
    LocalTensor<int64_t> rdisplUb = sdisplUb[numRanks_ * (UB_ALIGN / sizeof(int64_t))];
    for (uint32_t r = 0; r < numRanks_; r++) {
        int32_t sCount = countsBuf.GetValue(sendUbIdx * SENDCOUNT_STRIDE_RATIO + r * SENDCOUNT_STRIDE_RATIO);
        int32_t rCount = countsBuf.GetValue(r);
        CheckEngramGradCounts(sCount, rCount, r == rankId_);
        sdisplUb.SetValue(r * (UB_ALIGN / sizeof(int64_t)), sAccum);
        rdisplUb.SetValue(r * (UB_ALIGN / sizeof(int64_t)), rAccum);
        sAccum += sCount;
        rAccum += rCount;
    }
    CheckEngramRowTotal(sAccum, requestRows_);
    CheckEngramRowTotal(rAccum, numRecv);
    // 两张表各一次 MTE3 落到 GM 的 displs 区, a2a 模块按槽索引读
    EngramFetchGradSyncFunc<HardEvent::S_MTE3>();
    DataCopyParams displParams = {1U, static_cast<uint16_t>(numRanks_ * UB_ALIGN), 0U, 0U};
    GlobalTensor<int64_t> sdGM;
    sdGM.SetGlobalBuffer((__gm__ int64_t*)sdisplsGM_);
    DataCopyPad(sdGM, sdisplUb, displParams);
    GlobalTensor<int64_t> rdGM;
    rdGM.SetGlobalBuffer((__gm__ int64_t*)rdisplsGM_);
    DataCopyPad(rdGM, rdisplUb, displParams);
    EngramFetchGradSyncFunc<HardEvent::MTE3_S>();

    if (multiStage_) {
        InitStageScratch(); // 握手计数区清零（多阶段直连落地）
    }
}

__aicore__ inline void EngramFetchGradArch35::InitStageScratch()
{
    ascendc_assert(numRecvCores_ <= STAGE_SYNC_MAX_RECV_JOBS, "stage sync area overflow: recvJobs=%u", numRecvCores_);
    constexpr uint32_t zeroInts = STAGE_SYNC_BYTES / sizeof(int32_t);
    LocalTensor<int32_t> zeroInt = entryBuf_.Get<int32_t>();
    Duplicate<int32_t>(zeroInt, 0, zeroInts);
    EngramFetchGradSyncFunc<HardEvent::V_MTE3>();
    GlobalTensor<int32_t> syncGM;
    syncGM.SetGlobalBuffer((__gm__ int32_t*)stageSyncGM_);
    DataCopyExtParams sp{1U, zeroInts * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
    DataCopyPad(syncGM, zeroInt, sp);
    EngramFetchGradSyncFunc<HardEvent::MTE3_S>();
}

__aicore__ inline void EngramFetchGradArch35::CrossRankBarrierIssue()
{
    if (isSender_) {
        // sender 核数可能少于 rank 数（控核场景 numSendCores_ < numRanks_）：按 numSendCores_
        // 为 stride 循环覆盖全部目的 rank，否则只有部分 rank 能收到本 rank 的 barrier flag
        for (uint32_t dstRank = aivId_; dstRank < numRanks_; dstRank += numSendCores_) {
            if (dstRank != rankId_) {
                GM_ADDR remoteFlagAddr = GetRemoteWinAddr(dstRank, 0U) + rankId_ * STATE_OFFSET; // 标志区固定窗口偏移0
                if (useSharedJetty_) {
                    sharedJetty_.InitIfNeeded(*tpipe_, hcomm_, ctxPtr_, aivId_);
                    const int32_t ret = sharedJetty_.Write(dstRank, remoteFlagAddr, flagScratchGM_, STATE_OFFSET);
                    ENGRAM_COMM_CHECK(ret == 0,
                                      "Engram grad shared barrier write failed: ret=%d, rank=%u, dstRank=%u, aiv=%u\n",
                                      ret, rankId_, dstRank, aivId_);
                } else {
                    WriteNbiChecked(GetCommHandle(dstRank, 0U), remoteFlagAddr, flagScratchGM_, STATE_OFFSET);
                }
            }
        }
        sharedJetty_.Submit();
    }
    if (aivId_ == 0) {
        GM_ADDR localWinBase = (GM_ADDR)ctxPtr_->commBuffer[rankId_];
        GM_ADDR localFlagAddr = localWinBase + rankId_ * STATE_OFFSET; // 标志区固定窗口偏移0
        LocalTensor<int32_t> flagLocal = statusBuf_.Get<int32_t>();
        Duplicate<int32_t>(flagLocal, 1, STATE_OFFSET / sizeof(int32_t));
        EngramFetchGradSyncFunc<HardEvent::V_MTE3>();
        GlobalTensor<int32_t> flagGM;
        flagGM.SetGlobalBuffer((__gm__ int32_t*)localFlagAddr);
        DataCopy(flagGM, flagLocal, STATE_OFFSET / sizeof(int32_t));
        EngramFetchGradSyncFunc<HardEvent::MTE3_S>();
    }
}

__aicore__ inline void EngramFetchGradArch35::CrossRankBarrierWait()
{
    if (useSharedJetty_) {
        sharedJetty_.Drain();
    } else if (isSender_) {
        // 与 CrossRankBarrierIssue 对称：drain 掉本核发出的全部 flag 写
        for (uint32_t dstRank = aivId_; dstRank < numRanks_; dstRank += numSendCores_) {
            if (dstRank != rankId_) {
                uint64_t handle = GetCommHandle(dstRank, 0U);
                DrainChecked(handle);
            }
        }
    }
    SyncAll<true>();

    if (isFlagCore_) {
        GM_ADDR localWinBase = (GM_ADDR)ctxPtr_->commBuffer[rankId_];
        GM_ADDR localFlagBase = localWinBase; // 标志区固定窗口偏移0
        WaitAllStatusFlags(localFlagBase, numRanks_);
        ClearStatusFlags(localFlagBase);
    }
    SyncAll<true>();
}

__aicore__ inline void EngramFetchGradArch35::InitCorePartition()
{
    // flag 核(最后一个核)与分区模式无关: 承担跨 rank barrier
    isFlagCore_ = (aivId_ == totalBlocks_ - 1U);

    // Derive the shared wire layout independently of the local receive count.
    // Keep the library's proportional core budget for non-empty ranks.
    const uint32_t allToAllMin = 2U;
    useCorePartition_ = totalBlocks_ > allToAllMin;
    uint32_t allToAllBudget;
    if (!useCorePartition_) {
        allToAllBudget = totalBlocks_; // a2a使用全核
    } else {
        uint32_t sortBudget = static_cast<uint32_t>(
            (static_cast<uint64_t>(totalBlocks_) * static_cast<uint64_t>(sortCoreCnt_) + aivNumTiling_ - 1U) /
            aivNumTiling_);
        if (sortBudget > totalBlocks_ - allToAllMin) {
            sortBudget = totalBlocks_ - allToAllMin;
        }
        allToAllBudget = totalBlocks_ - sortBudget;
    }

    allToAllv_.InitJobs(allToAllBudget, aivId_); // 推导 pipelinesPerRank / send-recv job 划分 / 窗口布局
    numSendCores_ = allToAllv_.sendJobCnt_;
    numRecvCores_ = allToAllv_.recvJobCnt_;

    // 在并行策略中判别核身份（recv or send or sort）
    if (useCorePartition_) {
        sortCoreBase_ = numSendCores_ + numRecvCores_;
        numSortCores_ = totalBlocks_ - sortCoreBase_;
        isSender_ = (aivId_ < numSendCores_) || (totalBlocks_ <= 1U);
        isReceiver_ = (aivId_ >= numSendCores_ && aivId_ < numSendCores_ + numRecvCores_) || (totalBlocks_ <= 1U);
        isAllToAllvCore_ = isSender_ || isReceiver_;
        isSortCore_ = !isAllToAllvCore_;
        sortCoreIdx_ = aivId_ - sortCoreBase_; // sort 核连续, 除开send和recv后续的就是sort了
    } else {
        // 纯串
        sortCoreBase_ = 0;
        numSortCores_ = totalBlocks_;
        isSender_ = (aivId_ < numSendCores_) || (totalBlocks_ <= 1U);
        isReceiver_ = (aivId_ >= numSendCores_ && aivId_ < numSendCores_ + numRecvCores_) || (totalBlocks_ <= 1U);
        isAllToAllvCore_ = true;
        isSortCore_ = false;
        sortCoreIdx_ = aivId_;
    }
}

__aicore__ inline void EngramFetchGradArch35::InitSortBarrierArea()
{
    if (aivId_ != 0) {
        return;
    }
    LocalTensor<int32_t> zeroLocal = tempBuf_.Get<int32_t>();
    Duplicate<int32_t>(zeroLocal, 0, softBarrierPageInts_);
    EngramFetchGradSyncFunc<HardEvent::V_MTE3>();
    GlobalTensor<int32_t> softBarrierGM;
    softBarrierGM.SetGlobalBuffer((__gm__ int32_t*)sortBarrierGM_);
    uint64_t pageInts = static_cast<uint64_t>(softBarrierPageInts_);
    for (uint32_t g = 0; g < SOFT_BARRIER_MAX_GENS; g++) {
        DataCopy(softBarrierGM[g * pageInts], zeroLocal, softBarrierPageInts_);
    }
    EngramFetchGradSyncFunc<HardEvent::MTE3_S>();
}

__aicore__ inline void EngramFetchGradArch35::SoftBarrier()
{
    if (!useCorePartition_) {
        SyncAll<true>();
        return;
    }
    if (numSortCores_ <= 1U) {
        softBarrierGen_++;
        return;
    }
    if (softBarrierGen_ >= SOFT_BARRIER_MAX_GENS) {
        ascendc_assert(false, "soft barrier page overflow: gen=%u, max=%u", softBarrierGen_, SOFT_BARRIER_MAX_GENS);
    }
    // arrive：PipeBarrier<PIPE_ALL> 等待本核各管线（含 MTE3 数据写）完成后，GM AtomicAdd 原子自增；
    // 等待：ReadGmBypassDCache 旁路 Dcache 读自旋 + 固定 64 拍空转，完全去掉 MTE2/V/S 流水往返。
    __gm__ int32_t* counterPtr = (__gm__ int32_t*)(sortBarrierGM_ + static_cast<uint64_t>(softBarrierGen_) *
                                                                        softBarrierPageInts_ * sizeof(int32_t));
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::AtomicAdd(counterPtr, static_cast<int32_t>(1));
    int32_t spins = 0;
    while (AscendC::ReadGmBypassDCache(counterPtr) < static_cast<int32_t>(numSortCores_)) {
        if (++spins > STAGE_SYNC_SPIN_LIMIT) {
            ascendc_assert(false, "soft barrier timeout: gen=%u cur=%d sortCores=%u aiv=%u", softBarrierGen_,
                           AscendC::ReadGmBypassDCache(counterPtr), numSortCores_, aivId_);
            AscendC::Trap();
        }
        for (volatile int32_t d = 0; d < static_cast<int32_t>(SOFT_BARRIER_SPIN_PAUSE_ITERS); d++) {
        }
    }
    softBarrierGen_++;
}

__aicore__ inline void EngramFetchGradArch35::RunSortPhase(uint32_t numRecv)
{
    // Reset 前必须等全部流水（V/MTE2/MTE3/S）静默后再重置 TPipe 资源分配，故用 PIPE_ALL 而非单流水屏障
    AscendC::PipeBarrier<PIPE_ALL>();
    tpipe_->Reset();
    softBarrierGen_ = 0; // 起始软同步次数为0
    SortLib::SortParams sortParams;
    sortParams.numTileData = sortNumTileData_;
    sortParams.tileCount = (numRecv + sortParams.numTileData - 1U) / sortParams.numTileData;
    sortParams.activeCores = (sortParams.tileCount < numSortCores_) ? sortParams.tileCount : numSortCores_;
    sortParams.tmpUbSize = sortTmpUbSize_;
    sortParams.totalElements = static_cast<int64_t>(numRecv);
    sortParams.isSingleCore = 0;
    sortParams.jobIndex = aivId_ - sortCoreBase_; // sort 子集内的连续编号
    sortParams.totalJobs = numSortCores_;
    // radix 轮数按 key 值域裁剪: 排序 key 为 recv_local_entry 中的全局索引, 值域
    // [0, numEntriesPerRank × rankSize), 非负(局部 entry id 在 unique 阶段才按 mod 换算)。
    // 值域位宽不足 32 位时最高字节为常量, 跳过无效轮(每轮省 1 次散写后大屏障+1 次小屏障+一轮扫描)。
    // 例: numEntriesPerRank=282800×32 → 24 位 → 3 轮; 646400×32=20684800 → 25 位 → 4 轮(不可裁)。
    // actCores < 12 的小场景保守回退全 4 轮: 小场景 sort 本身极短, 裁轮无收益, 且与跨 kernel
    // 时序敏感(参见 InitWinLayout 的跨kernel保留区说明)。
    uint64_t maxKeyId = (numEntriesPerRank_ > 0) ? static_cast<uint64_t>(numEntriesPerRank_) * numRanks_ - 1ULL : 0ULL;
    uint32_t keyBits = 0;
    while (maxKeyId != 0ULL) {
        keyBits++;
        maxKeyId >>= 1;
    }
    uint32_t radixRounds = (keyBits + RADIX_BITS_PER_ROUND - 1U) / RADIX_BITS_PER_ROUND;
    if (radixRounds == 0U || sortParams.activeCores < RADIX_TRIM_MIN_ACTIVE_CORES) {
        radixRounds = 0U; // 0 = SortLib 回退全 sizeof(ValT) 轮
    }
    sortParams.radixRounds = radixRounds;
    EngramSortSoftBarrier softBarrier{this};
    SortLib::SortInvoke<int32_t, int32_t, uint32_t, false, EngramSortSoftBarrier>(
        tpipe_, (__gm__ int32_t*)sourceEntriesGM_, (__gm__ int32_t*)recvLocalEntryGM_,
        (__gm__ int32_t*)sortCompanionGM_, (__gm__ char*)sortWorkspaceGm_, sortParams, softBarrier);
}

// a2a 交换与 sort 阶段调度; 返回 false 表示纯 a2a 路径已完整收尾(含写零输出), 调用方应直接结束
__aicore__ inline bool EngramFetchGradArch35::RunExchangeAndSortPhase(uint32_t numRecv, bool countInSortGroup)
{
    if (numRecv == 0) {
        // 纯a2a，无sort
        allToAllv_.SendPhase();
        allToAllv_.RecvPhase();
        allToAllv_.Drain();
        SyncAll<true>();
        uniqueScatter_.WriteNumUniqueZero(numUniqueOutGM_);
        return false;
    } else if (useCorePartition_) {
        // 若采用并行策略且为a2a核
        if (isAllToAllvCore_) {
            allToAllv_.SendPhase();
            if (multiStage_ && isReceiver_) {
                RecvStageLoop(numRecv); // 接收 job：收满当前阶段即暂停，待 sort 核处理完再续收
            } else {
                allToAllv_.RecvPhase();
            }
            allToAllv_.Drain();
        } else {
            // 采用并且策略且为sort核
            if (multiStage_) {
                // 落地环放不下全部行：整段排序与接收 job 的首轮落地并行(接收 job 落满 stageRows 即暂停)，
                // 随后做 round0 整段计数/重映射/散射，再逐溢出块过滤/局部散射/归并加；与接收 job 通过
                // stageSync 计数区握手。发送 job 不参与握手：它只受对端 credit 限流，若参与会与暂停的接收 job 互等。
                // 排序后与单阶段 RunScatterCount 同口径先续分配 tempBuf/gradBuf(消费 SortLib TQue 遗留的
                // free 事件，并供 CopySelfRowsToRing 使用)，其后的 Reset(PrepareScatterUb) 才不会等待超时。
                RunSortPhase(numRecv);
                tpipe_->InitBuffer(tempBuf_, tempBufBytes_);
                tpipe_->InitBuffer(gradBuf_, Mc2Kernel::GRAD_BUF_BYTES);
                RunMultiStageScatter(numRecv);
            } else {
                RunSortPhase(numRecv);
                if (countInSortGroup) {
                    RunScatterCount(numRecv);
                }
                if (directPayload_) {
                    if (!countInSortGroup) {
                        // Remap 依赖 gradBuf_; countInSortGroup=false 时未在 RunScatterCount
                        // 里分配(sort 前的 Reset 已释放 Init 期分配), 此处补一次续分配。
                        tpipe_->InitBuffer(gradBuf_, Mc2Kernel::GRAD_BUF_BYTES);
                    }
                    RemapGradientCompanion(numRecv);
                }
            }
        }
        // 确保a2a与排序均已完成，为后续scatteradd做准备
        SyncAll<true>();
    } else {
        // 串行(无 sort 核)：a2a 与排序无法与落地阶段并发，多阶段握手无从建立。tiling 对 aivNum<=2 已退回
        // 整段落地(stageRows=totalRecv)，此处仅防御运行期核数与 tiling 不一致的情形。
        ascendc_assert(!multiStage_, "multi-stage landing requires core partition (numRecv=%u, stageRows=%lld)",
                       numRecv, stageRows_);
        if (multiStage_) {
            AscendC::Trap();
        }
        allToAllv_.SendPhase();
        allToAllv_.RecvPhase();
        allToAllv_.Drain();
        SyncAll<true>();
        RunSortPhase(numRecv);
    }
    return true;
}

// scatteradd阶段: 重建 scatter 用 UB 布局并执行 unique 统计与 scatter/cast
// scatter 阶段 UB 布局重建（Reset 后按 unique 阶段需要重新分配）；多阶段时可重复进入
__aicore__ inline void EngramFetchGradArch35::PrepareScatterUb()
{
    // Reset 前必须等全部流水（V/MTE2/MTE3/S）静默后再重置 TPipe 资源分配，故用 PIPE_ALL 而非单流水屏障
    AscendC::PipeBarrier<PIPE_ALL>();
    tpipe_->Reset();
    tpipe_->InitBuffer(statusBuf_, statusBufBytes_);
    tpipe_->InitBuffer(tempBuf_, tempBufBytes_);
    tpipe_->InitBuffer(indicesBuf_, indicesBufBytes_);
    tpipe_->InitBuffer(entryBuf_, uniqueEntryBytes_);
    tpipe_->InitBuffer(gradBuf_, Mc2Kernel::GRAD_BUF_BYTES);
    if (castBufBytes_ > 0U) {
        tpipe_->InitBuffer(castFp32Buf_, castBufBytes_);
    } else {
        tpipe_->InitBuffer(castFp32Buf_, Mc2Kernel::UB_ALIGN);
    }
    tpipe_->InitBuffer(accumBuf_, accumBufBytes_);
    uniqueScatter_.SetCastBuf(castFp32Buf_);
    uniqueScatter_.SetAccumBuf(accumBuf_);
    uniqueScatter_.SetGradSubBatch(gradSubBatch_);
    uniqueScatter_.SetEntryBufBytes(uniqueEntryBytes_);
}

__aicore__ inline void EngramFetchGradArch35::RunScatterStage(uint32_t numRecv, bool countInSortGroup)
{
    PrepareScatterUb();
    // 均分numRecv -> 每核一段[rawStart,RawEnd) -> 保证一个重复组归一个核 -> 向量计算unique的entry数
    // -> 写回GM，coreStart[核] = 实际起点，segCount[核] = 段内unique数。
    // countInSortGroup: sort 核已在 a2a 窗口内完成计数(见 RunScatterCount), 本处仅硬件 SyncAll
    // 之后由各核 LoadCoreRange 旧走法自读 coreStart/segCount, 可见性由硬件屏障保证。
    if (!countInSortGroup) {
        uniqueScatter_.CountUniquesParallel(numRecv, recvLocalEntryGM_, coreStartGM_, segCountGM_);
        SyncAll<true>();
    }
    if (directPayload_) {
        uniqueScatter_.SetGradientWindow(allToAllv_.LocalWindow(), static_cast<uint32_t>(winSize_));
    }
    uniqueScatter_.RunScatterCast(numRecv, recvLocalEntryGM_, uniqueLocalEntryOutGM_, numUniqueOutGM_, gradUniqueOutGM_,
                                  recvGradGM_, coreStartGM_, segCountGM_, sortCompanionGM_);
}

__aicore__ inline void EngramFetchGradArch35::PrepareGradientPayload(uint32_t numRecv)
{
    uint32_t lanes = allToAllv_.Pipelines();
    // self 行(rank 内自发自收)在发送侧/接收侧 dense 序列中的位置：多阶段下 sort 核按阶段范围把
    // self 行从 gradSorted 补入落地缓冲(发送 job 不维护阶段)，非直读模式也需要，故先于直读判定计算。
    int64_t sends = 0;
    int64_t receives = 0;
    bool selfCountMatches = false;
    for (uint32_t peer = 0; peer < numRanks_; ++peer) {
        int32_t send = AscendC::ReadGmBypassDCache(
            reinterpret_cast<__gm__ int32_t*>(sendCountsGM_ + static_cast<uint64_t>(peer) * UB_ALIGN));
        int32_t recv = AscendC::ReadGmBypassDCache(reinterpret_cast<__gm__ int32_t*>(recvCountsGM_) + peer);
        if (send < 0 || recv < 0) {
            return;
        }
        if (peer == rankId_) {
            selfCountMatches = send == recv;
            selfSendStart_ = sends;
            selfRecvStart_ = receives;
            selfRows_ = static_cast<uint32_t>(recv);
        }
        sends += send;
        receives += recv;
    }
    // 多阶段落地必须关闭窗口直读：直读行的数据只存在于通信窗口槽中，接收 job 暂停续收后槽已被复用，
    // 溢出块无法再取回；且直读行的 companion 被重映射为窗口偏移(无 DENSE 标志)，溢出块过滤会漏掉这些行。
    // 关闭后所有行统一落到落地环，companion 保持 dense 行号，与单阶段非直读路径同口径。
    if (multiStage_ || !useCorePartition_ || numRecv == 0U || chunkElems_ != 0U || hiddenBytes_ % UB_ALIGN != 0U ||
        hiddenBytes_ > MAX_BLOCK_BYTES || inputDtype_ != outputDtype_ ||
        static_cast<uint64_t>(numRecv) * hiddenBytes_ > INT32_MAX || winSize_ > INT32_MAX ||
        static_cast<uint64_t>(numRecv) * hiddenBytes_ + static_cast<uint64_t>(winSize_) > INT32_MAX ||
        numRanks_ * lanes > MAP_CUTS || static_cast<uint64_t>(totalBlocks_) * UB_ALIGN > Mc2Kernel::GRAD_BUF_BYTES) {
        return;
    }
    if (!selfCountMatches || sends != requestRows_ || receives != numRecv) {
        return;
    }

    // 下一轮训练前向可能在等待对端前先写 flag 与 sendCount。
    // 按 EngramFetchTrainArch35::InitWinLayout 且 groupSize <= channelsPerRank 约束其写入末端。
    uint64_t earlyWriteEnd = (static_cast<uint64_t>(FORWARD_FIXED_REGION_COUNT) +
                              static_cast<uint64_t>(FORWARD_TOKEN_REGION_COUNT) * channelsPerRank_) *
                             numRanks_ * STATE_OFFSET;
    allToAllv_.UseDirectGradientPayload(earlyWriteEnd);
    directPayload_ = true;
}

__aicore__ inline void EngramFetchGradArch35::StoreSelfLanes(int64_t base, uint32_t count,
                                                             const LocalTensor<uint8_t>& buf)
{
    uint32_t rowBytes = static_cast<uint32_t>(hiddenBytes_);
    uint32_t lanes = allToAllv_.Pipelines();
    uint32_t share = selfRows_ / lanes;
    int64_t selfEnd = selfSendStart_ + selfRows_;
    int64_t end = base + count;
    for (int64_t pos = base; pos < end;) {
        bool self = pos >= selfSendStart_ && pos < selfEnd;
        int64_t stop = (pos < selfSendStart_) ? selfSendStart_ : (self ? selfEnd : end);
        GM_ADDR addr = gradSortedGM_ + static_cast<uint64_t>(pos) * rowBytes;
        if (self) {
            uint32_t rel = static_cast<uint32_t>(pos - selfSendStart_);
            uint32_t lane = share > 0U ? rel / share : lanes - 1U;
            lane = (lane < lanes) ? lane : lanes - 1U;
            uint32_t laneStart = lane * share;
            uint32_t laneRows = (lane + 1U == lanes) ? selfRows_ - laneStart : share;
            stop = selfSendStart_ + laneStart + laneRows;
            addr = recvGradGM_ + static_cast<uint64_t>(selfRecvStart_ + rel) * rowBytes;
            if (allToAllv_.CanReadLaneSlot(rankId_, lane, laneRows)) {
                uint64_t slotOffset = allToAllv_.FirstLaneSlotOffset(rankId_, lane);
                addr = allToAllv_.LocalWindow() + slotOffset + static_cast<uint64_t>(rel - laneStart) * rowBytes;
            }
        }
        stop = (stop < end) ? stop : end;
        uint32_t rows = static_cast<uint32_t>(stop - pos);
        uint32_t maxRows = MAX_BLOCK_BYTES / rowBytes;
        rows = (rows < maxRows) ? rows : maxRows;
        GlobalTensor<uint8_t> dst;
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(addr));
        DataCopyExtParams params{1U, rows * rowBytes, 0U, 0U, 0U};
        DataCopyPad(dst, buf[static_cast<uint64_t>(pos - base) * rowBytes], params);
        pos += rows;
    }
}

__simd_vf__ __aicore__ inline void EngramGradientSlotMapVF(__ubuf__ uint32_t* data, __ubuf__ uint32_t* cuts,
                                                           __ubuf__ uint32_t* biases, uint32_t remain,
                                                           uint32_t cutsCount, uint32_t rowBytes)
{
    auto all = AscendC::Reg::CreateMask<uint32_t>();
    AscendC::Reg::RegTensor<uint32_t> stride;
    AscendC::Reg::Duplicate(stride, rowBytes, all);
    auto valid = AscendC::Reg::UpdateMask<uint32_t>(remain);
    AscendC::Reg::RegTensor<uint32_t> idx;
    AscendC::Reg::RegTensor<uint32_t> selected;
    AscendC::Reg::RegTensor<uint32_t> result;
    AscendC::Reg::LoadAlign(idx, data);
    AscendC::Reg::Duplicate(selected, 0, all);
    for (uint32_t j = 0; j < cutsCount; ++j) {
        AscendC::Reg::RegTensor<uint32_t> slot;
        AscendC::Reg::RegTensor<uint32_t> cutoff;
        AscendC::Reg::RegTensor<uint32_t> cand;
        AscendC::Reg::Duplicate(slot, j, all);
        AscendC::Reg::Gather<uint32_t>(cutoff, cuts, slot, all);
        AscendC::Reg::Gather<uint32_t>(cand, biases, slot, all);
        AscendC::Reg::MaskReg ge;
        AscendC::Reg::Compare<uint32_t, AscendC::CMPMODE::GE>(ge, idx, cutoff, valid);
        AscendC::Reg::Select(selected, cand, selected, ge);
    }
    AscendC::Reg::Mul<uint32_t>(result, idx, stride, valid);
    AscendC::Reg::Add<uint32_t>(result, result, selected, valid);
    AscendC::Reg::StoreAlign(data, result, valid);
}

__aicore__ inline void EngramFetchGradArch35::RemapGradientCompanion(uint32_t numRecv)
{
    uint32_t wordsPerLine = UB_ALIGN / sizeof(int32_t);
    uint32_t stride = numSortCores_ * wordsPerLine;
    uint32_t batch = Ceil(numRecv, stride) * wordsPerLine;
    uint32_t start = sortCoreIdx_ * batch;
    uint32_t stop = (start + batch < numRecv) ? start + batch : numRecv;
    if (start >= stop) {
        return;
    }

    auto local = gradBuf_.Get<int32_t>();
    auto localU32 = local.ReinterpretCast<uint32_t>();
    auto cuts = localU32[MAP_TILE_ROWS];
    auto biases = cuts[MAP_CUTS];
    uint32_t rowBytes = static_cast<uint32_t>(hiddenBytes_);
    uint32_t lanes = allToAllv_.Pipelines();
    uint32_t prefix = 0U;
    uint32_t used = 0U;
    for (uint32_t source = 0U; source < numRanks_; ++source) {
        uint32_t count = static_cast<uint32_t>(
            AscendC::ReadGmBypassDCache(reinterpret_cast<__gm__ int32_t*>(recvCountsGM_) + source));
        uint32_t share = count / lanes;
        for (uint32_t lane = 0U; lane < lanes; ++lane) {
            uint32_t rows = (lane + 1U == lanes) ? count - lane * share : share;
            if (rows == 0U) {
                continue;
            }
            cuts.SetValue(used, prefix);
            uint32_t bias = COMPANION_DENSE_FLAG;
            if (allToAllv_.CanReadLaneSlot(source, lane, rows)) {
                int64_t slotOffset = static_cast<int64_t>(allToAllv_.FirstLaneSlotOffset(source, lane));
                bias =
                    static_cast<uint32_t>(static_cast<uint64_t>(slotOffset) - static_cast<uint64_t>(prefix) * rowBytes);
            }
            biases.SetValue(used, bias);
            prefix += rows;
            ++used;
        }
    }
    EngramFetchGradSyncFunc<HardEvent::S_V>();

    GlobalTensor<int32_t> comp;
    comp.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sortCompanionGM_));
    while (start < stop) {
        uint32_t n = (stop - start < MAP_TILE_ROWS) ? stop - start : MAP_TILE_ROWS;
        DataCopyExtParams cp{1U, static_cast<uint32_t>(n * sizeof(int32_t)), 0U, 0U, 0U};
        DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
        DataCopyPad(local, comp[start], cp, pad);
        EngramFetchGradSyncFunc<HardEvent::MTE2_V>();
        for (uint32_t offset = 0U; offset < n; offset += MAP_VF_ROWS) {
            uint32_t remain = (n - offset < MAP_VF_ROWS) ? n - offset : MAP_VF_ROWS;
            EngramGradientSlotMapVF((__ubuf__ uint32_t*)localU32.GetPhyAddr() + offset,
                                    (__ubuf__ uint32_t*)cuts.GetPhyAddr(), (__ubuf__ uint32_t*)biases.GetPhyAddr(),
                                    remain, used, rowBytes);
        }
        EngramFetchGradSyncFunc<HardEvent::V_MTE3>();
        DataCopyPad(comp[start], local, cp);
        EngramFetchGradSyncFunc<HardEvent::MTE3_MTE2>();
        start += n;
    }
}

// 重叠计数: sort 核在 a2a 传输窗口内完成各 worker 的 unique 计数, 结果写 coreStart/segCount。
// 只做计数, 不做跨核发布 —— coreStart/segCount 的消费者(各核 LoadCoreRange 旧走法/WriteNumUnique)
// 全部位于分支后的硬件 SyncAll<true>() 之后, 由硬件屏障保证可见性。
// 注意: 此处禁止 mid-kernel TPipe::Reset() —— Reset() 会执行 get_buf/rls_buf(队列0,
// PIPE_V 侧为阻塞式) + InitSocState + 事件池清零; sort 的 TQue/TQueBind 刚用过硬件队列
// 协议, 紧随其后(无 SyncAll 先行)的 Reset 可能让阻塞 get_buf 等待不再到来的归还而挂死。
// 计数所需 UB 在 sort 既有分配外直接续分配即可, 无需回收; scatter 段的 Reset 会统一释放。
__aicore__ inline void EngramFetchGradArch35::RunScatterCount(uint32_t numRecv)
{
    AscendC::PipeBarrier<PIPE_ALL>();
    tpipe_->InitBuffer(tempBuf_, tempBufBytes_);
    tpipe_->InitBuffer(gradBuf_, Mc2Kernel::GRAD_BUF_BYTES);
    for (uint32_t worker = sortCoreIdx_; worker < totalBlocks_; worker += numSortCores_) {
        uniqueScatter_.CountUniquesForWorker(numRecv, recvLocalEntryGM_, coreStartGM_, segCountGM_, worker);
    }
}

__aicore__ inline void EngramFetchGradArch35::StageCountAdd(uint32_t slot)
{
    __gm__ int32_t* counter = reinterpret_cast<__gm__ int32_t*>(stageSyncGM_) + slot;
    EngramFetchGradSyncFunc<HardEvent::MTE3_S>();
    AscendC::AtomicAdd(counter, 1);
}

__aicore__ inline int32_t EngramFetchGradArch35::StageReadCounter(uint32_t slot)
{
    __gm__ int32_t* counter = reinterpret_cast<__gm__ int32_t*>(stageSyncGM_) + slot;
    return AscendC::ReadGmBypassDCache(counter);
}

__aicore__ inline void EngramFetchGradArch35::StageWaitCount(uint32_t slot, int32_t target)
{
    int32_t spins = 0;
    while (StageReadCounter(slot) < target) {
        // 防御: 握手计数长期不推进(远超正常落地/散射耗时)时写调试标记并 trap, 避免 60s 级硬件看门狗无信息挂死
        if (++spins > STAGE_SYNC_SPIN_LIMIT) {
            ascendc_assert(false, "stage wait timeout: slot=%u target=%d cur=%d aiv=%u", slot, target,
                           StageReadCounter(slot), aivId_);
            AscendC::Trap();
        }
        for (volatile int32_t d = 0; d < static_cast<int32_t>(STAGE_SYNC_SPIN_PAUSE_ITERS); d++) {
        }
    }
}

__aicore__ inline void EngramFetchGradArch35::StageWaitJobsLanded(int64_t end)
{
    __gm__ int32_t* landed = reinterpret_cast<__gm__ int32_t*>(stageSyncGM_) + STAGE_SYNC_LANDED_BASE;
    const int32_t target = static_cast<int32_t>(end);
    int32_t spins = 0;
    for (uint32_t job = 0; job < numRecvCores_; ++job) {
        while (AscendC::ReadGmBypassDCache(landed + job) < target) {
            if (++spins > STAGE_SYNC_SPIN_LIMIT) {
                ascendc_assert(false, "stage landed timeout: job=%u end=%d cur=%d aiv=%u", job, target,
                               AscendC::ReadGmBypassDCache(landed + job), aivId_);
                AscendC::Trap();
            }
            for (volatile int32_t d = 0; d < static_cast<int32_t>(STAGE_SYNC_SPIN_PAUSE_ITERS); d++) {
            }
        }
    }
}

// 接收 job 发布本轮状态(UB → MTE3 写 GM，与 a2a credit 计数同一可见性口径)，先于 REPORT 发布：
// landedEnd 供 sort 核 StageWaitJobsLanded 逐 job 确认本块已落地(值随轮次单调不减，被下一轮覆写也只会变大)
__aicore__ inline void EngramFetchGradArch35::StagePublishRound(int64_t landedEnd)
{
    uint32_t jobIdx = aivId_ - numSendCores_;
    LocalTensor<int32_t> pub = tempBuf_.Get<int32_t>();
    pub.SetValue(0, static_cast<int32_t>(landedEnd));
    EngramFetchGradSyncFunc<HardEvent::S_MTE3>();
    GlobalTensor<int32_t> syncGM;
    syncGM.SetGlobalBuffer((__gm__ int32_t*)stageSyncGM_);
    AscendC::DataCopyExtParams one{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
    DataCopyPad(syncGM[STAGE_SYNC_LANDED_BASE + jobIdx], pub, one);
    EngramFetchGradSyncFunc<HardEvent::MTE3_S>();
}

// sort 核组内屏障(仅 sort 核调用；计数单调累加，目标 = 核数 × 代数)
__aicore__ inline void EngramFetchGradArch35::SortGroupBarrier()
{
    if (numSortCores_ <= 1U) {
        stageBarrierGen_++;
        return;
    }
    __gm__ int32_t* counter = reinterpret_cast<__gm__ int32_t*>(stageSyncGM_) + STAGE_SYNC_SORT_BAR;
    EngramFetchGradSyncFunc<HardEvent::MTE3_S>();
    AscendC::AtomicAdd(counter, 1);
    stageBarrierGen_++;
    int32_t target = static_cast<int32_t>(numSortCores_) * static_cast<int32_t>(stageBarrierGen_);
    int32_t spins = 0;
    while (AscendC::ReadGmBypassDCache(counter) < target) {
        if (++spins > STAGE_SYNC_SPIN_LIMIT) {
            ascendc_assert(false, "sort group barrier timeout: gen=%u cur=%d target=%d aiv=%u", stageBarrierGen_,
                           AscendC::ReadGmBypassDCache(counter), target, aivId_);
            AscendC::Trap();
        }
        for (volatile int32_t d = 0; d < static_cast<int32_t>(STAGE_SYNC_SPIN_PAUSE_ITERS); d++) {
        }
    }
}

__aicore__ inline void EngramFetchGradArch35::RecvStageLoop(uint32_t numRecv)
{
    for (uint32_t round = 0;; ++round) {
        allToAllv_.RecvPhase();
        bool finished = allToAllv_.RecvFinished();
        StagePublishRound(finished ? static_cast<int64_t>(numRecv) : allToAllv_.PausedLandedEnd());
        StageCountAdd(STAGE_SYNC_REPORT);
        int64_t base = static_cast<int64_t>(round + 1U) * chunkRows_;
        if (base >= static_cast<int64_t>(numRecv)) {
            return;
        }
        // 下一阶段落地范围 [base, min(base + chunkRows, numRecv))：接收按精确行号暂停，落地环无需整槽余量
        int64_t stageEnd = base + chunkRows_;
        if (stageEnd > static_cast<int64_t>(numRecv)) {
            stageEnd = static_cast<int64_t>(numRecv);
        }
        if (round >= 1U) {
            StageWaitCount(STAGE_SYNC_DONE, static_cast<int32_t>(numSortCores_) * static_cast<int32_t>(round));
        }
        allToAllv_.SetStage(base, stageEnd, (round + 1U) & 1U);
    }
}

__aicore__ inline void EngramFetchGradArch35::RunStageScatterWorkers(const StageScatterArgs& args)
{
    uniqueScatter_.SetWriteOutputs(args.writeOutputs);
    uniqueScatter_.SetGradientWindow(nullptr, 0U); // 多阶段关闭窗口直读：comp 为 dense/环内相对行号，直接读落地缓冲
    for (uint32_t worker = sortCoreIdx_; worker < totalBlocks_; worker += numSortCores_) {
        uniqueScatter_.SetWorkerOverride(static_cast<int32_t>(worker));
        uniqueScatter_.RunScatterCast(args.numRecv, args.entryGM, args.uniqueEntryGM, args.numUniqueGM,
                                      args.gradUniqueGM, args.ringGM, args.coreStartGM, args.segCountGM,
                                      args.sortCompanionGM);
    }
    uniqueScatter_.SetWorkerOverride(-1);
}

__aicore__ inline void EngramFetchGradArch35::RunMultiStageScatter(uint32_t numRecv)
{
    uniqueScatter_.SetStageAccumTable(outputDtype_ != Mc2Kernel::ENGRAM_DT_FLOAT ? stageAccumGM_ : nullptr,
                                      outputDtype_ != Mc2Kernel::ENGRAM_DT_FLOAT ? stageAccumRows_ : 0);
    int64_t base = 0;
    for (uint32_t round = 0;; ++round) {
        GM_ADDR ringGM = recvGradGM_ + static_cast<uint64_t>(round & 1U) * static_cast<uint64_t>(chunkRows_) *
                                           static_cast<uint64_t>(hiddenBytes_);
        // 块末尾按 dense 行区间静态切分：接收 job 在块边界精确暂停(越过边界的单元直接暂停、不落地)
        int64_t end = base + chunkRows_;
        if (end > static_cast<int64_t>(numRecv)) {
            end = static_cast<int64_t>(numRecv);
        }
        CopySelfRowsToRing(base, end, ringGM);
        if (round == 0U) {
            PrepareScatterUb(); // 切到散射 UB 布局
            for (uint32_t worker = sortCoreIdx_; worker < totalBlocks_; worker += numSortCores_) {
                uniqueScatter_.CountUniquesForWorker(numRecv, recvLocalEntryGM_, coreStartGM_, segCountGM_, worker);
            }
            SortGroupBarrier(); // coreStart/segCount 与 self 行(MTE3)跨核可见
        }
        StageWaitCount(STAGE_SYNC_REPORT, static_cast<int32_t>(numRecvCores_) * static_cast<int32_t>(round + 1U));
        StageWaitJobsLanded(end); // REPORT 求和计数不足以证明各 job 均已落地本块(见函数注释)
        if (round == 0U) {
            // 环外 dense 行不参与累加；首行即在环外的 unique 在本轮写 0 初始化，其余 unique 从 0 起累加环内行
            uniqueScatter_.SetStageBase(0);
            uniqueScatter_.SetStageRows(static_cast<uint32_t>(end));
            uniqueScatter_.SetStageAccum(false);
            RunStageScatterWorkers(MakeStageScatterArgs(numRecv, ringGM, true));
        } else if (end > base) {
            if (selfRows_ > 0U && base < selfRecvStart_ + static_cast<int64_t>(selfRows_) && end > selfRecvStart_) {
                SortGroupBarrier(); // self 行由各 sort 核分片写入(MTE3)，须全部可见后再由各核散射读取
            }
            uniqueScatter_.SetStageBase(base);
            uniqueScatter_.SetStageRows(static_cast<uint32_t>(end - base));
            uniqueScatter_.SetStageAccum(true);
            RunStageScatterWorkers(MakeStageScatterArgs(numRecv, ringGM, false));
        }
        SortGroupBarrier(); // 全部 sort 核完成本轮(含部分和落盘)，接收 job 才可覆写落地环/块内辅助区
        StageCountAdd(STAGE_SYNC_DONE);
        if (end >= static_cast<int64_t>(numRecv)) {
            if (uniqueScatter_.UseStageAccumTable()) {
                // 非 fp32 输出：各块部分和(fp32)已在屏障前全部写入 stageAccum 表，这里按 sort 核分片统一量化
                uniqueScatter_.QuantizeStageAccumTable(gradUniqueOutGM_, numUniqueOutGM_, sortCoreIdx_, numSortCores_);
            }
            return;
        }
        base = end;
    }
}

// self 行补齐：多阶段下发送 job 不维护阶段(置空)，self 行改由 sort 核按本轮范围 [base,end) 从 gradSorted 拷入
// 本块所在的环半区(环内行号 = dense - base)。
__aicore__ inline void EngramFetchGradArch35::CopySelfRowsToRing(int64_t base, int64_t end, GM_ADDR ringGM)
{
    if (selfRows_ == 0U) {
        return;
    }
    int64_t selfStart = selfRecvStart_;
    int64_t selfEnd = selfStart + static_cast<int64_t>(selfRows_);
    int64_t start = (base > selfStart) ? base : selfStart;
    int64_t stop = (end < selfEnd) ? end : selfEnd;
    if (start >= stop) {
        return;
    }
    uint32_t rowBytes = static_cast<uint32_t>(hiddenBytes_);
    constexpr uint32_t kStagingBytes = Mc2Kernel::GRAD_BUF_BYTES;
    constexpr uint32_t kHalfBytes = kStagingBytes / 2U;
    GlobalTensor<uint8_t> srcGM;
    srcGM.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(gradSortedGM_));
    GlobalTensor<uint8_t> dstGM;
    dstGM.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(ringGM));
    LocalTensor<uint8_t> staging = gradBuf_.Get<uint8_t>();
    AscendC::DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
    // 单行超过半个 gradBuf_ 时无法乒乓，退回单缓冲逐块搬运
    if (rowBytes > kHalfBytes) {
        AscendC::DataCopyExtParams cp{1U, kStagingBytes, 0U, 0U, 0U};
        for (int64_t i = start + static_cast<int64_t>(sortCoreIdx_); i < stop;
             i += static_cast<int64_t>(numSortCores_)) {
            uint32_t rel = static_cast<uint32_t>(i - selfStart);
            uint64_t srcBase = static_cast<uint64_t>(selfSendStart_ + static_cast<int64_t>(rel)) * rowBytes;
            uint64_t dstBase = static_cast<uint64_t>(i - base) * rowBytes;
            for (uint32_t off = 0; off < rowBytes; off += kStagingBytes) {
                uint32_t len = (rowBytes - off > kStagingBytes) ? kStagingBytes : (rowBytes - off);
                cp.blockLen = len;
                DataCopyPad(staging, srcGM[srcBase + off], cp, pad);
                EngramFetchGradSyncFunc<HardEvent::MTE2_MTE3>();
                DataCopyPad(dstGM[dstBase + off], staging, cp);
                EngramFetchGradSyncFunc<HardEvent::MTE3_MTE2>();
            }
        }
        EngramFetchGradSyncFunc<HardEvent::MTE3_S>();
        return;
    }
    uint32_t stageStride = AlignRowStride(rowBytes);
    // ping-pong 两个半区：本批 MTE2 装载与上一批 MTE3 写出重叠
    uint32_t rowsPerBatch = kHalfBytes / stageStride;
    AscendC::DataCopyExtParams cp{1U, rowBytes, 0U, 0U, 0U};
    int64_t coreStep = static_cast<int64_t>(numSortCores_);
    int64_t batchStep = coreStep * static_cast<int64_t>(rowsPerBatch);
    event_t evtMte2Mte3[2];
    event_t evtMte3Mte2[2];
    for (uint32_t h = 0U; h < 2U; h++) {
        evtMte2Mte3[h] = static_cast<event_t>(tpipe_->AllocEventID<HardEvent::MTE2_MTE3>());
        evtMte3Mte2[h] = static_cast<event_t>(tpipe_->AllocEventID<HardEvent::MTE3_MTE2>());
    }
    uint32_t half = 0U;
    bool stored[2] = {false, false}; // 半区已有 MTE3 写出且尚未被 MTE2 等待
    int64_t pendingFirst = -1;       // 已装载、尚未写出的批次首行
    uint32_t pendingFilled = 0U;
    for (int64_t first = start + static_cast<int64_t>(sortCoreIdx_); first < stop; first += batchStep) {
        if (stored[half]) {
            AscendC::WaitFlag<HardEvent::MTE3_MTE2>(evtMte3Mte2[half]); // 本半区上一次写出完成后才可覆写
            stored[half] = false;
        }
        uint32_t filled = 0U;
        for (int64_t r = first; r < stop && filled < rowsPerBatch; r += coreStep, ++filled) {
            uint32_t rel = static_cast<uint32_t>(r - selfStart);
            uint64_t srcBase = static_cast<uint64_t>(selfSendStart_ + static_cast<int64_t>(rel)) * rowBytes;
            DataCopyPad(staging[static_cast<uint64_t>(half) * kHalfBytes + static_cast<uint64_t>(filled) * stageStride],
                        srcGM[srcBase], cp, pad);
        }
        AscendC::SetFlag<HardEvent::MTE2_MTE3>(evtMte2Mte3[half]);
        if (pendingFirst >= 0) {
            uint32_t prev = half ^ 1U;
            AscendC::WaitFlag<HardEvent::MTE2_MTE3>(evtMte2Mte3[prev]); // 上一批装载完成后写出，与本批装载重叠
            uint32_t drained = 0U;
            for (int64_t r = pendingFirst; r < stop && drained < pendingFilled; r += coreStep, ++drained) {
                uint64_t dstBase = static_cast<uint64_t>(r - base) * rowBytes;
                DataCopyPad(
                    dstGM[dstBase],
                    staging[static_cast<uint64_t>(prev) * kHalfBytes + static_cast<uint64_t>(drained) * stageStride],
                    cp);
            }
            AscendC::SetFlag<HardEvent::MTE3_MTE2>(evtMte3Mte2[prev]);
            stored[prev] = true;
        }
        pendingFirst = first;
        pendingFilled = filled;
        half ^= 1U;
    }
    if (pendingFirst >= 0) {
        uint32_t prev = half ^ 1U;
        AscendC::WaitFlag<HardEvent::MTE2_MTE3>(evtMte2Mte3[prev]);
        uint32_t drained = 0U;
        for (int64_t r = pendingFirst; r < stop && drained < pendingFilled; r += coreStep, ++drained) {
            uint64_t dstBase = static_cast<uint64_t>(r - base) * rowBytes;
            DataCopyPad(
                dstGM[dstBase],
                staging[static_cast<uint64_t>(prev) * kHalfBytes + static_cast<uint64_t>(drained) * stageStride], cp);
        }
        AscendC::SetFlag<HardEvent::MTE3_MTE2>(evtMte3Mte2[prev]);
        stored[prev] = true;
    }
    EngramFetchGradSyncFunc<HardEvent::MTE3_S>();
    for (uint32_t h = 0U; h < 2U; h++) {
        if (stored[h]) {
            AscendC::WaitFlag<HardEvent::MTE3_MTE2>(evtMte3Mte2[h]); // 收敛未消费的事件，归还前保持 Set/Wait 成对
        }
        tpipe_->ReleaseEventID<HardEvent::MTE2_MTE3>(evtMte2Mte3[h]);
        tpipe_->ReleaseEventID<HardEvent::MTE3_MTE2>(evtMte3Mte2[h]);
    }
}

__aicore__ inline void EngramFetchGradArch35::Process()
{
    if ASCEND_IS_AIV {
        const int32_t numRecv = AscendC::ReadGmBypassDCache((__gm__ int32_t*)numRecvGM_);
        CheckEngramReceiveRows(numRecv, totalRecv_);
        multiStage_ = chunkRows_ > 0 && static_cast<int64_t>(numRecv) > Mc2Kernel::STAGE_BUF_NUM * chunkRows_;
        allToAllv_.SetStageBufferRows((chunkRows_ > 0) ? chunkRows_ : 0);
        allToAllv_.SetStage(0, Mc2Kernel::ALLTOALLV_STAGE_UNBOUNDED);

        // 初始化核预算/核角色/pipelinesPerRank（每rank分核数）/窗口布局
        InitCorePartition();
        if (dedup_) {
            requestRows_ = AscendC::ReadGmBypassDCache((__gm__ int32_t*)runTotalsGM_);
            CheckEngramReceiveRows(requestRows_, numTokens_);
            if (requestRows_ == 0 && numTokens_ > 0) {
                AscendC::Trap();
                return;
            }
        }
        // Both producers now store in exchange order, including the self lanes.
        PrepareGradientPayload(numRecv);
        if (multiStage_) {
            // 接收 job 首轮(块 0)最多落地 chunkRows 行到半区 0；发送 job 置空阶段：self 行不再由发送侧落地
            allToAllv_.SetStage(0, isReceiver_ ? chunkRows_ : 0, 0U);
        }

        InitFlagsAndDispls(numRecv);
        // write/read计数器清零
        allToAllv_.ClearCounters(entryBuf_.Get<int32_t>());
        SyncAll<true>();
        // 发送跨rank barrier标志写入
        CrossRankBarrierIssue();
        if (numRecv > 0 && useCorePartition_) {
            InitSortBarrierArea();
        }
        if (promote_ || requestRows_ < numTokens_) {
            ReduceRequestGrad();
        } else {
            UnsortGrad();
        }
        // 等待全部rank的barrier标志到齐并清零
        CrossRankBarrierWait();

        // sort 核分轨时, unique 计数由 sort 核在 a2a 窗口内重叠完成(RunScatterCount);
        // 计数结果(coreStart/segCount)的消费者全部位于下方硬件 SyncAll 之后, 无需软屏障交接。
        const bool countInSortGroup = useCorePartition_ && numRecv > 0;
        if (!RunExchangeAndSortPhase(numRecv, countInSortGroup)) {
            return;
        }
        if (!multiStage_) {
            RunScatterStage(numRecv, countInSortGroup); // 多阶段时各块散射已在 RunExchangeAndSortPhase 内完成
        }
    }
}

#endif // defined(ENABLE_ENGRAM_FETCH_GRAD_KERNEL)

} // namespace Mc2Kernel

#endif
