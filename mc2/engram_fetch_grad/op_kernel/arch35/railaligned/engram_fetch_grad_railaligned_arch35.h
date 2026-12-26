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
 * \file engram_fetch_grad_railaligned_arch35.h
 * \brief EngramFetchGrad 分轨（rail-aligned）kernel 主类。
 *        三阶段：A 全核（barrier 两轮清区 + unsort + 桶表 + 前缀）→ B 三组并发
 *        （S 统一发送 / F 消费+暂存 / O 收集）→ C 全核（排序 + 去重累加）。
 *        S 核统一发送（通道单生产者：hcomm PostSend 的 sqHead 非原子、Mutex 仅核内，
 *        多核并发会覆盖 SQ 槽）——目的 → 属主 S 核固定映射（d mod sendCoreCnt），
 *        每对端全部远程写同一核同一条流；F 纯消费 + 暂存环；O 收集。
 *        感知只取一数（ranksPerSupernode，attr 透传），超节点数全推导。
 *        排序复用 SortLib、去重复用 EngramFetchGradUnique。
 */

#ifndef ENGRAM_FETCH_GRAD_RAILALIGNED_ARCH35_H
#define ENGRAM_FETCH_GRAD_RAILALIGNED_ARCH35_H

#include "../../engram_fetch_grad_tiling_data.h"
#include "../../engram_fetch_grad_utils.h"
#include "../../../../common/moe/op_kernel/moe_engram_rail_route.h"
#include "../../../../common/moe/op_kernel/moe_engram_rail_win.h"
#include "../sort/sort_lib.h"
#include "../engram_fetch_grad_unique.h"
#include "adv_api/hccl/hccl.h"

namespace Mc2Kernel {

class EngramFetchGradRailAlignedArch35 {
public:
    __aicore__ inline EngramFetchGradRailAlignedArch35() = default;

    __aicore__ inline void Init(GM_ADDR commContext, GM_ADDR gradFetched, GM_ADDR perm, GM_ADDR sendCounts,
                                GM_ADDR recvCounts, GM_ADDR recvLocalEntry, GM_ADDR numRecv, GM_ADDR gradUniqueOut,
                                GM_ADDR uniqueLocalEntryOut, GM_ADDR numUniqueOut, GM_ADDR workspaceGM, TPipe* pipe,
                                const EngramFetchGradTilingData* tilingData);

    __aicore__ inline void Process();

private:
    template <AscendC::HardEvent event>
    __aicore__ inline void SyncEv()
    {
        Mc2Kernel::SyncEv<event>(tpipe_); // 实现见 engram_rail_win.h（train/grad 共用）
    }

    __aicore__ inline void Wr32(GM_ADDR p, int32_t v) // 标量 GM 写：UB 暂存 + 4B DataCopy
    {
        Mc2Kernel::Wr32(tpipe_, creditBuf_, p, v); // 实现见 engram_rail_win.h（train/grad 共用）
    }

    __aicore__ inline void LoadTilingData(const EngramFetchGradTilingData* t);
    __aicore__ inline void CalcWorkSpaceOffset(const EngramFetchGradTilingData* t);
    __aicore__ inline uint32_t RowsPerTileBuffer();
    __aicore__ inline uint32_t RelayRingRows();
    __aicore__ inline uint64_t RelayCtlIdx(uint32_t fCoreIdx, uint32_t slot);
    static __aicore__ inline int32_t SflowSlot(uint32_t seg, uint32_t myDests, uint32_t k);
    static __aicore__ inline LocalTensor<uint8_t>& PingPongBuf(int32_t bufIdx, LocalTensor<uint8_t>& buf0,
                                                               LocalTensor<uint8_t>& buf1);
    __aicore__ inline int64_t CalcRelayCtlOffsets(int64_t off, const EngramFetchGradTilingData* t, int64_t world,
                                                  int64_t cap, int64_t hiddenBytes, uint32_t aiv,
                                                  uint32_t ranksPerSupernode, uint32_t rowStride);
    __aicore__ inline int64_t CalcSortWspOffsets(int64_t off, const EngramFetchGradTilingData* t, int64_t cap,
                                                 uint32_t aiv);
    __aicore__ inline void InitBuffers(const EngramFetchGradTilingData* t);
    __aicore__ inline void InitCommBuffers();
    __aicore__ inline void InitStatusTempBuffers(const EngramFetchGradTilingData* t);
    __aicore__ inline void InitUnsortFlowBuffers(const EngramFetchGradTilingData* t);
    __aicore__ inline void CalcCPhaseBufSizes();
    __aicore__ inline void InitEventIds();
    __aicore__ inline uint32_t ReadNumRecv();

    // ── barrier 两轮协议（W 槽 + epoch 槽）──
    __aicore__ inline void BarrierWriteCallDone(uint32_t doneVal); // 调用末：向写者写 2(c+1)，核 0 推 epoch

    // ── 阶段 A ──
    __aicore__ inline void ClearRecvAreas();
    __aicore__ inline void ClearGmRange(GM_ADDR base, int64_t r0, int64_t r1);
    __aicore__ inline void UnsortGradRail();
    __aicore__ inline void UnsortGradRailByRuns(int64_t start, int64_t end);
    __aicore__ inline void FlushGradPingPong(int64_t base0, uint32_t n0, int32_t curBuf, LocalTensor<uint8_t>& buf0,
                                             LocalTensor<uint8_t>& buf1, bool (&stored)[PING_PONG_BUFS]);
    __aicore__ inline uint32_t LoadGradChunk(int64_t pos, int64_t end, LocalTensor<uint8_t>& buf, int32_t bufIdx,
                                             LocalTensor<int32_t>& idxUb, uint32_t tokensPerBuf);
    __aicore__ inline void StoreGradChunk(int64_t base, uint32_t count, LocalTensor<uint8_t>& buf, int32_t bufIdx);
    template <bool Send>
    __aicore__ inline void BuildCountPrefix(int64_t expectedRows);
    __aicore__ inline void MarkOwnerSorted(); // 二分 sendPrefix + 区间填充
    __aicore__ inline void BucketClassify();  // 全核条带段表（dst 升序 → 行天然连续段）
    __aicore__ inline uint32_t ScanStrips(int64_t start, int64_t end, GM_ADDR strip); // 条带扫描 → 条带数
    __aicore__ inline void MergeSegmentsBySGroup(); // S0 合并同 dst 段 → 任务表（write/done 计数唯一）

    // ── 阶段 B：三组（S/F/O）──
    __aicore__ inline void SendLoopS();
    __aicore__ inline void WriteCoreProgress(int32_t code);
    __aicore__ inline void LoadDestSender(RowSender& sender, const LocalTensor<int32_t>& sflow, uint32_t myDests,
                                          uint32_t k);
    __aicore__ inline uint32_t InitSflowTaskTable(LocalTensor<int32_t>& sflow, uint32_t myDests, int32_t taskCnt,
                                                  uint32_t sCoreIdx, uint32_t sCoreCnt, uint32_t ranksPerSupernode,
                                                  uint32_t dests);
    __aicore__ inline void DestAddrOf(uint32_t dIdx, uint64_t& handle, GM_ADDR& area);
    __aicore__ inline void ProcessDestOnce(uint32_t k, LocalTensor<int32_t>& sflow, uint32_t myDests, uint32_t sCoreIdx,
                                           uint32_t sCoreCnt, uint32_t ranksPerSupernode, uint32_t fCoreCnt,
                                           uint32_t& unfinished, bool& progressed);
    // 自有桶行从 gradSorted 整行直发（每轮 ≤ 一批，信用不足让位）；轨道目的按目标超节点内 dst 轮转子段
    __aicore__ inline void TryFlushOwnRows(RowSender& sender, uint64_t handle, GM_ADDR area,
                                           LocalTensor<int32_t>& sflow, uint32_t k, uint32_t myDests, uint32_t dIdx,
                                           uint32_t ranksPerSupernode, int64_t taskStart, int64_t taskRows, bool& sent);
    __aicore__ inline void DrainRelayRows(RowSender& sender, uint64_t handle, GM_ADDR area, uint32_t f, int32_t staged,
                                          int32_t drained, LocalTensor<int32_t>& lazy, int32_t lazyBase,
                                          uint32_t fCoreCnt, uint32_t dIdx, int32_t& pendBytes, bool& sent);
    // 惰性 Drain：排空本通道并把各 F 核的已发未 fence 行数 commit 进 relayDrained
    __aicore__ inline void FlushRelayDrain(RowSender& sender, uint64_t handle, LocalTensor<int32_t>& lazy,
                                           int32_t lazyBase, uint32_t fCoreCnt, uint32_t dIdx, int32_t& pendBytes);
    __aicore__ inline void FinishDestIfDone(RowSender& sender, uint64_t handle, GM_ADDR area,
                                            LocalTensor<int32_t>& sflow, int32_t taskIdx, int64_t taskStart,
                                            int64_t taskRows, uint32_t k, uint32_t myDests, uint32_t dIdx,
                                            uint32_t ranksPerSupernode, uint32_t fCoreCnt, uint32_t& unfinished,
                                            bool& progressed);
    __aicore__ inline void HandleIdleRound(LocalTensor<int32_t>& sflow, uint32_t myDests, uint32_t sCoreIdx,
                                           uint32_t sCoreCnt, uint64_t& idleSpin, uint64_t idleT0, uint32_t unfinished);
    __aicore__ inline void FwdLoopF();
    __aicore__ inline GM_ADDR RelaySlotAddr(uint32_t slot, uint32_t fCoreIdx);
    __aicore__ inline void StageRelayRun(GM_ADDR runGM, uint32_t slot, uint32_t run, LocalTensor<int32_t>& staged,
                                         uint32_t fCoreIdx);
    __aicore__ inline void HandleFwdBlock(GM_ADDR blockGM, uint32_t rows, uint32_t& cursor,
                                          LocalTensor<int32_t>& staged, uint32_t fCoreIdx);
    __aicore__ inline void OwnerLoopO();
    // 段级收集：同 src 连续 run 一次记账 + entry 连续块拷贝 + 数据跨步行流水
    __aicore__ inline RailCollectBufs CollectBufs();
    __aicore__ inline void CollectRun(GM_ADDR runGM, int32_t srcRank, uint32_t rows, uint32_t& cursor);

    // ── 阶段 C ──
    __aicore__ inline void SoftBarrier();
    __aicore__ inline void RunSortPhase(uint32_t collected);
    __aicore__ inline void InitSoftBarrierArea(); // 软屏障区显式清零（防首调 workspace 垃圾）
    __aicore__ inline uint32_t CheckCollectedTotal(uint32_t numRecv); // 收齐交叉校验：Σcollected == numRecv
    __aicore__ inline void RunUniqueScatterPhase(uint32_t collected); // C 阶段：排序+去重累加+缓冲重绑

    // ── 成员 ──
    __gm__ EngramRailCtxHead* ctxHead_{nullptr}; // 平铺 rail ctx 头（node 表经 NodeWinAt/NodeChannelAt 访问）
    RankCoord me_{};
    RailTopo topo_{}; // ranksPerSupernode 感知（attr）+ 超节点数/轨道数推导（kernel 唯一权威）
    uint32_t myGlobalRank_{0};
    WinLayout win_{};
    GM_ADDR localWin_{nullptr}; // = NodeWinAt(ctx, localId)（本卡 WIN 基址；node 表自槽）
    uint32_t aivId_{0};
    uint32_t totalBlocks_{1};
    int32_t numEntriesPerRank_{0};
    int64_t numTokens_{0};
    int64_t hiddenBytes_{0};
    int64_t hiddenDim_{0};
    int64_t cap_{0}; // O/F 收集数组容量 = recv_local_entry.dim0 = tilingData.totalRecv
    uint32_t batchRows_{1};
    int32_t inputDtype_{0};
    int32_t outputDtype_{0};
    uint32_t tileBytes_{TILE_BYTES};
    uint32_t gradSubBatch_{GRAD_SUB_BATCH};
    uint32_t chunkElems_{0};
    uint32_t uniqueEntryBytes_{0};
    uint32_t sortNumTileData_{0};
    uint32_t sortTmpUbSize_{0};

    // 输入/输出（GM_ADDR 展开含 *，只能单声明符一行——多声明符会把后续字段退化成 __gm__ uint8_t）
    GM_ADDR gradFetchedGM_{nullptr};
    GM_ADDR permGM_{nullptr};
    GM_ADDR sendCountsGM_{nullptr};
    GM_ADDR recvCountsGM_{nullptr};
    GM_ADDR recvLocalEntryGM_{nullptr};
    GM_ADDR numRecvGM_{nullptr};
    GM_ADDR gradUniqueOutGM_{nullptr};
    GM_ADDR uniqueLocalEntryOutGM_{nullptr};
    GM_ADDR numUniqueOutGM_{nullptr};
    GM_ADDR workspaceGM_{nullptr};

    // workspace 段（与 engram_fetch_grad_tiling.cpp 分轨段 SetRailWorkSpace 逐段一致）
    GM_ADDR gradSortedGM_{nullptr};
    GM_ADDR ownerSortedGM_{nullptr};
    GM_ADDR bucketSegGM_{nullptr};
    GM_ADDR relayGM_{nullptr}; // F 核暂存环

    GM_ADDR relayStagedGM_{nullptr}; // [fCoreCnt][ranksPerSupernode]：F 已备行数（滚动累计，F 单写）
    GM_ADDR relayDrainedGM_{nullptr}; // [fCoreCnt][ranksPerSupernode]：属主 S 核已发行数（滚动游标，S 单写）
    GM_ADDR relayEofGM_{nullptr}; // [fCoreCnt][ranksPerSupernode]：EOF 标记（F 相位完结后写 1）
    GM_ADDR collectEntryGM_{nullptr};
    GM_ADDR collectRowsGM_{nullptr};
    GM_ADDR counterScratchGM_{nullptr};
    GM_ADDR recvPrefixGM_{nullptr};
    GM_ADDR sendPrefixGM_{nullptr};
    GM_ADDR flagScratchGM_{nullptr};
    GM_ADDR segCountGM_{nullptr};
    GM_ADDR coreStartGM_{nullptr};
    GM_ADDR poolCtlGM_{nullptr}; // 多核读池控制块（每区：claim 槽 + 每核进度槽）
    GM_ADDR sortCompanionGM_{nullptr};
    GM_ADDR sortWorkspaceGm_{nullptr};
    GM_ADDR sortBarrierGM_{nullptr};
    // bucketSeg 内部布局
    GM_ADDR segCountsGM_{nullptr}; // 每核段数头（含 taskCount 在最前）
    GM_ADDR stripsGM_{nullptr};    // 核条带
    GM_ADDR taskTableGM_{nullptr}; // 任务表 (kind,dst,start,cnt)×4 int32
    uint32_t stripCap_{0};

    // 三组边界
    uint32_t sendCoreEnd_{0};
    uint32_t fwdCoreEnd_{0};

    // UB
    AscendC::TPipe* tpipe_{nullptr};
    TBuf<> hcommBuf_;
    TBuf<> creditBuf_;
    TBuf<> areaHeadBuf_;
    TBuf<> rowHeadBuf_;
    TBuf<> indicesBuf_;
    TBuf<> statusBuf_;
    TBuf<> tempBuf_;
    TBuf<> entryBuf_;
    TBuf<> gradBuf_;
    TBuf<> offBuf_;
    TBuf<> flowBuf_;
    TBuf<> sFlowBuf_;
    TBuf<> lazyBuf_; // S 核惰性 Drain 簿记：[名下目的 k][F 核 f] = 已发未 fence 行数（跨轮持久）
    TBuf<> castFp32Buf_;
    TBuf<> accumBuf_;
    uint32_t indicesBufElems_{0};
    uint32_t flowBufBytes_{0};
    uint32_t statusBufBytes_{0};
    uint32_t tempBufBytes_{0};
    uint32_t indicesBufBytes_{0};
    uint32_t castBufBytes_{0};
    uint32_t accumBufBytes_{0};
    AscendC::Hcomm<COMM_PROTOCOL_UBC_CTP> hcomm_;
    EngramFetchGradUnique::EngramFetchGradUnique uniqueScatter_;
    int32_t evMte2ToMte3_[PING_PONG_BUFS] = {0, 0}; // unsort 乒乓
    int32_t evMte3ToMte2_[PING_PONG_BUFS] = {0, 0};
    int32_t evCopy2To3_[PING_PONG_BUFS] = {0, 0}; // 阶段 A 行搬运乒乓
    int32_t evCopy3To2_[PING_PONG_BUFS] = {0, 0};
    uint32_t softBarrierGen_{0};
    uint32_t softBarrierPageInts_{0};

    friend struct EngramRailSortSoftBarrier;
};

struct EngramRailSortSoftBarrier {
    EngramFetchGradRailAlignedArch35* self;
    __aicore__ inline void operator()() const
    {
        self->SoftBarrier();
    }
};

// ═══════════════ 初始化 ═══════════════

__aicore__ inline uint32_t EngramFetchGradRailAlignedArch35::ReadNumRecv()
{
    GlobalTensor<int32_t> numRecvGM;
    numRecvGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(numRecvGM_));
    AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(
        numRecvGM);
    const int32_t numRecv = numRecvGM.GetValue(0);
    CheckEngramReceiveRows(numRecv, cap_);
    return static_cast<uint32_t>(numRecv);
}

/// @brief tilingData 装载与运行期派生：拓扑、WIN 布局、批行数钳制
__aicore__ inline void EngramFetchGradRailAlignedArch35::LoadTilingData(const EngramFetchGradTilingData* t)
{
    numEntriesPerRank_ = t->numEntriesPerRank;
    numTokens_ = t->numTokens;
    hiddenBytes_ = t->hiddenBytes;
    hiddenDim_ = t->hiddenDim;
    inputDtype_ = t->inputDtype;
    outputDtype_ = t->outputDtype;
    batchRows_ = t->batchRows;
    cap_ = t->totalRecv; // 容量 = recv_local_entry.dim0
    sortNumTileData_ = t->sortNumTileData;
    sortTmpUbSize_ = t->sortTmpUbSize;
    chunkElems_ = t->chunkElems;
    gradSubBatch_ = t->gradSubBatch;
    topo_ = MakeRailTopo(t->ranksPerSupernode, t->rankSize);
    win_ = DeriveWinLayout(topo_, hiddenBytes_, t->numRows);
    // 批行数防御钳制：blockLen 为 uint16，满批 rows×rowStride 须 ≤ MAX_BLOCK_BYTES
    if (win_.rowStride > 0U && batchRows_ > MAX_BLOCK_BYTES / win_.rowStride) {
        batchRows_ = MAX_BLOCK_BYTES / win_.rowStride;
    }
    if (batchRows_ == 0U) {
        batchRows_ = 1U;
    }
    ascendc_assert(batchRows_ > 0U, "rail grad batchRows must be positive");
    if (chunkElems_ > 0U) {
        uint32_t chunkFp32Stride = (chunkElems_ * sizeof(float) + UB_ALIGN - 1) / UB_ALIGN * UB_ALIGN;
        uniqueEntryBytes_ = FLUSH_CAST_HEAD_BYTES + ((outputDtype_ != ENGRAM_DT_FLOAT) ? 2U * chunkFp32Stride : 0U);
        // cast/accum 按 chunk fp32 行宽分配（Host 预算已留量）：C 阶段 scatter 累加路径会向其写
        // chunkFp32Stride 字节，按 0 分配会越界踩 UB
        castBufBytes_ = (inputDtype_ != ENGRAM_DT_FLOAT) ? chunkFp32Stride : 0U;
        accumBufBytes_ = ACCUM_BUF_COPIES * chunkFp32Stride;
    }
}

// workspace 段基址按 32B 对齐上取整
// 单块 tile 可容纳的行数（钳到 perm 分片缓冲容量，至少 1 行）
__aicore__ inline uint32_t EngramFetchGradRailAlignedArch35::RowsPerTileBuffer()
{
    const uint32_t byTile = tileBytes_ / win_.rowStride;
    const uint32_t rows = (byTile > 0U) ? byTile : 1U;
    return (rows > indicesBufElems_) ? indicesBufElems_ : rows;
}

__aicore__ inline uint32_t EngramFetchGradRailAlignedArch35::RelayRingRows()
{
    return RELAY_RING_SLOTS * batchRows_;
}

// relay 控制表下标：每 (F 核, owner 槽) 一格
__aicore__ inline uint64_t EngramFetchGradRailAlignedArch35::RelayCtlIdx(uint32_t fCoreIdx, uint32_t slot)
{
    return static_cast<uint64_t>(fCoreIdx) * topo_.ranksPerSupernode + slot;
}

// sflow 段内槽位：段号 × 每核目的数 + 目的序号
__aicore__ inline int32_t EngramFetchGradRailAlignedArch35::SflowSlot(uint32_t seg, uint32_t myDests, uint32_t k)
{
    return static_cast<int32_t>(seg * myDests + k);
}

__aicore__ inline LocalTensor<uint8_t>& EngramFetchGradRailAlignedArch35::PingPongBuf(int32_t bufIdx,
                                                                                      LocalTensor<uint8_t>& buf0,
                                                                                      LocalTensor<uint8_t>& buf1)
{
    return (bufIdx == 0) ? buf0 : buf1;
}

// S 核统一发送段布局：F 暂存环 + 三张控制表 + 收集区 + 前缀表 + 状态/核数组（返回新 off）
__aicore__ inline int64_t EngramFetchGradRailAlignedArch35::CalcRelayCtlOffsets(
    int64_t off, const EngramFetchGradTilingData* t, int64_t world, int64_t cap, int64_t hiddenBytes, uint32_t aiv,
    uint32_t ranksPerSupernode, uint32_t rowStride)
{
    // 暂存环 [fCoreCnt][slots=ranksPerSupernode][RELAY_RING_SLOTS×batchRows×rowStride]：
    // 每 (F核, owner 槽) 一个 SPSC 环格；容量 ×K 让 F 一次可备 K 批再被背压（打破逐批 lock-step）
    const uint32_t relaySlots = ranksPerSupernode;
    const uint32_t fCoreCnt = (t->fwdCoreCnt > 0U) ? t->fwdCoreCnt : 1U;
    const uint32_t relayRingRows = RelayRingRows();
    relayGM_ = workspaceGM_ + off;
    off += static_cast<int64_t>(fCoreCnt) * relaySlots * relayRingRows * rowStride;
    const int64_t relayCtlInts = static_cast<int64_t>(fCoreCnt) * relaySlots;
    relayStagedGM_ = workspaceGM_ + off;
    off += AlignUpUb(relayCtlInts * RAIL_I32_BYTES);
    relayDrainedGM_ = workspaceGM_ + off;
    off += AlignUpUb(relayCtlInts * RAIL_I32_BYTES);
    relayEofGM_ = workspaceGM_ + off;
    off += AlignUpUb(relayCtlInts * RAIL_I32_BYTES);
    collectEntryGM_ = workspaceGM_ + off;
    off += AlignUpUb(cap * RAIL_I32_BYTES);
    collectRowsGM_ = workspaceGM_ + off;
    off += cap * hiddenBytes;
    counterScratchGM_ = workspaceGM_ + off;
    off += static_cast<int64_t>(aiv) * UB_ALIGN;
    recvPrefixGM_ = workspaceGM_ + off;
    off += AlignUpUb(world * RAIL_I32_BYTES);
    sendPrefixGM_ = workspaceGM_ + off;
    off += AlignUpUb((world + 1) * RAIL_I32_BYTES);
    flagScratchGM_ = workspaceGM_ + off;
    off += RAIL_FLAG_AREA_BYTES;
    segCountGM_ = workspaceGM_ + off;
    off += AlignUpUb(aiv * RAIL_I32_BYTES);
    coreStartGM_ = workspaceGM_ + off;
    off += AlignUpUb(aiv * RAIL_I32_BYTES);
    poolCtlGM_ = workspaceGM_ + off;
    off += static_cast<int64_t>(topo_.supernodeCnt + ranksPerSupernode) * RecvPoolCtlBytes(static_cast<uint32_t>(aiv));
    return off;
}

// SortLib 段 + 软屏障段布局（返回新 off）
__aicore__ inline int64_t EngramFetchGradRailAlignedArch35::CalcSortWspOffsets(int64_t off,
                                                                               const EngramFetchGradTilingData* t,
                                                                               int64_t cap, uint32_t aiv)
{
    sortCompanionGM_ = workspaceGM_ + off;
    off += AlignUpUb(cap * RAIL_I32_BYTES);

    int64_t slTileCount = static_cast<int64_t>(t->sortTileCount);
    int64_t seg0 = AlignUpUb(SORT_RADIX_BIN_NUM * SORT_RADIX_ROUNDS * RAIL_I32_BYTES);
    int64_t seg1 = AlignUpUb(slTileCount * SORT_RADIX_BIN_NUM * SORT_RADIX_ROUNDS * RAIL_I32_BYTES);
    int64_t seg2 = AlignUpUb(cap * RAIL_I32_BYTES);
    int64_t seg3 = SORT_RADIX_HIST_ARRAY_NUM * AlignUpUb(slTileCount * SORT_RADIX_BIN_NUM * SORT_RADIX_HIST_ELEM_BYTES);
    int64_t seg4 = AlignUpUb(slTileCount * t->sortNumTileData);
    int64_t seg5 = AlignUpUb(cap * RAIL_I32_BYTES);
    sortWorkspaceGm_ = workspaceGM_ + off;
    off += seg0 + seg1 + seg2 + seg3 + seg4 + seg5;
    softBarrierPageInts_ = aiv * STATE_OFFSET / sizeof(int32_t);
    int64_t sortBarrierBytes = SOFT_BARRIER_MAX_GENS * AlignUpUb(aiv * STATE_OFFSET);
    sortBarrierGM_ = workspaceGM_ + off;
    off += sortBarrierBytes;
    return off;
}

/// @brief workspace 各段基址计算（与 SetRailWorkSpace 逐段一致）
__aicore__ inline void EngramFetchGradRailAlignedArch35::CalcWorkSpaceOffset(const EngramFetchGradTilingData* t)
{
    const int64_t numTokens = numTokens_;
    const int64_t hiddenBytes = hiddenBytes_;
    const uint32_t aiv = static_cast<uint32_t>(t->aivNum);
    const int64_t world = static_cast<int64_t>(t->rankSize);
    const int64_t cap = cap_;
    const uint32_t ranksPerSupernode = topo_.ranksPerSupernode;
    const uint32_t rowStride = win_.rowStride;

    int64_t off = 0;
    gradSortedGM_ = workspaceGM_ + off;
    off += numTokens * rowStride; // 行 = [32B 头 | 数据]（与 host CalcRailTransferSegs 同口径）
    ownerSortedGM_ = workspaceGM_ + off;
    off += AlignUpUb(numTokens * RAIL_I32_BYTES);
    int64_t stripCap = (numTokens + aiv - 1) / aiv + 2; // 每核段数上界：行/核 + 边界分裂
    stripCap_ = static_cast<uint32_t>(stripCap);
    int64_t bucketSegBytes = AlignUpUb((1 + aiv) * RAIL_I32_BYTES) +
                             static_cast<int64_t>(aiv) * stripCap * RAIL_STRIP_ENT_BYTES +
                             (numTokens + aiv) * RAIL_TASK_ENT_BYTES;
    bucketSegGM_ = workspaceGM_ + off;
    off += AlignUpUb(bucketSegBytes);
    segCountsGM_ = bucketSegGM_; // [0]=taskCount, [1+c]=核 c 段数
    stripsGM_ = bucketSegGM_ + AlignUpUb((1 + aiv) * RAIL_I32_BYTES);
    taskTableGM_ = stripsGM_ + static_cast<int64_t>(aiv) * stripCap * RAIL_STRIP_ENT_BYTES;

    off = CalcRelayCtlOffsets(off, t, world, cap, hiddenBytes, aiv, ranksPerSupernode, rowStride);
    CalcSortWspOffsets(off, t, cap, aiv);
}

// 通信/拼行块缓冲初始化
__aicore__ inline void EngramFetchGradRailAlignedArch35::InitCommBuffers()
{
    tpipe_->InitBuffer(hcommBuf_, HCOMM_INIT_SIZE);
    int32_t hcommRet = hcomm_.Init(hcommBuf_.Get<uint8_t>(), HCOMM_INIT_SIZE);
    ascendc_assert(hcommRet == AscendC::HCOMM_SUCCESS, "hcomm Init failed, ret=%d", hcommRet);

    tpipe_->InitBuffer(creditBuf_, UB_ALIGN);                     // 信用读自旋/标量写暂存
    tpipe_->InitBuffer(areaHeadBuf_, RECV_AREA_HEAD);             // 收件区三计数
    tpipe_->InitBuffer(rowHeadBuf_, batchRows_ * ROW_HEAD_BYTES); // 行头聚合：每批 batchRows 行 × 32B
}

// indices/status/temp 通用暂存缓冲初始化
__aicore__ inline void EngramFetchGradRailAlignedArch35::InitStatusTempBuffers(const EngramFetchGradTilingData* t)
{
    tpipe_->InitBuffer(indicesBuf_, IDX_BUF_BYTES); // perm 分片/counts 分块
    indicesBufElems_ = IDX_BUF_BYTES / sizeof(int32_t);
    indicesBufBytes_ = IDX_BUF_BYTES;

    uint32_t statusBytes =
        static_cast<uint32_t>((RAIL_STATUS_SLOT_NUM * STATE_OFFSET +
                               static_cast<uint64_t>(t->aivNum) * RAIL_STATUS_PER_CORE_BYTES + UB_ALIGN - 1) /
                              UB_ALIGN * UB_ALIGN);
    tpipe_->InitBuffer(statusBuf_, statusBytes);
    statusBufBytes_ = statusBytes;
    uint32_t coreArrayBytes = static_cast<uint32_t>(
        (((static_cast<uint64_t>(t->aivNum) * RAIL_I32_BYTES + UB_ALIGN - 1) / UB_ALIGN * UB_ALIGN) +
         static_cast<uint64_t>(t->aivNum) * RAIL_I32_BYTES + UB_ALIGN - 1) /
        UB_ALIGN * UB_ALIGN);
    uint32_t tempBytes =
        (statusBytes > ENTRY_BATCH_CAP * RAIL_I32_BYTES) ? statusBytes : ENTRY_BATCH_CAP * RAIL_I32_BYTES;
    if (tempBytes < coreArrayBytes) {
        tempBytes = coreArrayBytes;
    }
    tpipe_->InitBuffer(tempBuf_, tempBytes);
    tempBufBytes_ = tempBytes;
}

// unsort 行拷贝 ping/pong + F/S 流状态缓冲初始化
__aicore__ inline void EngramFetchGradRailAlignedArch35::InitUnsortFlowBuffers(const EngramFetchGradTilingData* t)
{
    tpipe_->InitBuffer(entryBuf_, ENTRY_BUF_BYTES); // unsort/行拷贝 ping
    tpipe_->InitBuffer(gradBuf_, GRAD_BUF_BYTES);   // unsort/行拷贝 pong
    const uint32_t unsortBatch = (hiddenBytes_ > 0) ? RowsPerTileBuffer() : 1U;
    uint32_t offBufBytes = (unsortBatch * sizeof(int64_t) + UB_ALIGN - 1) / UB_ALIGN * UB_ALIGN;
    tpipe_->InitBuffer(offBuf_, offBufBytes);
    // F 组流状态：F 核暂存计数（每槽滚动 staged；索引访问，无指针别名）
    flowBufBytes_ = static_cast<uint32_t>(
        (static_cast<uint64_t>(topo_.ranksPerSupernode) * (sizeof(int32_t)) + UB_ALIGN - 1) / UB_ALIGN * UB_ALIGN);
    tpipe_->InitBuffer(flowBuf_, flowBufBytes_);
    // S 核每目的流状态（统一发送）：SFLOW_SEG_NUM × 名下目的数 int32；目的统一编号 = owner 槽
    // [0,ranksPerSupernode) + 轨道槽 [ranksPerSupernode,W)，名下目的 = d mod sendCoreCnt == 本核；
    // 尾部每目的 ranksPerSupernode 个「rail 子段已发行数」游标（目的按目标超节点内各 dst 轮转分块发送）
    const uint32_t sDests = topo_.ranksPerSupernode + topo_.supernodeCnt;
    const uint32_t sCnt = (t->sendCoreCnt > 0U) ? t->sendCoreCnt : 1U;
    const uint32_t sDestsPerCore = (sDests + sCnt - 1U) / sCnt;
    const uint32_t sFlowInts = sDestsPerCore * (SFLOW_SEG_NUM + topo_.ranksPerSupernode);
    tpipe_->InitBuffer(sFlowBuf_, static_cast<uint32_t>(AlignUpUb(static_cast<int64_t>(sFlowInts) * RAIL_I32_BYTES)));
    // 惰性 Drain 簿记（跨轮持久）：名下每目的 × aivNum int32（该 F 核已发未 fence 行数）
    const uint32_t lazyInts = sDestsPerCore * ((t->aivNum > 0U) ? t->aivNum : 1U);
    tpipe_->InitBuffer(lazyBuf_, static_cast<uint32_t>(AlignUpUb(static_cast<int64_t>(lazyInts) * RAIL_I32_BYTES)));
}

// C 阶段缓冲尺寸（chunk 模式在 LoadTilingData 已算 uniqueEntryBytes_）
__aicore__ inline void EngramFetchGradRailAlignedArch35::CalcCPhaseBufSizes()
{
    if (chunkElems_ == 0U) {
        uint32_t inRowStride = static_cast<uint32_t>((hiddenBytes_ + UB_ALIGN - 1) / UB_ALIGN * UB_ALIGN);
        uint32_t maxByPong = Mc2Kernel::GRAD_PING_BYTES / inRowStride;
        if (maxByPong < 1U) {
            maxByPong = 1U;
        }
        if (maxByPong > gradSubBatch_) {
            maxByPong = gradSubBatch_;
        }
        uint32_t fp32RowStride =
            static_cast<uint32_t>((hiddenDim_ * sizeof(float) + UB_ALIGN - 1) / UB_ALIGN * UB_ALIGN);
        if (inputDtype_ != ENGRAM_DT_FLOAT) {
            if (inputDtype_ == outputDtype_) { // list 路径：整 tile 一次性 cast 暂存
                uint32_t listTileRows = Mc2Kernel::GRAD_PING_BYTES / 2U / inRowStride;
                if (listTileRows < 1U) {
                    listTileRows = 1U;
                }
                castBufBytes_ = static_cast<uint32_t>(
                    (static_cast<uint64_t>(hiddenDim_) * sizeof(float) * listTileRows + UB_ALIGN - 1) / UB_ALIGN *
                    UB_ALIGN);
            } else {
                castBufBytes_ = static_cast<uint32_t>(
                    (static_cast<uint64_t>(fp32RowStride) * maxByPong * 2U + UB_ALIGN - 1) / UB_ALIGN * UB_ALIGN);
            }
        } else {
            castBufBytes_ = 0U;
        }
        accumBufBytes_ = static_cast<uint32_t>(
            (static_cast<uint64_t>(fp32RowStride) * ACCUM_BUF_COPIES + UB_ALIGN - 1) / UB_ALIGN * UB_ALIGN);
        uniqueEntryBytes_ = FLUSH_CAST_HEAD_BYTES +
                            ((outputDtype_ != ENGRAM_DT_FLOAT) ?
                                 2U * static_cast<uint32_t>((hiddenDim_ * 2U + UB_ALIGN - 1) / UB_ALIGN * UB_ALIGN) :
                                 0U);
    }
}

// unsort/行拷贝事件 ID 预取
__aicore__ inline void EngramFetchGradRailAlignedArch35::InitEventIds()
{
    evMte2ToMte3_[0] = static_cast<int32_t>(tpipe_->FetchEventID(AscendC::HardEvent::MTE2_MTE3));
    evMte2ToMte3_[1] = static_cast<int32_t>(tpipe_->FetchEventID(AscendC::HardEvent::MTE2_MTE3));
    evMte3ToMte2_[0] = static_cast<int32_t>(tpipe_->FetchEventID(AscendC::HardEvent::MTE3_MTE2));
    evMte3ToMte2_[1] = static_cast<int32_t>(tpipe_->FetchEventID(AscendC::HardEvent::MTE3_MTE2));
    evCopy2To3_[0] = static_cast<int32_t>(tpipe_->FetchEventID(AscendC::HardEvent::MTE2_MTE3));
    evCopy2To3_[1] = static_cast<int32_t>(tpipe_->FetchEventID(AscendC::HardEvent::MTE2_MTE3));
    evCopy3To2_[0] = static_cast<int32_t>(tpipe_->FetchEventID(AscendC::HardEvent::MTE3_MTE2));
    evCopy3To2_[1] = static_cast<int32_t>(tpipe_->FetchEventID(AscendC::HardEvent::MTE3_MTE2));
}

__aicore__ inline void EngramFetchGradRailAlignedArch35::InitBuffers(const EngramFetchGradTilingData* t)
{
    InitCommBuffers();
    InitStatusTempBuffers(t);
    InitUnsortFlowBuffers(t);
    CalcCPhaseBufSizes();
    InitEventIds();
}

/// @brief kernel 初始化：解析平铺 rail ctx（与 tiling 双源校验，违例 trap）、装载 tiling、
///        初始化通信与 UB 缓冲
__aicore__ inline void EngramFetchGradRailAlignedArch35::Init(GM_ADDR commContext, GM_ADDR gradFetched, GM_ADDR perm,
                                                              GM_ADDR sendCounts, GM_ADDR recvCounts,
                                                              GM_ADDR recvLocalEntry, GM_ADDR numRecv,
                                                              GM_ADDR gradUniqueOut, GM_ADDR uniqueLocalEntryOut,
                                                              GM_ADDR numUniqueOut, GM_ADDR workspaceGM, TPipe* pipe,
                                                              const EngramFetchGradTilingData* tilingData)
{
    tpipe_ = pipe;
    gradFetchedGM_ = gradFetched;
    permGM_ = perm;
    sendCountsGM_ = sendCounts;
    recvCountsGM_ = recvCounts;
    recvLocalEntryGM_ = recvLocalEntry;
    numRecvGM_ = numRecv;
    gradUniqueOutGM_ = gradUniqueOut;
    uniqueLocalEntryOutGM_ = uniqueLocalEntryOut;
    numUniqueOutGM_ = numUniqueOut;
    workspaceGM_ = workspaceGM;
    aivId_ = AscendC::GetBlockIdx();
    totalBlocks_ = AscendC::GetBlockNum();

    ctxHead_ = reinterpret_cast<__gm__ EngramRailCtxHead*>(commContext);
    topo_ = MakeRailTopo(tilingData->ranksPerSupernode, tilingData->rankSize);
    // 双源校验：头部 C / 超节点数须与 tiling 推导一致，本地号/超节点号须落在 world 内
    uint32_t myLocal = ctxHead_->localId;
    uint32_t mySn = ctxHead_->supernodeId;
    uint32_t expectCnt = topo_.supernodeCnt;
    ascendc_assert(ctxHead_->ranksPerSupernode == topo_.ranksPerSupernode && ctxHead_->supernodeCnt == expectCnt &&
                       mySn * topo_.ranksPerSupernode + myLocal < tilingData->rankSize,
                   "rail ctx mismatch: C=%u(expect %u), snCnt=%u(expect %u), world=%u", ctxHead_->ranksPerSupernode,
                   topo_.ranksPerSupernode, ctxHead_->supernodeCnt, expectCnt, tilingData->rankSize);
    myGlobalRank_ = mySn * topo_.ranksPerSupernode + myLocal; // rank = sn×C + L（头部标量拼出）
    me_ = DecodeRank(topo_, myGlobalRank_);
    localWin_ = reinterpret_cast<GM_ADDR>(NodeWinAt(reinterpret_cast<GM_ADDR>(ctxHead_), myLocal)); // node 表自槽

    LoadTilingData(tilingData);
#if defined(ASCENDC_OOM) && ASCENDC_OOM == 1
    RegisterEngramWindows(reinterpret_cast<__gm__ uint64_t*>(commContext + RAIL_CTX_WIN_OFF), myLocal,
                          topo_.writerSlots, tilingData->commBufferSize);
#endif
    CalcWorkSpaceOffset(tilingData);
    InitBuffers(tilingData);

    // 三组边界：tiling 落表值（sendCoreCnt/fwdCoreCnt/ownerCoreCnt 与 aivNum 一致时优先）
    uint32_t tilingS = tilingData->sendCoreCnt;
    uint32_t tilingF = tilingData->fwdCoreCnt;
    uint32_t tilingO = tilingData->ownerCoreCnt;
    if (tilingS >= 1U && tilingO >= 1U && tilingS + tilingF + tilingO == totalBlocks_) {
        sendCoreEnd_ = tilingS;
        fwdCoreEnd_ = tilingS + tilingF;
    } else {
        sendCoreEnd_ = 0; // 触发 InitCoreGroups 兜底
    }
    uniqueScatter_.Init(aivId_, totalBlocks_, myGlobalRank_, tilingData->rankSize, numEntriesPerRank_, hiddenDim_,
                        hiddenBytes_, inputDtype_, outputDtype_, tpipe_, entryBuf_, gradBuf_, indicesBuf_, tempBuf_,
                        statusBuf_, castFp32Buf_, accumBuf_); // cast/accum 阶段 C 重绑后注入
    uniqueScatter_.SetChunkElems(chunkElems_);
}

// ═══════════════ barrier 两轮协议 ═══════════════
// 窗头 = (W+1)×32B：[0,C) 同伴槽、[C,W) 轨道槽、槽 W 为 epoch（跨调用单调计数）。
// 轮值编码 clr(c)=2c+1 / done(c)=2c+2，单调免清零；两个自槽（myL/mySn）永不置位，跳过。

// 调用收尾：向全部写者写 done 值（下一调用轮① 的等待目标），核 0 推 epoch 槽
__aicore__ inline void EngramFetchGradRailAlignedArch35::BarrierWriteCallDone(uint32_t doneVal)
{
    WriteWriterSlots(tpipe_, creditBuf_, hcomm_, topo_, me_, reinterpret_cast<GM_ADDR>(ctxHead_), aivId_, sendCoreEnd_,
                     counterScratchGM_, doneVal);
    if (aivId_ == 0) {
        Wr32(localWin_ + static_cast<uint64_t>(topo_.writerSlots) * STATE_OFFSET, static_cast<int32_t>(doneVal));
    }
    AscendC::SyncAll<true>();
}

// ═══════════════ 阶段 A ═══════════════

// GM 段清零（[r0, r1) 个 int32；DataCopyPad 兼容非 32B 对齐的尾块长度）
__aicore__ inline void EngramFetchGradRailAlignedArch35::ClearGmRange(GM_ADDR base, int64_t r0, int64_t r1)
{
    if (r1 <= r0) {
        return;
    }
    LocalTensor<int32_t> zero = tempBuf_.Get<int32_t>();
    AscendC::Duplicate<int32_t>(zero, 0, ENTRY_BATCH_CAP);
    SyncEv<AscendC::HardEvent::V_MTE3>();
    int64_t done = r0;
    while (done < r1) {
        int64_t n = r1 - done;
        if (n > ENTRY_BATCH_CAP) {
            n = ENTRY_BATCH_CAP;
        }
        GlobalTensor<int32_t> rangeGM;
        rangeGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(base + done * RAIL_I32_BYTES));
        // 尾块 n×4 字节非 32B 对齐时裸 DataCopy 会整块丢弃，须用 DataCopyPad
        AscendC::DataCopyParams cp{1U, static_cast<uint16_t>(n * RAIL_I32_BYTES), 0U, 0U};
        AscendC::DataCopyPad(rangeGM, zero, cp);
        done += n;
    }
    SyncEv<AscendC::HardEvent::MTE3_S>();
}

// 全核分片清 W 个收件区 96B 头（rail: supernodeCnt 格 + owner: ranksPerSupernode 格）、读池控制块、
// relay 三表与 flagScratch
__aicore__ inline void EngramFetchGradRailAlignedArch35::ClearRecvAreas()
{
    const uint32_t ranksPerSupernode = topo_.ranksPerSupernode;
    const uint64_t totalAreas = static_cast<uint64_t>(topo_.supernodeCnt) + ranksPerSupernode;
    LocalTensor<int32_t> zero = tempBuf_.Get<int32_t>();
    AscendC::Duplicate<int32_t>(zero, 0, RECV_AREA_HEAD / sizeof(int32_t));
    SyncEv<AscendC::HardEvent::V_MTE3>();
    for (uint64_t i = aivId_; i < totalAreas; i += totalBlocks_) {
        GM_ADDR area = nullptr;
        if (i < topo_.supernodeCnt) {
            area = RailArea(localWin_, win_, static_cast<uint32_t>(i));
        } else {
            area = OwnArea(localWin_, win_, static_cast<uint32_t>(i - topo_.supernodeCnt));
        }
        GlobalTensor<int32_t> headGM;
        headGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(area));
        AscendC::DataCopyParams headCp{1U, static_cast<uint16_t>(RECV_AREA_HEAD), 0U, 0U};
        AscendC::DataCopyPad(headGM, zero, headCp);
    }
    const int64_t poolInts = static_cast<int64_t>(totalAreas) * RecvPoolCtlBytes(totalBlocks_) / RAIL_I32_BYTES;
    int64_t per = (poolInts + totalBlocks_ - 1) / totalBlocks_;
    int64_t s0 = static_cast<int64_t>(aivId_) * per;
    int64_t s1 = (s0 + per > poolInts) ? poolInts : s0 + per;
    ClearGmRange(poolCtlGM_, s0, s1);
    const uint32_t fCnt = (fwdCoreEnd_ > sendCoreEnd_) ? (fwdCoreEnd_ - sendCoreEnd_) : 1U;
    const int64_t rawInts = static_cast<int64_t>(fCnt) * static_cast<int64_t>(ranksPerSupernode);
    const int64_t alignInts = (rawInts * RAIL_I32_BYTES + UB_ALIGN - 1) / UB_ALIGN * UB_ALIGN / RAIL_I32_BYTES;
    const int64_t ctlCnt = RAIL_RELAY_CTL_TABLES * alignInts;
    per = (ctlCnt + totalBlocks_ - 1) / totalBlocks_;
    s0 = static_cast<int64_t>(aivId_) * per;
    s1 = (s0 + per > ctlCnt) ? ctlCnt : s0 + per;
    ClearGmRange(relayStagedGM_, s0, s1);
    if (aivId_ == 0) {
        // flagScratch：[0]=collectedCount 汇总，[1]=S ΣwriteCnt，[2]=F Σstaged（后两者为 AtomicAdd 目标）
        ClearGmRange(flagScratchGM_, 0, RAIL_FLAG_AREA_BYTES / RAIL_I32_BYTES);
    }
}

// 并行两遍前缀（segCount/coreStart 作 scratch）：counts[p] 源（int32 紧排），prefix[r] 目的
template <bool Send>
__aicore__ inline void EngramFetchGradRailAlignedArch35::BuildCountPrefix(int64_t expectedRows)
{
    GM_ADDR counts = Send ? sendCountsGM_ : recvCountsGM_;
    GM_ADDR prefix = Send ? sendPrefixGM_ : recvPrefixGM_;
    constexpr uint32_t stride = Send ? RAIL_SEND_CNT_STRIDE : RAIL_I32_BYTES;
    int64_t world = static_cast<int64_t>(topo_.world);
    int64_t per = (world + totalBlocks_ - 1) / totalBlocks_;
    int64_t r0 = static_cast<int64_t>(aivId_) * per;
    int64_t r1 = (r0 + per > world) ? world : r0 + per;
    if (r0 >= world) {
        r0 = world; // 空段不可早退：SyncAll 要求全核到达，早退会让其余核永久等待
        r1 = world;
    }
    // pass1：段内和
    int64_t segSum = 0;
    for (int64_t r = r0; r < r1; ++r) {
        const int32_t count = Rd32(counts + r * stride);
        segSum += count;
        CheckEngramCountPrefix(count, segSum, INT32_MAX);
    }
    Wr32(segCountGM_ + aivId_ * RAIL_I32_BYTES, static_cast<int32_t>(segSum)); // 空段写 0（核0 pass2 读全核段和）
    AscendC::SyncAll<true>();
    // pass2：核0 算段偏移
    if (aivId_ == 0) {
        int64_t base = 0;
        for (uint32_t c = 0; c < totalBlocks_; ++c) {
            Wr32(coreStartGM_ + c * RAIL_I32_BYTES, static_cast<int32_t>(base));
            base += Rd32(segCountGM_ + c * RAIL_I32_BYTES);
            CheckEngramReceiveRows(base, INT32_MAX);
        }
        CheckEngramRowTotal(base, expectedRows);
    }
    AscendC::SyncAll<true>();
    // pass3：段内前缀落表
    int64_t base = Rd32(coreStartGM_ + aivId_ * RAIL_I32_BYTES);
    // 逐条 Wr32：连续复用同一 creditBuf_ 时需尾部反向同步，防 MTE3 积压下源字未读走致前缀错表
    for (int64_t r = r0; r < r1; ++r) {
        Wr32(prefix + r * RAIL_I32_BYTES, static_cast<int32_t>(base));
        base += Rd32(counts + r * stride);
    }
    // 仅发送前缀数组分配了存放末尾总数的槽位。
    if constexpr (Send) {
        if (r0 < world && r1 == world) {
            Wr32(prefix + world * RAIL_I32_BYTES, static_cast<int32_t>(base));
        }
    }
}

// 每行 dst 伴随：二分 sendPrefix + 区间 Duplicate 填充
__aicore__ inline void EngramFetchGradRailAlignedArch35::MarkOwnerSorted()
{
    int64_t per = (numTokens_ + totalBlocks_ - 1) / totalBlocks_;
    int64_t start = static_cast<int64_t>(aivId_) * per;
    int64_t end = (start + per > numTokens_) ? numTokens_ : start + per;
    if (start >= end) {
        return;
    }
    int64_t world = static_cast<int64_t>(topo_.world);
    LocalTensor<int32_t> fill = tempBuf_.Get<int32_t>();
    int64_t row = start;
    while (row < end) {
        // 二分：最大 r 使 sendPrefix[r] <= row
        int64_t lo = 0;
        int64_t hi = world - 1;
        while (lo < hi) {
            int64_t mid = (lo + hi + 1) / 2;
            if (static_cast<int64_t>(Rd32(sendPrefixGM_ + mid * RAIL_I32_BYTES)) <= row) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        int64_t dst = lo;
        int64_t segEnd = Rd32(sendPrefixGM_ + (dst + 1) * RAIL_I32_BYTES);
        if (segEnd > end) {
            segEnd = end;
        }
        int64_t n = segEnd - row;
        // 分块填充 + DataCopyPad：兼容非 32B 对齐长度/地址，且 Duplicate 长度受 tempBuf 容量约束
        GlobalTensor<int32_t> outGM;
        outGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ownerSortedGM_ + row * RAIL_I32_BYTES));
        int64_t done = 0;
        while (done < n) {
            int64_t m = n - done;
            if (m > static_cast<int64_t>(ENTRY_BATCH_CAP)) {
                m = ENTRY_BATCH_CAP;
            }
            AscendC::Duplicate<int32_t>(fill, static_cast<int32_t>(dst), static_cast<int32_t>(m));
            SyncEv<AscendC::HardEvent::V_MTE3>();
            AscendC::DataCopyParams cp{1U, static_cast<uint16_t>(m * RAIL_I32_BYTES), 0U, 0U};
            AscendC::DataCopyPad(outGM[static_cast<uint32_t>(done)], fill, cp);
            SyncEv<AscendC::HardEvent::MTE3_S>();
            done += m;
        }
        row = segEnd;
    }
}

// 条带扫描：ownerSorted 按 dst 升序分条带落 strip 表，返回条带数
__aicore__ inline uint32_t EngramFetchGradRailAlignedArch35::ScanStrips(int64_t start, int64_t end, GM_ADDR strip)
{
    GlobalTensor<int32_t> ownGM;
    ownGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ownerSortedGM_));
    LocalTensor<int32_t> chunk = indicesBuf_.Get<int32_t>();
    uint32_t runCnt = 0;
    int32_t curDst = -1;
    int64_t runStart = start;
    int64_t runLen = 0;
    int64_t pos = start;
    while (pos < end) {
        int64_t n = end - pos;
        if (n > indicesBufElems_) {
            n = indicesBufElems_;
        }
        AscendC::DataCopyExtParams cp{1U, static_cast<uint32_t>(n * RAIL_I32_BYTES), 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
        AscendC::DataCopyPad(chunk, ownGM[static_cast<uint32_t>(pos)], cp, pad);
        SyncEv<AscendC::HardEvent::MTE2_S>();
        for (int64_t j = 0; j < n; ++j) {
            int32_t dst = chunk.GetValue(static_cast<int32_t>(j));
            if (dst != curDst) {
                // dst 升序不变量（每收件区恰一任务的前提）：回退即 fail-fast，防静默丢行
                ascendc_assert(curDst < 0 || dst > curDst,
                               "rail ownerSorted not ascending: core=%u row=%lld dst=%d prev=%d", aivId_,
                               static_cast<int64_t>(pos + j), dst, curDst);
                if (curDst >= 0) { // 上一段出条带
                    EmitStripRun(tpipe_, creditBuf_, strip, runCnt, curDst, runStart, runLen);
                }
                curDst = dst;
                runStart = pos + j;
                runLen = 0;
            }
            runLen++;
        }
        pos += n;
    }
    if (curDst >= 0) {
        EmitStripRun(tpipe_, creditBuf_, strip, runCnt, curDst, runStart, runLen);
    }
    return runCnt;
}

__aicore__ inline void EngramFetchGradRailAlignedArch35::BucketClassify()
{
    int64_t per = (numTokens_ + totalBlocks_ - 1) / totalBlocks_;
    int64_t start = static_cast<int64_t>(aivId_) * per;
    int64_t end = (start + per > numTokens_) ? numTokens_ : start + per;
    if (start >= end) {
        Wr32(segCountsGM_ + (1 + aivId_) * RAIL_I32_BYTES, 0);
        return;
    }
    GM_ADDR strip = stripsGM_ + static_cast<uint64_t>(aivId_) * stripCap_ * RAIL_STRIP_ENT_BYTES;
    uint32_t runCnt = ScanStrips(start, end, strip);
    Wr32(segCountsGM_ + (1 + aivId_) * RAIL_I32_BYTES, static_cast<int32_t>(runCnt));
}

// S0 合并：同 dst 相邻段合并为单一任务（write/done 计数为每 (src→dst) 流唯一，双写互相覆盖）
// 任务表项 (kind, dstRank, startRow, rowCount)；LOCAL 任务保留（O 组取数，S 组跳过）
__aicore__ inline void EngramFetchGradRailAlignedArch35::MergeSegmentsBySGroup()
{
    if (aivId_ != 0) {
        return;
    }
    int32_t curDst = -1;
    int64_t runStart = 0;
    int64_t runLen = 0;
    uint32_t taskCnt = 0;
    for (uint32_t c = 0; c < totalBlocks_; ++c) {
        int32_t cnt = Rd32(segCountsGM_ + (1 + c) * RAIL_I32_BYTES);
        for (int32_t i = 0; i < cnt; ++i) {
            // bypass 读（跨核可见性同因）
            GM_ADDR seg = stripsGM_ + static_cast<uint64_t>(c) * stripCap_ * RAIL_STRIP_ENT_BYTES +
                          static_cast<uint32_t>(i) * RAIL_STRIP_ENT_BYTES;
            int32_t dst = Rd32(seg);
            int32_t st = Rd32(seg + RAIL_STRIP_START_OFF);
            int32_t len = Rd32(seg + RAIL_STRIP_LEN_OFF);
            if (curDst >= 0 && AreaKeyOf(topo_, me_, dst) == AreaKeyOf(topo_, me_, curDst) &&
                static_cast<int64_t>(st) == runStart + runLen) {
                runLen += len; // 同收件区且行连续 → 拼接为一个任务
            } else {
                EmitMergedTask(tpipe_, creditBuf_, topo_, me_, taskTableGM_, curDst, runStart, runLen, taskCnt);
                curDst = dst;
                runStart = st;
                runLen = len;
            }
        }
    }
    EmitMergedTask(tpipe_, creditBuf_, topo_, me_, taskTableGM_, curDst, runStart, runLen, taskCnt);
    Wr32(segCountsGM_, static_cast<int32_t>(taskCnt));
}

// ═══════════════ 阶段 A：Unsort（行搬移经 WinLocalCopy） ═══════════════

__aicore__ inline uint32_t EngramFetchGradRailAlignedArch35::LoadGradChunk(int64_t pos, int64_t end,
                                                                           LocalTensor<uint8_t>& buf, int32_t bufIdx,
                                                                           LocalTensor<int32_t>& idxUb,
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
    permGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(permGM_));
    AscendC::DataCopyExtParams cpParams{1U, static_cast<uint32_t>(n * sizeof(int32_t)), 0U, 0U, 0U};
    AscendC::DataCopyPadExtParams<int32_t> cpPad{false, 0, 0, 0};
    AscendC::DataCopyPad(idxUb, permGM[static_cast<uint32_t>(pos)], cpParams, cpPad);
    SyncEv<AscendC::HardEvent::MTE2_S>();

    GlobalTensor<uint8_t> srcGm;
    srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(gradFetchedGM_));
    AscendC::DataCopyPadExtParams<uint8_t> gPad{false, 0, 0, 0};
    uint32_t hiddenBytes32 = static_cast<uint32_t>(hiddenBytes_);
    LocalTensor<int64_t> offUb = offBuf_.Get<int64_t>();
    AscendC::Cast<int64_t, int32_t>(offUb, idxUb, AscendC::RoundMode::CAST_NONE, static_cast<int32_t>(n));
    AscendC::Muls<int64_t>(offUb, offUb, hiddenBytes_, static_cast<int32_t>(n));
    SyncEv<AscendC::HardEvent::V_S>();
    // 行布局 = [32B 行头 | 数据]，行距 win_.rowStride：S 核直接从 gradSorted 整行 WJE（免 UB 拼块）。
    // 行头 dst：gradSorted 按 dst 升序、sendPrefix 单调 → 段界顺序推进，每行 O(1)
    const uint32_t strideWords = win_.rowStride / RAIL_I32_BYTES;
    LocalTensor<int32_t> rowHeader = buf.ReinterpretCast<int32_t>(); // 行头字视图：按 strideWords 定位每行 32B 行头
    int32_t dst = 0;
    int64_t segEnd = Rd32(sendPrefixGM_ + RAIL_I32_BYTES);
    while (segEnd <= pos) {
        segEnd = Rd32(sendPrefixGM_ + (static_cast<uint64_t>(++dst) + 1U) * RAIL_I32_BYTES);
    }
    int64_t segStart = Rd32(sendPrefixGM_ + static_cast<uint64_t>(dst) * RAIL_I32_BYTES);
    for (uint32_t j = 0; j < n; ++j) {
        while (pos + j >= segEnd) {
            segStart = segEnd;
            segEnd = Rd32(sendPrefixGM_ + (static_cast<uint64_t>(++dst) + 1U) * RAIL_I32_BYTES);
        }
        int64_t srcOff = offUb.GetValue(j);
        AscendC::DataCopyExtParams gParams{1U, hiddenBytes32, 0U, 0U, 0U};
        AscendC::DataCopyPad(buf[static_cast<uint64_t>(j) * win_.rowStride + ROW_HEAD_BYTES], srcGm[srcOff], gParams,
                             gPad);
        // 行头：dst / src / 流内序号（接收侧按序号落位，不依赖到达顺序）
        const int32_t headerWordIdx = static_cast<int32_t>(j * strideWords); // 本行行头在 rowHeader 中的字下标
        rowHeader.SetValue(headerWordIdx, dst);
        rowHeader.SetValue(headerWordIdx + RAIL_ROWHEAD_SRC_IDX, static_cast<int32_t>(myGlobalRank_));
        rowHeader.SetValue(headerWordIdx + RAIL_ROWHEAD_SEQ_IDX, static_cast<int32_t>(pos + j - segStart));
    }
    SyncEv<AscendC::HardEvent::S_MTE3>();
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(evMte2ToMte3_[bufIdx]);
    return n;
}

__aicore__ inline void EngramFetchGradRailAlignedArch35::StoreGradChunk(int64_t base, uint32_t count,
                                                                        LocalTensor<uint8_t>& buf, int32_t bufIdx)
{
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(evMte2ToMte3_[bufIdx]);
    GlobalTensor<uint8_t> dstGm;
    dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(gradSortedGM_));
    uint64_t dstOff = static_cast<uint64_t>(base) * static_cast<uint64_t>(win_.rowStride);
    uint64_t totalBytes = static_cast<uint64_t>(count) * static_cast<uint64_t>(win_.rowStride);
    uint64_t srcOff = 0;
    while (totalBytes > 0) {
        uint32_t chunkBytes = (totalBytes > MAX_BLOCK_BYTES) ? MAX_BLOCK_BYTES : static_cast<uint32_t>(totalBytes);
        AscendC::DataCopyExtParams sParams{1U, chunkBytes, 0U, 0U, 0U};
        AscendC::DataCopyPad(dstGm[dstOff + srcOff], buf[srcOff], sParams);
        srcOff += chunkBytes;
        totalBytes -= chunkBytes;
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(evMte3ToMte2_[bufIdx]);
}

// 非 32B 对齐 / 超 tile 行路径：run-length 合并 + WinLocalCopy 逐段
__aicore__ inline void EngramFetchGradRailAlignedArch35::UnsortGradRailByRuns(int64_t start, int64_t end)
{
    LocalTensor<int32_t> idxUb = indicesBuf_.Get<int32_t>();
    int32_t dst = 0;
    int64_t segEnd = Rd32(sendPrefixGM_ + RAIL_I32_BYTES);
    while (segEnd <= start) {
        segEnd = Rd32(sendPrefixGM_ + (static_cast<uint64_t>(++dst) + 1U) * RAIL_I32_BYTES);
    }
    int64_t segStart = Rd32(sendPrefixGM_ + static_cast<uint64_t>(dst) * RAIL_I32_BYTES);
    int64_t pos = start;
    while (pos < end) {
        uint32_t batch = static_cast<uint32_t>(end - pos);
        if (batch > indicesBufElems_) {
            batch = indicesBufElems_;
        }
        GlobalTensor<int32_t> permGM;
        permGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(permGM_));
        AscendC::DataCopyExtParams cpParams{1U, static_cast<uint32_t>(batch * sizeof(int32_t)), 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<int32_t> cpPad{false, 0, 0, 0};
        AscendC::DataCopyPad(idxUb, permGM[static_cast<uint32_t>(pos)], cpParams, cpPad);
        SyncEv<AscendC::HardEvent::MTE2_S>();
        uint32_t j = 0;
        while (j < batch) {
            int32_t runStartIdx = idxUb.GetValue(static_cast<int32_t>(j));
            uint32_t runLen = 1;
            while (j + runLen < batch) {
                int32_t nextIdx = idxUb.GetValue(static_cast<int32_t>(j + runLen));
                if (nextIdx == runStartIdx + static_cast<int32_t>(runLen)) {
                    runLen++;
                } else {
                    break;
                }
            }
            for (uint32_t r = 0; r < runLen; ++r) {
                const int64_t row = pos + j + r;
                while (row >= segEnd) {
                    segStart = segEnd;
                    segEnd = Rd32(sendPrefixGM_ + (static_cast<uint64_t>(++dst) + 1U) * RAIL_I32_BYTES);
                }
                GM_ADDR src = gradFetchedGM_ + static_cast<uint64_t>(runStartIdx + r) * hiddenBytes_;
                GM_ADDR dstRow = gradSortedGM_ + static_cast<uint64_t>(row) * win_.rowStride;
                Wr32(dstRow, dst);
                Wr32(dstRow + RAIL_ROWHEAD_SRC_OFF, static_cast<int32_t>(myGlobalRank_));
                Wr32(dstRow + RAIL_ROWHEAD_SEQ_OFF, static_cast<int32_t>(row - segStart));
                WinLocalCopy(dstRow + ROW_HEAD_BYTES, src, hiddenBytes_, tpipe_, entryBuf_.Get<uint8_t>(),
                             gradBuf_.Get<uint8_t>(), evCopy2To3_, evCopy3To2_);
            }
            j += runLen;
        }
        pos += batch;
    }
}

// 对齐路径收尾：最后一块落盘 + 双缓冲事件排空
__aicore__ inline void EngramFetchGradRailAlignedArch35::FlushGradPingPong(int64_t base0, uint32_t n0, int32_t curBuf,
                                                                           LocalTensor<uint8_t>& buf0,
                                                                           LocalTensor<uint8_t>& buf1,
                                                                           bool (&stored)[PING_PONG_BUFS])
{
    StoreGradChunk(base0, n0, PingPongBuf(curBuf, buf0, buf1), curBuf);
    stored[curBuf] = true;
    for (int32_t b = 0; b < static_cast<int32_t>(PING_PONG_BUFS); ++b) {
        if (stored[b]) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evMte3ToMte2_[b]);
        }
    }
}

__aicore__ inline void EngramFetchGradRailAlignedArch35::UnsortGradRail()
{
    const int64_t totalPerCore = (numTokens_ + static_cast<int64_t>(totalBlocks_) - 1) / totalBlocks_;
    const int64_t start = static_cast<int64_t>(aivId_) * totalPerCore;
    const int64_t end = (start + totalPerCore > numTokens_) ? numTokens_ : start + totalPerCore;
    if (start >= end) {
        return;
    }
    // 行宽非 32B 对齐或超 tile：无法整块拼行，走 run-length 合并 + 逐段拷贝
    if (static_cast<uint64_t>(hiddenBytes_) % UB_ALIGN != 0U || static_cast<uint64_t>(hiddenBytes_) > tileBytes_) {
        UnsortGradRailByRuns(start, end);
        return;
    }

    // 对齐路径：Load/Store 乒乓
    const uint32_t tokensPerBuf = RowsPerTileBuffer();
    LocalTensor<uint8_t> buf0 = entryBuf_.Get<uint8_t>();
    LocalTensor<uint8_t> buf1 = gradBuf_.Get<uint8_t>();
    LocalTensor<int32_t> idxUb = indicesBuf_.Get<int32_t>();
    int32_t curBuf = 0;
    int64_t pos = start;
    int64_t base0 = start;
    uint32_t n0 = LoadGradChunk(pos, end, buf0, curBuf, idxUb, tokensPerBuf);
    pos += n0;
    bool stored[PING_PONG_BUFS] = {false, false};
    while (pos < end) {
        const int32_t nxtBuf = 1 - curBuf;
        if (stored[nxtBuf]) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evMte3ToMte2_[nxtBuf]);
        }
        const uint32_t n1 = LoadGradChunk(pos, end, PingPongBuf(nxtBuf, buf0, buf1), nxtBuf, idxUb, tokensPerBuf);
        pos += n1;
        StoreGradChunk(base0, n0, PingPongBuf(curBuf, buf0, buf1), curBuf);
        stored[curBuf] = true;
        base0 += n0;
        curBuf = nxtBuf;
        n0 = n1;
    }
    FlushGradPingPong(base0, n0, curBuf, buf0, buf1, stored);
}

// ═══════════════ 阶段 B ═══════════════

// ── S 核统一发送：目的 → 属主 S 核固定映射（d ∈ [0, dests)：d<C 为 owner 同伴槽，
//    其余为轨道槽；属主 = d mod sendCoreCnt），该对端全部远程写同核同流（每通道单生产者）。
//    轮转推进，信用满/暂存空的目的让位；在途字节攒够后再 Drain（WriteNbi 非阻塞取源）。

// 本核进度码写入 segCountGM_[aivId]（S 核终值 0，F/O 核终值为收集游标）
__aicore__ inline void EngramFetchGradRailAlignedArch35::WriteCoreProgress(int32_t code)
{
    Wr32(segCountGM_ + static_cast<uint64_t>(aivId_) * RAIL_I32_BYTES, code);
}

// 从 sflow 装载目的 k 的流状态（本端 writeCnt / 对端 read 计数）
__aicore__ inline void EngramFetchGradRailAlignedArch35::LoadDestSender(RowSender& sender,
                                                                        const LocalTensor<int32_t>& sflow,
                                                                        uint32_t myDests, uint32_t k)
{
    sender.Init(hcomm_, counterScratchGM_ + static_cast<uint64_t>(aivId_) * UB_ALIGN, tpipe_, creditBuf_.Get<int32_t>(),
                win_, aivId_, myGlobalRank_,
                static_cast<uint32_t>(sflow.GetValue(SflowSlot(SFLOW_SEG_FLOW_W, myDests, k))),
                sflow.GetValue(SflowSlot(SFLOW_SEG_FLOW_R, myDests, k)));
}

// 本核目的状态表初始化 + 任务表登记，返回未完结目的数（自槽空置不计）
__aicore__ inline uint32_t EngramFetchGradRailAlignedArch35::InitSflowTaskTable(LocalTensor<int32_t>& sflow,
                                                                                uint32_t myDests, int32_t taskCnt,
                                                                                uint32_t sCoreIdx, uint32_t sCoreCnt,
                                                                                uint32_t ranksPerSupernode,
                                                                                uint32_t dests)
{
    // 本核目的状态（UB 紧凑布局，各 myDests 项）：flowW | flowR | taskIdx（−1 无任务；0 是合法任务号
    // 不可作哨兵）| ownOff（正向复用）| ownSent | fin | pendBytes | rr；尾部每目的 ranksPerSupernode 个轨道子段游标
    for (uint32_t i = 0; i < myDests * (SFLOW_SEG_NUM + ranksPerSupernode); ++i) {
        sflow.SetValue(static_cast<int32_t>(i), 0);
    }
    for (uint32_t k = 0; k < myDests; ++k) {
        sflow.SetValue(SflowSlot(SFLOW_SEG_TASK_IDX, myDests, k), -1);
    }
    uint32_t unfinished = 0;
    for (uint32_t k = 0; k < myDests; ++k) {
        const uint32_t dIdx = sCoreIdx + k * sCoreCnt;
        const bool selfSlot = (dIdx < ranksPerSupernode && dIdx == me_.local) ||
                              (dIdx >= ranksPerSupernode && dIdx == ranksPerSupernode + me_.supernode);
        if (selfSlot) {
            sflow.SetValue(SflowSlot(SFLOW_SEG_FIN, myDests, k), 1); // 自槽空置：直接标记完结
        } else {
            unfinished++;
        }
    }
    // 任务 → 统一目的编号 → 属主核登记（任务按收件区合并，每目的 ≤ 1 任务）
    for (int32_t taskIdx = 0; taskIdx < taskCnt; ++taskIdx) {
        GM_ADDR taskG = taskTableGM_ + static_cast<uint64_t>(taskIdx) * RAIL_TASK_ENT_BYTES;
        const int32_t kindV = Rd32(taskG); // bypass 读：裸标量读命中本核 L1 陈旧行
        const uint32_t dst = static_cast<uint32_t>(Rd32(taskG + RAIL_TASK_DST_OFF));
        const RankCoord d = DecodeRank(topo_, dst);
        uint32_t dIdx = 0;
        if (static_cast<BucketKind>(kindV) == BUCKET_DIRECT) {
            dIdx = d.local; // 同伴卡 → owner 槽
        } else {
            dIdx = ranksPerSupernode + d.supernode; // 轨道槽（LOCAL 落自槽，跳过）
        }
        // dst 非法时 dIdx 越界，越界写会腐蚀 sflow 邻域 UB 且行静默丢失
        if (dIdx < dests && dIdx % sCoreCnt == sCoreIdx) {
            const int32_t regSlot = SflowSlot(SFLOW_SEG_TASK_IDX, myDests, dIdx / sCoreCnt);
            const int32_t prev = sflow.GetValue(regSlot);
            // 同区第二任务 = 条带碎片化：覆盖注册会静默丢行（本地桶例外，O 组直读全表）
            ascendc_assert(prev < 0 || static_cast<BucketKind>(kindV) == BUCKET_LOCAL,
                           "rail fragmented tasks on dest %u: task=%d shadows prev=%d, rows lost", dIdx, taskIdx, prev);
            sflow.SetValue(regSlot, taskIdx);
        }
    }
    return unfinished;
}

// 目的 →（通道, 对端收件区）：owner 槽 L' 写同伴 owner 区[myL]；轨道槽 sn' 写轨道对端 rail 区[mySn]
__aicore__ inline void EngramFetchGradRailAlignedArch35::DestAddrOf(uint32_t dIdx, uint64_t& handle, GM_ADDR& area)
{
    GM_ADDR ctxBase = reinterpret_cast<GM_ADDR>(ctxHead_);
    handle = NodeChannelAt(ctxBase, dIdx);
    if (dIdx < topo_.ranksPerSupernode) {
        area = reinterpret_cast<GM_ADDR>(NodeWinAt(ctxBase, dIdx)) + win_.ownBase +
               static_cast<uint64_t>(me_.local) * win_.areaSize;
    } else {
        area = reinterpret_cast<GM_ADDR>(NodeWinAt(ctxBase, dIdx)) + win_.railBase +
               static_cast<uint64_t>(me_.supernode) * win_.areaSize;
    }
}

// 自有桶行从 gradSorted 整行直发，每轮每目的至多一批（≤ S_STAGE_FLUSH_SLOTS×batchRows 行且 ≤ 信用窗）。
// 同超节点目的：任务区间连续，从已发偏移起发。
// 轨道目的：任务区间按目标超节点内各 dst 的 sendPrefix 分成 C 个子段，轮转各发 flushRows/C 行——
// 接收侧各 owner 的 relay 行随 rail 全程均匀到达，末尾不再有整段 relay 串行拖尾。
// 信用不足即发起异步信用读并让位，剩余行留到后续轮次：同核名下其它目的（含 relay 排空）不因
// 本目的信用滞后而停摆，反向全互联下也不会形成跨卡环等。
__aicore__ inline void EngramFetchGradRailAlignedArch35::TryFlushOwnRows(RowSender& sender, uint64_t handle,
                                                                         GM_ADDR area, LocalTensor<int32_t>& sflow,
                                                                         uint32_t k, uint32_t myDests, uint32_t dIdx,
                                                                         uint32_t ranksPerSupernode, int64_t taskStart,
                                                                         int64_t taskRows, bool& sent)
{
    const uint32_t subCnt = (dIdx >= ranksPerSupernode) ? ranksPerSupernode : 0U;
    const uint32_t flushCap = S_STAGE_FLUSH_SLOTS * batchRows_;
    const uint32_t flushRows = (flushCap < sender.NumRows()) ? flushCap : sender.NumRows();
    const int32_t sentSlot = SflowSlot(SFLOW_SEG_OWN_SENT, myDests, k);
    const int32_t rrSlot = SflowSlot(SFLOW_SEG_RR, myDests, k);
    const int32_t subBase = static_cast<int32_t>(SFLOW_SEG_NUM * myDests + static_cast<int32_t>(k * subCnt));
    const int64_t taskEnd = taskStart + taskRows;
    int64_t sentAll = sflow.GetValue(sentSlot);
    if (sentAll >= taskRows) {
        return;
    }
    GM_ADDR src = nullptr;
    uint32_t n = 0U;
    int32_t subIdx = -1; // 本批所属轨道子段（-1：同超节点目的，连续区间）
    if (subCnt == 0U) {
        const int64_t remain = taskRows - sentAll;
        n = static_cast<uint32_t>((remain > static_cast<int64_t>(flushRows)) ? flushRows : remain);
        src = gradSortedGM_ + static_cast<uint64_t>(taskStart + sentAll) * win_.rowStride;
    } else {
        const uint32_t chunk = (flushRows / subCnt > 0U) ? flushRows / subCnt : 1U;
        const uint32_t supernode = dIdx - ranksPerSupernode;
        const uint32_t rr = static_cast<uint32_t>(sflow.GetValue(rrSlot));
        for (uint32_t i = 0; i < subCnt && n == 0U; ++i) {
            const uint32_t local = (rr + i) % subCnt;
            const uint32_t dstRank = supernode * subCnt + local;
            const int64_t segStart = Rd32(sendPrefixGM_ + static_cast<uint64_t>(dstRank) * RAIL_I32_BYTES);
            const int64_t segEnd = Rd32(sendPrefixGM_ + static_cast<uint64_t>(dstRank + 1U) * RAIL_I32_BYTES);
            const int64_t lo = (segStart > taskStart) ? segStart : taskStart;
            const int64_t hi = (segEnd < taskEnd) ? segEnd : taskEnd;
            const int64_t subSent = sflow.GetValue(subBase + static_cast<int32_t>(local));
            if (lo + subSent >= hi) {
                continue; // 该子段已发完
            }
            const int64_t remain = hi - lo - subSent;
            n = static_cast<uint32_t>((remain > static_cast<int64_t>(chunk)) ? chunk : remain);
            src = gradSortedGM_ + static_cast<uint64_t>(lo + subSent) * win_.rowStride;
            subIdx = static_cast<int32_t>(local);
        }
        if (n == 0U) {
            return;
        }
    }
    if (!sender.HasCredit(n)) {
        sender.AskCredit(handle, area); // 异步信用读，先转其它目的
        return;
    }
    sender.SendBatch(handle, area, src, n);
    sentAll += n;
    sflow.SetValue(sentSlot, static_cast<int32_t>(sentAll));
    if (subIdx >= 0) { // 游标只在行真正发出后推进（信用让位时不得跳段）
        sflow.SetValue(subBase + subIdx, sflow.GetValue(subBase + subIdx) + static_cast<int32_t>(n));
        sflow.SetValue(rrSlot, (subIdx + 1) % static_cast<int32_t>(subCnt));
    }
    sent = true;
}

// 惰性 Drain：在途字节跨轮累计，仅在「累计达阈值」「某 F 环将满」或「全部 F EOF」时排空一次，
// 避免每轮一次 fence 把远程写流水串行化。relayDrained 只在 Drain 之后推进，F 据此判断源环行
// 可复写，因此写落地前源环行不会被复写。
__aicore__ inline void EngramFetchGradRailAlignedArch35::FlushRelayDrain(RowSender& sender, uint64_t handle,
                                                                         LocalTensor<int32_t>& lazy, int32_t lazyBase,
                                                                         uint32_t fCoreCnt, uint32_t dIdx,
                                                                         int32_t& pendBytes)
{
    if (pendBytes <= 0) {
        return;
    }
    sender.DrainChannel(handle); // 唯一排空点：此后源环行才允许被 F 复写
    for (uint32_t f = 0; f < fCoreCnt; ++f) {
        const int32_t lazyIdx = lazyBase + static_cast<int32_t>(f);
        const int32_t add = lazy.GetValue(lazyIdx);
        if (add == 0) {
            continue;
        }
        const uint64_t idx = RelayCtlIdx(f, dIdx);
        Wr32(relayDrainedGM_ + idx * RAIL_I32_BYTES, Rd32(relayDrainedGM_ + idx * RAIL_I32_BYTES) + add);
        lazy.SetValue(lazyIdx, 0);
    }
    pendBytes = 0;
}

// 把 F 核 f 已备的行 [drained, staged) 从暂存环发向属主：单批 ≤ 环尾余量且 ≤ 信用窗，信用不足即让位
__aicore__ inline void EngramFetchGradRailAlignedArch35::DrainRelayRows(RowSender& sender, uint64_t handle,
                                                                        GM_ADDR area, uint32_t f, int32_t staged,
                                                                        int32_t drained, LocalTensor<int32_t>& lazy,
                                                                        int32_t lazyBase, uint32_t fCoreCnt,
                                                                        uint32_t dIdx, int32_t& pendBytes, bool& sent)
{
    const uint32_t relayRingRows = RelayRingRows();
    const uint64_t idx = RelayCtlIdx(f, dIdx);
    const int32_t lazyIdx = lazyBase + static_cast<int32_t>(f);
    while (drained < staged) {
        uint32_t run = static_cast<uint32_t>(staged - drained);
        const uint32_t ringPos = static_cast<uint32_t>(drained) % relayRingRows;
        const uint32_t fit = relayRingRows - ringPos; // 源环不跨尾
        if (run > fit) {
            run = fit;
        }
        if (run > sender.NumRows()) {
            run = sender.NumRows(); // 单批不超信用窗，否则 HasCredit 永假
        }
        if (!sender.HasCredit(run)) {
            sender.AskCredit(handle, area);
            break; // 信用不足：先转其它目的/其它 F 核
        }
        GM_ADDR src = relayGM_ + idx * relayRingRows * win_.rowStride + static_cast<uint64_t>(ringPos) * win_.rowStride;
        sender.SendBatch(handle, area, src, run);
        drained += static_cast<int32_t>(run);
        lazy.SetValue(lazyIdx, lazy.GetValue(lazyIdx) + static_cast<int32_t>(run));
        pendBytes += static_cast<int32_t>(run) * static_cast<int32_t>(win_.rowStride);
        sent = true;
        if (pendBytes >= static_cast<int32_t>(LAZY_DRAIN_BYTES)) {
            FlushRelayDrain(sender, handle, lazy, lazyBase, fCoreCnt, dIdx, pendBytes);
        }
        staged = Rd32(relayStagedGM_ + idx * RAIL_I32_BYTES); // 消费中 F 可能续备
    }
}

// 完结判定：自有行发完 + 全部 F 核 EOF + 暂存排空（轨道目的无暂存）→ Drain 后发布 done
__aicore__ inline void EngramFetchGradRailAlignedArch35::FinishDestIfDone(
    RowSender& sender, uint64_t handle, GM_ADDR area, LocalTensor<int32_t>& sflow, int32_t taskIdx, int64_t taskStart,
    int64_t taskRows, uint32_t k, uint32_t myDests, uint32_t dIdx, uint32_t ranksPerSupernode, uint32_t fCoreCnt,
    uint32_t& unfinished, bool& progressed)
{
    const int32_t ownSentSlot = SflowSlot(SFLOW_SEG_OWN_SENT, myDests, k);
    const bool ownDone = (taskIdx < 0) || sflow.GetValue(ownSentSlot) >= taskRows;
    if (!ownDone) {
        return;
    }
    bool relayDone = true;
    if (dIdx < ranksPerSupernode && fCoreCnt > 0U) {
        for (uint32_t f = 0; f < fCoreCnt && relayDone; ++f) {
            const uint64_t idx = RelayCtlIdx(f, dIdx);
            relayDone = (Rd32(relayEofGM_ + idx * RAIL_I32_BYTES) != 0) &&
                        (Rd32(relayDrainedGM_ + idx * RAIL_I32_BYTES) == Rd32(relayStagedGM_ + idx * RAIL_I32_BYTES));
        }
    }
    if (relayDone) {
        sender.Finish(handle, area); // Drain + done = writeCnt+1（本地单写，无聚合）
        sflow.SetValue(SflowSlot(SFLOW_SEG_FIN, myDests, k), 1);
        unfinished--;
        progressed = true;
    }
}

// 单目的推进一轮：取任务参数 → 自有桶行 → F 暂存转发 → 完结判定 → 流状态回存
__aicore__ inline void EngramFetchGradRailAlignedArch35::ProcessDestOnce(uint32_t k, LocalTensor<int32_t>& sflow,
                                                                         uint32_t myDests, uint32_t sCoreIdx,
                                                                         uint32_t sCoreCnt, uint32_t ranksPerSupernode,
                                                                         uint32_t fCoreCnt, uint32_t& unfinished,
                                                                         bool& progressed)
{
    const uint32_t dIdx = sCoreIdx + k * sCoreCnt;
    uint64_t handle = 0;
    GM_ADDR area = nullptr;
    DestAddrOf(dIdx, handle, area);
    RowSender sender;
    LoadDestSender(sender, sflow, myDests, k);
    bool sent = false;
    // 任务表读取必须 Rd32 bypass：裸标量读命中本核 L1 陈旧行
    const int32_t taskIdx = sflow.GetValue(SflowSlot(SFLOW_SEG_TASK_IDX, myDests, k));
    int64_t taskStart = 0;
    int64_t taskRows = 0;
    if (taskIdx >= 0) {
        GM_ADDR taskG = taskTableGM_ + static_cast<uint64_t>(taskIdx) * RAIL_TASK_ENT_BYTES;
        taskStart = Rd32(taskG + RAIL_TASK_START_OFF);
        taskRows = Rd32(taskG + RAIL_TASK_LEN_OFF);
        TryFlushOwnRows(sender, handle, area, sflow, k, myDests, dIdx, ranksPerSupernode, taskStart, taskRows, sent);
    }
    // F 暂存转发行（仅 owner 槽有）。惰性 Drain 簿记（跨轮持久）：lazy[k×fCoreCnt+f] = 该 F 核已发未
    // fence 行数，已 fence 游标以 relayDrainedGM_ 为准；pendBytes 存 sflow 跨轮累计
    if (dIdx < ranksPerSupernode && fCoreCnt > 0U) {
        LocalTensor<int32_t> lazy = lazyBuf_.Get<int32_t>();
        const int32_t lazyBase = static_cast<int32_t>(k * fCoreCnt);
        int32_t pendBytes = sflow.GetValue(SflowSlot(SFLOW_SEG_PEND_BYTES, myDests, k));
        const int32_t ringTightRows = static_cast<int32_t>(RELAY_STAGE_PART_SLOTS * batchRows_); // F 单次续备上限
        bool ringTight = false;
        bool allEof = true;
        for (uint32_t f = 0; f < fCoreCnt; ++f) {
            const uint64_t idx = RelayCtlIdx(f, dIdx);
            const int32_t staged = Rd32(relayStagedGM_ + idx * RAIL_I32_BYTES);
            const int32_t drained =
                Rd32(relayDrainedGM_ + idx * RAIL_I32_BYTES) + lazy.GetValue(lazyBase + static_cast<int32_t>(f));
            DrainRelayRows(sender, handle, area, f, staged, drained, lazy, lazyBase, fCoreCnt, dIdx, pendBytes, sent);
            ringTight = ringTight || lazy.GetValue(lazyBase + static_cast<int32_t>(f)) >= ringTightRows;
            allEof = allEof && Rd32(relayEofGM_ + idx * RAIL_I32_BYTES) != 0;
        }
        // F 的续备背压按已 fence 游标算：某 F 核未 fence 行数达到其单次续备上限即会阻塞，须放行；
        // 全部 F EOF 后也须放行，否则完结判定（drained==staged）不成立
        if (pendBytes >= static_cast<int32_t>(LAZY_DRAIN_BYTES) || ringTight || (allEof && pendBytes > 0)) {
            FlushRelayDrain(sender, handle, lazy, lazyBase, fCoreCnt, dIdx, pendBytes);
        }
        sflow.SetValue(SflowSlot(SFLOW_SEG_PEND_BYTES, myDests, k), pendBytes);
    }
    if (sent) {
        progressed = true;
    }
    FinishDestIfDone(sender, handle, area, sflow, taskIdx, taskStart, taskRows, k, myDests, dIdx, ranksPerSupernode,
                     fCoreCnt, unfinished, progressed);
    sflow.SetValue(SflowSlot(SFLOW_SEG_FLOW_W, myDests, k), static_cast<int32_t>(sender.WriteCnt()));
    sflow.SetValue(SflowSlot(SFLOW_SEG_FLOW_R, myDests, k),
                   sender.SyncCredit()); // 收编在途信用读，防跨目的互踩 scratch
}

// 整圈无进展：先本地退避（多半在等 F 供数/stage 释放），连续多轮仍无进展才碰对端信用
// （远程信用读有 RTT，空转轮次多数并不缺信用）
__aicore__ inline void EngramFetchGradRailAlignedArch35::HandleIdleRound(LocalTensor<int32_t>& sflow, uint32_t myDests,
                                                                         uint32_t sCoreIdx, uint32_t sCoreCnt,
                                                                         uint64_t& idleSpin, uint64_t idleT0,
                                                                         uint32_t unfinished)
{
    WriteCoreProgress(DFX_PROGRESS_S_IDLE);
    ++idleSpin;
    ascendc_assert(WinNowUs() - idleT0 < WIN_TIMEOUT_US, "rail send idle timeout: aiv=%u, unfinished=%u", aivId_,
                   unfinished);
    if (idleSpin <= IDLE_CREDIT_AFTER) {
        return;
    }
    for (uint32_t k = 0; k < myDests; ++k) {
        if (sflow.GetValue(SflowSlot(SFLOW_SEG_FIN, myDests, k)) != 0) {
            continue;
        }
        const uint32_t dIdx = sCoreIdx + k * sCoreCnt;
        uint64_t handle = 0;
        GM_ADDR area = nullptr;
        DestAddrOf(dIdx, handle, area);
        RowSender sender;
        LoadDestSender(sender, sflow, myDests, k);
        sender.WaitCredit(handle, area);
        sflow.SetValue(SflowSlot(SFLOW_SEG_FLOW_R, myDests, k), sender.RemoteReadCnt());
    }
    idleSpin = 0; // 已推进信用，下轮重新从本地退避开始
}

/// @brief S 核统一发送循环：每目的一条流，自有桶行 + F 暂存转发行；完结后写 done
__aicore__ inline void EngramFetchGradRailAlignedArch35::SendLoopS()
{
    if (aivId_ >= sendCoreEnd_) {
        WriteCoreProgress(0); // S 核不收集（Σ 交叉校验覆盖全核）
        return;
    }
    const uint32_t sCoreIdx = aivId_;
    const uint32_t sCoreCnt = sendCoreEnd_;
    const uint32_t ranksPerSupernode = topo_.ranksPerSupernode;
    const uint32_t dests = topo_.writerSlots; // owner 槽 + 轨道槽
    const uint32_t fCoreCnt = fwdCoreEnd_ - sendCoreEnd_;
    // 名下目的数：d mod sCoreCnt == 本核（按核精确计数，防高编号核算出越界 dIdx）
    const uint32_t myDests = (sCoreIdx < dests) ? ((dests - 1U - sCoreIdx) / sCoreCnt + 1U) : 0U;
    const int32_t taskCnt = Rd32(segCountsGM_);
    WriteCoreProgress(DFX_PROGRESS_S_BEGIN);

    LocalTensor<int32_t> sflow = sFlowBuf_.Get<int32_t>();
    uint32_t unfinished = InitSflowTaskTable(sflow, myDests, taskCnt, sCoreIdx, sCoreCnt, ranksPerSupernode, dests);
    LocalTensor<int32_t> lazyAll = lazyBuf_.Get<int32_t>(); // 跨轮持久的未 fence 行数，起步清零
    for (int32_t i = 0; i < static_cast<int32_t>(myDests * fCoreCnt); ++i) {
        lazyAll.SetValue(i, 0);
    }

    uint64_t idleSpin = 0;
    uint64_t idleT0 = WinNowUs();
    while (unfinished > 0U) {
        bool progressed = false;
        for (uint32_t k = 0; k < myDests; ++k) {
            if (sflow.GetValue(SflowSlot(SFLOW_SEG_FIN, myDests, k)) != 0) {
                continue;
            }
            ProcessDestOnce(k, sflow, myDests, sCoreIdx, sCoreCnt, ranksPerSupernode, fCoreCnt, unfinished, progressed);
        }
        if (unfinished == 0U) {
            break;
        }
        if (!progressed) {
            HandleIdleRound(sflow, myDests, sCoreIdx, sCoreCnt, idleSpin, idleT0, unfinished);
        } else {
            idleSpin = 0;
            idleT0 = WinNowUs();
        }
    }
    WriteCoreProgress(DFX_PROGRESS_S_DONE);
    int32_t sentSum = 0;
    for (uint32_t k = 0; k < myDests; ++k) {
        sentSum += sflow.GetValue(SflowSlot(SFLOW_SEG_FLOW_W, myDests, k));
    }
    AscendC::AtomicAdd(reinterpret_cast<__gm__ int32_t*>(flagScratchGM_ + RAIL_FLAG_SENT_SLOT), sentSum);
    WriteCoreProgress(0); // S 核不收集（Σ 交叉校验覆盖全核）
}
// F 暂存环单槽基址：每 (F 核, owner 槽) 一条 RelayRingRows() 行的环
__aicore__ inline GM_ADDR EngramFetchGradRailAlignedArch35::RelaySlotAddr(uint32_t slot, uint32_t fCoreIdx)
{
    return relayGM_ + RelayCtlIdx(fCoreIdx, slot) * RelayRingRows() * win_.rowStride;
}

// 段级暂存：同 dst 连续 run 一次背压等待 + 一次（或跨尾两段）整批拷贝 + 一次计数发布。
// 背压判据：staged + part − drained ≤ 环容量；计数在行数据 MTE3 完成后才发布
__aicore__ inline void EngramFetchGradRailAlignedArch35::StageRelayRun(GM_ADDR runGM, uint32_t slot, uint32_t run,
                                                                       LocalTensor<int32_t>& staged, uint32_t fCoreIdx)
{
    const uint64_t idx = RelayCtlIdx(fCoreIdx, slot);
    const uint32_t rowStride = win_.rowStride;
    const uint32_t relayRingRows = RelayRingRows();
    uint32_t remain = run;
    GM_ADDR src = runGM;
    while (remain > 0U) {
        const uint32_t part = (remain > relayRingRows) ? relayRingRows : remain; // 单段 ≤ 环容量，否则背压恒不可满足
        int32_t n = staged.GetValue(static_cast<int32_t>(slot));
        while (n + static_cast<int32_t>(part) - Rd32(relayDrainedGM_ + idx * RAIL_I32_BYTES) >
               static_cast<int32_t>(relayRingRows)) {
        }
        uint32_t first = 0U;
        uint32_t second = 0U;
        RailRingSplit(static_cast<uint32_t>(n), part, relayRingRows, first, second);
        GM_ADDR ring = RelaySlotAddr(slot, fCoreIdx);
        const uint32_t head = static_cast<uint32_t>(n) % relayRingRows;
        if (first > 0U) {
            WinLocalCopy(ring + static_cast<uint64_t>(head) * rowStride, src, static_cast<uint64_t>(first) * rowStride,
                         tpipe_, entryBuf_.Get<uint8_t>(), gradBuf_.Get<uint8_t>(), evCopy2To3_, evCopy3To2_);
        }
        if (second > 0U) {
            WinLocalCopy(ring, src + static_cast<uint64_t>(first) * rowStride,
                         static_cast<uint64_t>(second) * rowStride, tpipe_, entryBuf_.Get<uint8_t>(),
                         gradBuf_.Get<uint8_t>(), evCopy2To3_, evCopy3To2_);
        }
        n += static_cast<int32_t>(part);
        staged.SetValue(static_cast<int32_t>(slot), n);
        Wr32(relayStagedGM_ + idx * RAIL_I32_BYTES, n);
        remain -= part;
    }
}

// 段级分类：按 dst 切同值连续段（行头聚合到 UB 再切段，避免逐行 GM 标量读），逐段暂存或本地收集
__aicore__ inline void EngramFetchGradRailAlignedArch35::HandleFwdBlock(GM_ADDR blockGM, uint32_t rows,
                                                                        uint32_t& cursor, LocalTensor<int32_t>& staged,
                                                                        uint32_t fCoreIdx)
{
    auto visitFwdRun =
        [ this, &cursor, &staged, fCoreIdx ](GM_ADDR runGM, uint32_t dst, uint32_t run) __attribute__((cce_aicore))
    {
        // 切分粒度 = relay 环容量的一半：F 一段备多批、S 一次 SendBatch 发多批；S 未 fence 时仍可续备
        const uint32_t runCap = RELAY_STAGE_PART_SLOTS * batchRows_;
        uint32_t off = 0U;
        while (off < run) {
            const uint32_t part = ((run - off) > runCap) ? runCap : (run - off);
            GM_ADDR seg = runGM + static_cast<uint64_t>(off) * win_.rowStride;
            if (dst == myGlobalRank_) { // 轨道对端即 owner（dst==self）→ 本地收集
                // dst==self 段内 src 不恒定（对端 own 行与它转发的 relay 行混流），须再按 src
                // 切段逐段记账，否则行会记到首行 src 名下导致落位错位；外层 UB 扫描占用
                // rowHeadBuf_，此处只能用标量版切段。
                RailSplitRunsByHeader(
                    seg, part, win_.rowStride, RAIL_ROWHEAD_SRC_OFF, RAIL_ROWHEAD_SEQ_OFF,
                    [ this, &cursor ](GM_ADDR srcRunGM, uint32_t src, uint32_t srcRun) __attribute__((cce_aicore)) {
                        CollectRun(srcRunGM, static_cast<int32_t>(src), srcRun, cursor);
                    });
            } else {
                uint32_t ownerLocal = 0;
                (void)FwdRoute(topo_, me_, dst, ownerLocal); // 轨道区行 dst 必在本超节点
                StageRelayRun(seg, ownerLocal, part, staged, fCoreIdx);
            }
            off += part;
        }
    };
    RailSplitRunsByHeaderUb(blockGM, rows, win_.rowStride, RAIL_ROWHEAD_DST_OFF, RAIL_ROWHEAD_SEQ_OFF, tpipe_,
                            rowHeadBuf_.Get<int32_t>(), batchRows_, visitFwdRun);
}

__aicore__ inline void EngramFetchGradRailAlignedArch35::FwdLoopF()
{
    if (aivId_ < sendCoreEnd_ || aivId_ >= fwdCoreEnd_) {
        return;
    }
    const uint32_t fCoreIdx = aivId_ - sendCoreEnd_;
    const uint32_t fCoreCnt = fwdCoreEnd_ - sendCoreEnd_;
    if (fCoreCnt == 0U) {
        return;
    }
    const uint32_t slots = topo_.ranksPerSupernode; // owner 槽数 = 本核暂存环格数
    uint32_t cursor = 0; // 收集行数（Σ 交叉校验用；落位由行头序号决定，不按核分段）
    GM_ADDR progressSlot = segCountGM_ + static_cast<uint64_t>(aivId_) * RAIL_I32_BYTES;

    // 本核暂存计数：每槽滚动（UB 私有视图；GM 侧 relayStaged 同步滚动发布）
    LocalTensor<int32_t> staged = flowBuf_.Get<int32_t>();
    for (uint32_t i = 0; i < slots; ++i) {
        staged.SetValue(static_cast<int32_t>(i), 0);
    }

    WriteCoreProgress(DFX_PROGRESS_F_BEGIN);
    // 读池分组：区 a 由核 c ≡ a (mod min(F 核数, 区数)) 并行认领消费；F 核少于区数时一核顺序处理多区
    const uint32_t remoteAreas = topo_.supernodeCnt - 1U;
    for (uint32_t areaIdx = fCoreIdx % remoteAreas; areaIdx < remoteAreas; areaIdx += fCoreCnt) {
        const uint32_t sn = (areaIdx < me_.supernode) ? areaIdx : areaIdx + 1U; // 跳过本超节点空格
        RecvPoolLoop(
            RailArea(localWin_, win_, sn), win_, *tpipe_, creditBuf_.Get<int32_t>(),
            RECV_POOL_EXTENT_BATCHES * batchRows_,
            poolCtlGM_ + static_cast<uint64_t>(sn) * RecvPoolCtlBytes(totalBlocks_), aivId_,
            RecvPoolGroupOf(areaIdx, remoteAreas, fCoreCnt, sendCoreEnd_),
            [ this, &cursor, &staged, fCoreIdx ](GM_ADDR blockGM, uint32_t rows)
                __attribute__((cce_aicore)) { HandleFwdBlock(blockGM, rows, cursor, staged, fCoreIdx); },
            progressSlot);
    }
    PublishRelayEof(tpipe_, creditBuf_, relayEofGM_, 0U, topo_.ranksPerSupernode, fCoreIdx,
                    topo_.ranksPerSupernode); // owner 槽仅由 rail 相供行——rail 区收齐即 EOF
    WriteCoreProgress(DFX_PROGRESS_F_RAIL_DONE);
    int32_t stagedSum = 0;
    for (uint32_t s = 0; s < slots; ++s) {
        stagedSum += staged.GetValue(static_cast<int32_t>(s));
    }
    AscendC::AtomicAdd(reinterpret_cast<__gm__ int32_t*>(flagScratchGM_ + RAIL_FLAG_STAGED_SLOT), stagedSum);
    WriteCoreProgress(static_cast<int32_t>(cursor)); // 收集游标上报（终值）
}

__aicore__ inline RailCollectBufs EngramFetchGradRailAlignedArch35::CollectBufs()
{
    RailCollectBufs bufs;
    bufs.recvPrefix = recvPrefixGM_;
    bufs.recvCounts = recvCountsGM_;
    bufs.recvLocalEntry = recvLocalEntryGM_;
    bufs.collectEntry = collectEntryGM_;
    bufs.collectRows = collectRowsGM_;
    bufs.hiddenBytes = static_cast<uint64_t>(hiddenBytes_);
    bufs.rowStride = win_.rowStride;
    bufs.headerBytes = ROW_HEAD_BYTES;
    bufs.world = topo_.world;
    return bufs;
}

// 段级收集：同 src 且序号连续 run 一次 entry 连续块拷贝 + 数据跨步行流水拷贝。
// pos = prefix[src] + 首行行头序号，越界防御为 pos+rows ≤ cnt。
__aicore__ inline void EngramFetchGradRailAlignedArch35::CollectRun(GM_ADDR runGM, int32_t srcRank, uint32_t rows,
                                                                    uint32_t& cursor)
{
    RailCollectRun(CollectBufs(), runGM, rows, srcRank, tpipe_, entryBuf_.Get<uint8_t>(), gradBuf_.Get<uint8_t>(),
                   evCopy2To3_, evCopy3To2_, cursor);
}

/// @brief O 核收集循环：消费名下 owner 区（跳自槽）+ 本地桶任务，行按行头序号落收集数组
__aicore__ inline void EngramFetchGradRailAlignedArch35::OwnerLoopO()
{
    if (aivId_ < fwdCoreEnd_) {
        return;
    }
    const uint32_t oCoreIdx = aivId_ - fwdCoreEnd_;
    const uint32_t oCoreCnt = totalBlocks_ - fwdCoreEnd_;
    if (oCoreCnt == 0U) {
        return;
    }
    uint32_t cursor = 0; // 收集行数（Σ 交叉校验用；落位由行头序号决定，不按核分段）
    GM_ADDR progressSlot = segCountGM_ + static_cast<uint64_t>(aivId_) * RAIL_I32_BYTES;
    WriteCoreProgress(DFX_PROGRESS_O_BEGIN);
    // 读池分组：区 a 由核 c ≡ a (mod min(O 核数, 区数)) 并行认领消费（自槽 myL 空置）；
    // O 核少于区数时一核顺序处理多区
    const uint32_t peerAreas = topo_.ranksPerSupernode - 1U;
    for (uint32_t areaIdx = oCoreIdx % peerAreas; areaIdx < peerAreas; areaIdx += oCoreCnt) {
        const uint32_t peerLocal = (areaIdx < me_.local) ? areaIdx : areaIdx + 1U;
        RecvPoolLoop(
            OwnArea(localWin_, win_, peerLocal), win_, *tpipe_, creditBuf_.Get<int32_t>(),
            RECV_POOL_EXTENT_BATCHES * batchRows_,
            poolCtlGM_ + (static_cast<uint64_t>(topo_.supernodeCnt) + peerLocal) * RecvPoolCtlBytes(totalBlocks_),
            aivId_, RecvPoolGroupOf(areaIdx, peerAreas, oCoreCnt, fwdCoreEnd_),
            [ this, &cursor ](GM_ADDR blockGM, uint32_t rows) __attribute__((cce_aicore)) {
                // owner 区同一条流上可能混有"本超节点自有桶行"与"轨道转发行"（src 不同），按 src 切段
                RailSplitRunsByHeaderUb(
                    blockGM, rows, win_.rowStride, RAIL_ROWHEAD_SRC_OFF, RAIL_ROWHEAD_SEQ_OFF, tpipe_,
                    rowHeadBuf_.Get<int32_t>(), batchRows_,
                    [ this, &cursor ](GM_ADDR runGM, uint32_t src, uint32_t run)
                        __attribute__((cce_aicore)) { CollectRun(runGM, static_cast<int32_t>(src), run, cursor); });
            },
            progressSlot);
    }
    // 本地桶（dst==myRank，src=myRank；行取自 gradSorted，带行头）：全部 O 核按"本地任务拼接后的行区间"
    // 静态均摊（落位由行头序号决定，与分段无关）
    const int32_t taskCnt = Rd32(segCountsGM_);
    int64_t localTotal = 0;
    for (int32_t taskIdx = 0; taskIdx < taskCnt; ++taskIdx) {
        GM_ADDR taskG = taskTableGM_ + static_cast<uint64_t>(taskIdx) * RAIL_TASK_ENT_BYTES;
        if (Rd32(taskG) == BUCKET_LOCAL) {
            localTotal += Rd32(taskG + RAIL_TASK_LEN_OFF);
        }
    }
    const int64_t perCore = (localTotal + oCoreCnt - 1) / oCoreCnt;
    const int64_t beg = static_cast<int64_t>(oCoreIdx) * perCore;
    const int64_t end = (beg + perCore < localTotal) ? (beg + perCore) : localTotal;
    if (beg < end) {
        int64_t acc = 0;
        for (int32_t taskIdx = 0; taskIdx < taskCnt && acc < end; ++taskIdx) {
            GM_ADDR taskG = taskTableGM_ + static_cast<uint64_t>(taskIdx) * RAIL_TASK_ENT_BYTES;
            if (Rd32(taskG) != BUCKET_LOCAL) {
                continue;
            }
            const int64_t startRow = Rd32(taskG + RAIL_TASK_START_OFF);
            const int64_t cnt = Rd32(taskG + RAIL_TASK_LEN_OFF);
            const int64_t lo = (beg > acc) ? beg : acc;
            const int64_t hi = (end < acc + cnt) ? end : acc + cnt;
            if (lo < hi) {
                CollectRun(gradSortedGM_ + static_cast<uint64_t>(startRow + lo - acc) * win_.rowStride,
                           static_cast<int32_t>(myGlobalRank_), static_cast<uint32_t>(hi - lo), cursor);
            }
            acc += cnt;
        }
    }
    WriteCoreProgress(static_cast<int32_t>(cursor));
}

// ═══════════════ 阶段 C ═══════════════

__aicore__ inline void EngramFetchGradRailAlignedArch35::SoftBarrier()
{
    // 排序软屏障（分轨排序全核参与）：AtomicAdd 到达 + bypass 自旋等待
    if (totalBlocks_ <= 1U) {
        softBarrierGen_++;
        return;
    }
    ascendc_assert(softBarrierGen_ < SOFT_BARRIER_MAX_GENS, "rail soft barrier overflow: gen=%u", softBarrierGen_);
    __gm__ int32_t* counterPtr = reinterpret_cast<__gm__ int32_t*>(
        sortBarrierGM_ + static_cast<uint64_t>(softBarrierGen_) * softBarrierPageInts_ * sizeof(int32_t));
    // PIPE_ALL：AtomicAdd 到达前须保证本核在飞流水完成（对端越过屏障即读本核产物），
    // SortLib 内部流水混合不可逐一事件收尾，取全流水排空
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::AtomicAdd(counterPtr, 1);
    while (AscendC::ReadGmBypassDCache(counterPtr) < static_cast<int32_t>(totalBlocks_)) {
        WinSpinPause();
    }
    softBarrierGen_++;
}

__aicore__ inline void EngramFetchGradRailAlignedArch35::RunSortPhase(uint32_t collected)
{
    tpipe_->ReleaseEventID<AscendC::HardEvent::MTE2_MTE3>(evMte2ToMte3_[0]);
    tpipe_->ReleaseEventID<AscendC::HardEvent::MTE2_MTE3>(evMte2ToMte3_[1]);
    tpipe_->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(evMte3ToMte2_[0]);
    tpipe_->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(evMte3ToMte2_[1]);
    tpipe_->ReleaseEventID<AscendC::HardEvent::MTE2_MTE3>(evCopy2To3_[0]);
    tpipe_->ReleaseEventID<AscendC::HardEvent::MTE2_MTE3>(evCopy2To3_[1]);
    tpipe_->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(evCopy3To2_[0]);
    tpipe_->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(evCopy3To2_[1]);
    tpipe_->Reset();
    softBarrierGen_ = 0;
    SortLib::SortParams sortParams;
    sortParams.numTileData = sortNumTileData_;
    sortParams.tileCount = (collected + sortNumTileData_ - 1U) / sortNumTileData_;
    sortParams.activeCores = (sortParams.tileCount < totalBlocks_) ? sortParams.tileCount : totalBlocks_;
    sortParams.tmpUbSize = sortTmpUbSize_;
    sortParams.totalElements = static_cast<int64_t>(collected);
    sortParams.isSingleCore = 0;
    sortParams.jobIndex = aivId_;
    sortParams.totalJobs = totalBlocks_;
    // 值域须覆盖全局上界 N×world（uniqueScatter 输出侧减 rankBase 转本地）：
    // 按本地 N 裁剪会丢高位差异位 → 同段两值错序 → 去重漏并
    uint64_t maxKeyId = static_cast<uint64_t>(numEntriesPerRank_) * static_cast<uint64_t>(topo_.world);
    maxKeyId = (maxKeyId > 0ULL) ? maxKeyId - 1ULL : 0ULL;
    uint32_t keyBits = 0;
    while (maxKeyId != 0ULL) {
        keyBits++;
        maxKeyId >>= 1;
    }
    constexpr uint32_t kRadixBits = 8U;
    uint32_t radixRounds = (keyBits + kRadixBits - 1U) / kRadixBits;
    if (radixRounds == 0U || sortParams.activeCores < RADIX_TRIM_MIN_CORES) {
        radixRounds = 0U; // 0 = SortLib 回退全 sizeof(ValT) 轮
    }
    sortParams.radixRounds = radixRounds;
    EngramRailSortSoftBarrier softBarrier{this};
    SortLib::SortInvoke<int32_t, int32_t, uint32_t, false, EngramRailSortSoftBarrier>(
        tpipe_, reinterpret_cast<__gm__ int32_t*>(collectEntryGM_), reinterpret_cast<__gm__ int32_t*>(collectEntryGM_),
        reinterpret_cast<__gm__ int32_t*>(sortCompanionGM_), reinterpret_cast<__gm__ char*>(sortWorkspaceGm_),
        sortParams, softBarrier);
}

// ═══════════════ 主流程 ═══════════════

// 软屏障区显式清零（防首调 workspace 垃圾）；核 0 单写
__aicore__ inline void EngramFetchGradRailAlignedArch35::InitSoftBarrierArea()
{
    if (aivId_ == 0) {
        LocalTensor<int32_t> zeroLocal = tempBuf_.Get<int32_t>();
        AscendC::Duplicate<int32_t>(zeroLocal, 0, softBarrierPageInts_);
        SyncEv<AscendC::HardEvent::V_MTE3>();
        GlobalTensor<int32_t> softBarrierGM;
        softBarrierGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sortBarrierGM_));
        uint64_t pageInts = softBarrierPageInts_;
        AscendC::DataCopyParams pageCp{1U, static_cast<uint16_t>(softBarrierPageInts_ * RAIL_I32_BYTES), 0U, 0U};
        for (uint32_t g = 0; g < SOFT_BARRIER_MAX_GENS; ++g) {
            AscendC::DataCopyPad(softBarrierGM[g * pageInts], zeroLocal, pageCp);
        }
        SyncEv<AscendC::HardEvent::MTE3_S>();
    }
}

// 收齐交叉校验：核 0 汇总 Σcollected 并断言 == numRecv，广播总收集数
__aicore__ inline uint32_t EngramFetchGradRailAlignedArch35::CheckCollectedTotal(uint32_t numRecv)
{
    uint32_t collected = numRecv;
    if (aivId_ == 0) {
        uint32_t total = 0;
        for (uint32_t c = 0; c < totalBlocks_; ++c) {
            total += static_cast<uint32_t>(Rd32(segCountGM_ + c * RAIL_I32_BYTES));
        }
        // 断言附带任务表口径与发送侧实况，分辨"任务在而无人发"等错因
        int32_t taskCntD = Rd32(segCountsGM_);
        int32_t segSumD = 0;
        for (uint32_t c = 0; c < totalBlocks_; ++c) {
            segSumD += Rd32(segCountsGM_ + (1 + c) * RAIL_I32_BYTES);
        }
        int32_t sentRowsD = ReadCnt(flagScratchGM_, RAIL_FLAG_SENT_SLOT); // S 属主流 ΣwriteCnt（AtomicAdd）
        ascendc_assert(total == numRecv,
                       "rail collected(%u)!=numRecv(%u): T=%lld segSum=%d taskCnt=%d t0=(k%d,d%d,c%d) "
                       "t1=(k%d,d%d,c%d) sent=%d",
                       total, numRecv, static_cast<int64_t>(numTokens_), segSumD, taskCntD,
                       static_cast<int32_t>(Rd32(taskTableGM_)),
                       static_cast<int32_t>(Rd32(taskTableGM_ + RAIL_TASK_DST_OFF)),
                       static_cast<int32_t>(Rd32(taskTableGM_ + RAIL_TASK_LEN_OFF)),
                       static_cast<int32_t>(Rd32(taskTableGM_ + RAIL_TASK_ENT_BYTES)),
                       static_cast<int32_t>(Rd32(taskTableGM_ + RAIL_TASK_ENT_BYTES + RAIL_TASK_DST_OFF)),
                       static_cast<int32_t>(Rd32(taskTableGM_ + RAIL_TASK_ENT_BYTES + RAIL_TASK_LEN_OFF)), sentRowsD);
        Wr32(flagScratchGM_, static_cast<int32_t>(total));
    }
    AscendC::SyncAll<true>();
    collected = static_cast<uint32_t>(Rd32(flagScratchGM_));
    return collected;
}

// C 阶段：排序 + 去重累加（含 C 阶段缓冲重绑：sort 用后 Reset 换 unique 布局）
__aicore__ inline void EngramFetchGradRailAlignedArch35::RunUniqueScatterPhase(uint32_t collected)
{
    if (collected == 0U) {
        uniqueScatter_.WriteNumUniqueZero(numUniqueOutGM_);
        return;
    }
    RunSortPhase(collected);

    tpipe_->Reset(); // C 阶段缓冲重绑（sort 用后 Reset 换 unique 布局）
    tpipe_->InitBuffer(statusBuf_, statusBufBytes_);
    tpipe_->InitBuffer(tempBuf_, tempBufBytes_);
    tpipe_->InitBuffer(indicesBuf_, indicesBufBytes_);
    tpipe_->InitBuffer(entryBuf_, uniqueEntryBytes_);
    tpipe_->InitBuffer(gradBuf_, GRAD_BUF_BYTES);
    if (castBufBytes_ > 0U) {
        tpipe_->InitBuffer(castFp32Buf_, castBufBytes_);
    } else {
        tpipe_->InitBuffer(castFp32Buf_, UB_ALIGN);
    }
    tpipe_->InitBuffer(accumBuf_, accumBufBytes_);
    uniqueScatter_.SetCastBuf(castFp32Buf_);
    uniqueScatter_.SetAccumBuf(accumBuf_);
    uniqueScatter_.SetGradSubBatch(gradSubBatch_);
    uniqueScatter_.SetEntryBufBytes(uniqueEntryBytes_);
    uniqueScatter_.CountUniquesParallel(collected, reinterpret_cast<GM_ADDR>(collectEntryGM_), coreStartGM_,
                                        segCountGM_);
    AscendC::SyncAll<true>();
    uniqueScatter_.RunScatterCast(collected, reinterpret_cast<GM_ADDR>(collectEntryGM_), uniqueLocalEntryOutGM_,
                                  numUniqueOutGM_, gradUniqueOutGM_, collectRowsGM_, coreStartGM_, segCountGM_,
                                  sortCompanionGM_);
}

/// @brief 主流程：barrier 两轮清区 -> A（unsort/桶表/前缀）-> B（S/F/O 并发）-> C（排序去重）
/// @return 无（非 AIV 核直接返回）
__aicore__ inline void EngramFetchGradRailAlignedArch35::Process()
{
    if (g_coreType != AscendC::AIV) { // ASCEND_IS_AIV 宏展开为 constexpr(...)，不支持 ! 取反——g_coreType 直接比较
        return;
    }
    uint32_t numRecv = ReadNumRecv();
    InitCoreGroups(totalBlocks_, sendCoreEnd_, fwdCoreEnd_);
    // 两轮 barrier：epoch 槽跨调用单调推进（槽值 = 上轮 done = 2c），槽免清零
    const uint32_t epoch =
        static_cast<uint32_t>(Rd32(localWin_ + static_cast<uint64_t>(topo_.writerSlots) * STATE_OFFSET));
    WaitWriterSlots(topo_, me_, aivId_, totalBlocks_, localWin_, epoch,
                    WRITER_ROUND_WAIT_PREV); // 轮①：等全部写者上轮收尾（首次调用 epoch=0 直通）
    ClearRecvAreas();
    AscendC::SyncAll<true>();
    WriteWriterSlots(tpipe_, creditBuf_, hcomm_, topo_, me_, reinterpret_cast<GM_ADDR>(ctxHead_), aivId_, sendCoreEnd_,
                     counterScratchGM_,
                     epoch + EPOCH_CLR_BIAS); // 轮②：通告"已清可写" clr(c)=2c+1，写者收到才允许写我

    BuildCountPrefix<true>(numTokens_); // 发送前缀先行：UnsortGradRail 落盘时据此填行头 dst
    AscendC::SyncAll<true>();           // 前缀分片落表后全核同步（下方整表读取）
    UnsortGradRail();
    BuildCountPrefix<false>(numRecv);
    if (numRecv > 0) {
        InitSoftBarrierArea();
    }
    MarkOwnerSorted();
    BucketClassify();
    AscendC::SyncAll<true>();
    MergeSegmentsBySGroup(); // S0 合并 → 任务表
    AscendC::SyncAll<true>();
    WaitWriterSlots(topo_, me_, aivId_, totalBlocks_, localWin_, epoch + EPOCH_CLR_BIAS,
                    WRITER_ROUND_SEND_GATE); // 发送门：写者们本轮"已清可写"全部就位

    // 三组并发：消费组必须常驻，否则发送侧永久阻塞
    if (aivId_ < sendCoreEnd_) {
        SendLoopS();
    } else if (aivId_ < fwdCoreEnd_) {
        FwdLoopF();
    } else {
        OwnerLoopO();
    }
    AscendC::SyncAll<true>();

    uint32_t collected = CheckCollectedTotal(numRecv);

    BarrierWriteCallDone(epoch +
                         EPOCH_DONE_BIAS); // 收尾：向写者写 done(c)=2c+2（下一调用轮① 的等待目标），核 0 推 epoch

    RunUniqueScatterPhase(collected);
}

} // namespace Mc2Kernel

#endif // ENGRAM_FETCH_GRAD_RAILALIGNED_ARCH35_H
