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
 * \file engram_fetch_train_railaligned_arch35.h
 * \brief EngramFetch 分轨（rail-aligned）训练正向 kernel 主类。
 *        五阶段：A 全核（barrier 两轮清区 + 输入排序 + 桶表）→ B1 REQ 流（S/F/O 三组并发）
 *        → C1 全核（recv_counts/rdispls 定稿 + 稳定散射）→ B2 RESP 流（同构换 resp 族）
 *        → C2 全核（Σ 交叉校验 + num_recv + 调用收尾）。
 *        双流复用反向 S/F/O 收发循环（S 统一发送 / F 暂存环 / 非阻塞信用 API，win.h 零修改）。
 *        WIN 四区（两族 × rail|owner）：rail-req | owner-req | rail-resp | owner-resp；
 *        req 族行距 32B，resp 族行距 align32(32+hidden+sf)。
 *        感知只取一数（ranksPerSupernode，attr 透传），超节点数全推导；
 *        全对全计数交换删除（在线记账替代），tokenStaging 中转删除（sStage 直发）。
 */

#ifndef ENGRAM_FETCH_TRAIN_RAILALIGNED_ARCH35_H
#define ENGRAM_FETCH_TRAIN_RAILALIGNED_ARCH35_H

#include "../../../../common/moe/op_kernel/moe_engram_oom.h"
#include "../../engram_fetch_tiling_data.h"
#ifndef ASCENDC_ENGRAM_FETCH_GRAD_TILING_H
#define ASCENDC_ENGRAM_FETCH_GRAD_TILING_H
#endif
#if __has_include("adv_api/hcomm/hcomm.h")
#include "adv_api/hcomm/hcomm.h"
#endif
#include "../../../../common/moe/op_kernel/moe_engram_rail_route.h"
#include "../../../../common/moe/op_kernel/moe_engram_rail_win.h"
#include "../../../../engram_fetch_grad/op_kernel/arch35/sort/sort_lib.h"
#include "adv_api/hccl/hccl.h"

#if defined(ENABLE_ENGRAM_FETCH_KERNEL)

namespace Mc2Kernel {

using namespace AscendC;

// req 族行距恒 32B：REQ 行 = 32B 行头（dst/src/entry/rsvd 骑头部保留区），无行数据
constexpr uint32_t FWD_REQ_ROW_STRIDE = 32U;
// 流式生产：B2 生产者直接消费 B1 收集段（collLive 水位门控）——B1 窗口即开产（early）、
// B2 入口补齐剩余（late）；行序无关（RESP 自带 token 散位）。cat 分区池（slot = k×P + p 交织）。
// S_STAGE_SLOTS / PRODUCER_CAP / WAVE_CHUNK_ROWS / PRODUCER_BUF_* 为 host tiling 同源的调参契约，
// 定义在 engram_rail_route.h；以下 SPAN_BLOCKS / POOL_SPAN_BLOCKS / RELAY_PIECES_PER_VISIT /
// FWD_B2_CORE_CAP 为 kernel 私有调参值。以上均为性能调参值，改动需按
// docs/engram_fetch_rail_phase_profile.md 重新 profile。
constexpr uint32_t SPAN_BLOCKS = 64U;     // S cat 排空单次 span 连发块数（摊薄 WJE 固定开销）
constexpr uint32_t POOL_SPAN_BLOCKS = 4U; // 任务表池块路径单次连发块数
// F→S 中继转发单段行数 ≤ 批行数 × 环容量倍率 relayRingMult_（hcomm WriteNbi 无 64KB 限制；
// 倍率由 tiling 在 [RELAY_RING_MULT_MIN, RELAY_RING_MULT_MAX] 内落表，不再固定为 4）
// B2 每次访问同一目的最多转发的中继段数：段间回外层轮转重扫超内池；B1（req 族）不限
constexpr uint32_t RELAY_PIECES_PER_VISIT = 6U;
// B2 rail 区（跨超响应落地区）并行消费核数上限
constexpr uint32_t FWD_B2_CORE_CAP = 30U;
// 同键连续行扫描（同 src / 同 dst 的 run）每轮独立加载的行数
constexpr uint32_t RUN_SCAN_WAYS = 4U;
// entry/token 成对平面数（C1 pass③ staging、B1 本地行直散暂存）
constexpr uint32_t ENTRY_TOKEN_PLANES = 2U;
// C1 pass③ staging 内 run 表平面（pos/off/len）
constexpr int32_t RUN_TABLE_POS = 0;
constexpr int32_t RUN_TABLE_OFF = 1;
constexpr int32_t RUN_TABLE_LEN = 2;
constexpr uint32_t RUN_TABLE_PLANES = 3U;
// 32B 对应的 int32 数（staging 内 run 平面起点对齐）
constexpr uint32_t RAIL_ALIGN_INTS = UB_ALIGN / RAIL_I32_BYTES;
// B1 本地行直散：entry/token 对表行数上限（两表共 2KB，其后为行块暂存）
constexpr uint32_t LOCAL_PAIR_ROWS = 256U;
// 攒批收集对容量（对）：indicesBuf(4KB) 前半 src 块后半 entry 块；满批或收尾一次落表
constexpr uint32_t RAIL_COLLECT_STAGE_PAIRS = IDX_BUF_BYTES / (2U * RAIL_I32_BYTES);
// 行块最大字节统一取 MAX_BLOCK_LEN_BYTES（见 engram_rail_route.h；host tiling 同源）
// 向下对齐到 32B（8 个 int32）的掩码，替代散落的 `& ~7U`
constexpr uint32_t ALIGN_I32_MASK = ~(UB_ALIGN / RAIL_I32_BYTES - 1U);

// S 核每目的流状态（sflow）布局：段长 myDests、段基址 = 段号 × myDests；[0,4) 段复用 grad 的
// SFLOW_SEG_FLOW_W/FLOW_R/TASK_IDX/OWN_OFF，[4] 完结标记，[5] 信用读在途，[6] 待 ack 行数；
// 再后 drainedLocal / ackedLocal 两块（各 myDests × fCoreCnt）+ 池块基址段。
// 完结标记不能复用 grad 的 SFLOW_SEG_FIN（=5，与本文件信用在途段重号）：在途信用读会被当成已完结而永久跳过。
constexpr uint32_t SFLOW_SEG_FWD_FIN = 4U;
constexpr uint32_t SFLOW_SEG_CREDIT_INFLIGHT = 5U;
constexpr uint32_t SFLOW_SEG_PENDING_ACK = 6U;

__aicore__ inline int32_t SflowSegIdx(uint32_t seg, uint32_t myDests, uint32_t k)
{
    return static_cast<int32_t>(seg * myDests + k);
}
__aicore__ inline int32_t SflowDrainedLocalIdx(uint32_t myDests, uint32_t fCoreCnt, uint32_t k, uint32_t f)
{
    return static_cast<int32_t>(SFLOW_SEG_LOCAL_CNT * myDests + k * fCoreCnt + f);
}
__aicore__ inline int32_t SflowAckedLocalIdx(uint32_t myDests, uint32_t fCoreCnt, uint32_t k, uint32_t f)
{
    return static_cast<int32_t>(SFLOW_SEG_LOCAL_CNT * myDests + myDests * fCoreCnt + k * fCoreCnt + f);
}
__aicore__ inline int32_t SflowPoolBaseIdx(uint32_t myDests, uint32_t fCoreCnt, uint32_t k)
{
    return static_cast<int32_t>(SFLOW_SEG_LOCAL_CNT * myDests + SFLOW_SEG_DOUBLED_BLOCKS * myDests * fCoreCnt + k);
}
__aicore__ inline uint32_t SflowTotalInts(uint32_t myDests, uint32_t fCoreCnt)
{
    return (SFLOW_SEG_LOCAL_CNT + 1U) * myDests + SFLOW_SEG_DOUBLED_BLOCKS * myDests * fCoreCnt;
}

__aicore__ inline uint32_t SameFieldRunLen(const LocalTensor<int32_t>& words, uint32_t firstRow, uint32_t endRow,
                                           uint32_t rowStrideWords, int32_t wordIdx, int32_t key)
{
    uint32_t run = 1U;
    while (firstRow + run + RUN_SCAN_WAYS <= endRow) {
        int32_t fields[RUN_SCAN_WAYS];
        for (uint32_t way = 0U; way < RUN_SCAN_WAYS; ++way) {
            fields[way] = words.GetValue(static_cast<int32_t>((firstRow + run + way) * rowStrideWords) + wordIdx);
        }
        for (uint32_t way = 0U; way < RUN_SCAN_WAYS; ++way) {
            if (fields[way] != key) {
                return run + way;
            }
        }
        run += RUN_SCAN_WAYS;
    }
    while (firstRow + run < endRow &&
           words.GetValue(static_cast<int32_t>((firstRow + run) * rowStrideWords) + wordIdx) == key) {
        ++run;
    }
    return run;
}

// 收集段游标：seg 当前段号（收集核 c 的段），off 段内偏移（行）
struct SegCursor {
    uint32_t seg;
    int64_t off;
};

// 定位 pos 所在段（段计数表 segCnt 在 UB，共 segTotal 段）
__aicore__ inline void LocateSeg(const LocalTensor<int32_t>& segCnt, uint32_t segTotal, int64_t pos, SegCursor& cur)
{
    cur.seg = 0U;
    int64_t acc = 0;
    while (cur.seg < segTotal && pos >= acc + segCnt.GetValue(static_cast<int32_t>(cur.seg))) {
        acc += segCnt.GetValue(static_cast<int32_t>(cur.seg));
        ++cur.seg;
    }
    cur.off = pos - acc;
}

// 段内前进 rows 行，跨段自动推进
__aicore__ inline void AdvanceSeg(const LocalTensor<int32_t>& segCnt, uint32_t segTotal, SegCursor& cur, int64_t rows)
{
    cur.off += rows;
    while (cur.seg < segTotal && cur.off >= segCnt.GetValue(static_cast<int32_t>(cur.seg))) {
        cur.off -= segCnt.GetValue(static_cast<int32_t>(cur.seg));
        ++cur.seg;
    }
}

// 当前段自 pos 起可取行数：受切片终点 end 与单块上限 maxRows 钳制
__aicore__ inline int64_t SegChunkRows(const LocalTensor<int32_t>& segCnt, const SegCursor& cur, int64_t pos,
                                       int64_t end, int64_t maxRows)
{
    int64_t rows = end - pos;
    const int64_t segRemain = segCnt.GetValue(static_cast<int32_t>(cur.seg)) - cur.off;
    if (rows > segRemain) {
        rows = segRemain;
    }
    if (rows > maxRows) {
        rows = maxRows;
    }
    return rows;
}

// owner-resp 区并行消费分组：ownerAreas 个区按 groups 组轮转，每组 workers 个消费核（受响应窗信用块数钳制）；
// group/worker 为本核编号，groups == 0 表示本核不参与
struct OwnerRespGroups {
    uint32_t ownerAreas;
    uint32_t groups;
    uint32_t workers;
    uint32_t group;
    uint32_t worker;
};

class EngramFetchTrainRailAlignedArch35 {
public:
    __aicore__ inline EngramFetchTrainRailAlignedArch35() = default;

    template <bool HasSf>
    __aicore__ inline void Init(GM_ADDR commContext, GM_ADDR indices, GM_ADDR fetched, GM_ADDR fetchedSf,
                                GM_ADDR permOut, GM_ADDR sendCountsOut, GM_ADDR recvCountsOut,
                                GM_ADDR recvLocalEntryOut, GM_ADDR numRecvOut, GM_ADDR workspaceGM,
                                GM_ADDR localStorageAddr, GM_ADDR sfTableAddr, TPipe* pipe,
                                const EngramFetchTilingData* tilingData);

    template <bool HasSf>
    __aicore__ inline void Process();

private:
    template <AscendC::HardEvent event>
    __aicore__ inline void SyncEv()
    {
        Mc2Kernel::SyncEv<event>(tpipe_); // 实现见 engram_rail_win.h（train/grad 共用）
    }

    __aicore__ inline void Wr32(GM_ADDR p, int32_t v)
    {
        Mc2Kernel::Wr32(tpipe_, creditBuf_, p, v); // 实现见 engram_rail_win.h（train/grad 共用）
    }

    __aicore__ inline void LoadTilingData(const EngramFetchTilingData* t);
    __aicore__ inline void SetupWinLayouts(const EngramFetchTilingData* t); // 双族布局（req 族在前、resp 族在后）
    __aicore__ inline void ClampBatchRows(); // 批行数按 MAX_BLOCK_LEN_BYTES 预算收敛
    __aicore__ inline void FinalizeStageRing(const EngramFetchTilingData* t); // 暂存环步距 = 两族批块取大
    __aicore__ inline void CalcWorkSpaceOffset(const EngramFetchTilingData* t);
    __aicore__ inline int64_t CalcRelayCtlOffsets(int64_t off, const EngramFetchTilingData* t, int64_t world,
                                                  int64_t cap, uint32_t aiv, uint32_t ranksPerSupernode,
                                                  int64_t ringStride); // F 暂存环 + 三表
    __aicore__ inline int64_t CalcSortWspOffsets(int64_t off, const EngramFetchTilingData* t,
                                                 int64_t numTokens); // 排序 6 段
    __aicore__ inline void InitPipeAndBuffers();

    // ── barrier 两轮协议（与反向逐字相同）──
    __aicore__ inline void BarrierWriteCallDone(uint32_t doneVal);
    __aicore__ inline void CheckWinHeadInvariant(uint32_t epoch); // 窗头入参一致性自检（违例即 trap）

    // ── 阶段 A ──
    __aicore__ inline void ClearRecvAreas();
    __aicore__ inline void ClearGmRange(GM_ADDR base, int64_t r0, int64_t r1);
    __aicore__ inline void SortInputIndicesRail();
    __aicore__ inline void BucketClassify();
    __aicore__ inline uint32_t ScanStrips(int64_t start, int64_t end, GM_ADDR strip); // 条带扫描 → 条带数
    __aicore__ inline void MergeSegmentsBySGroup(bool accumulateCounts);
    __aicore__ inline void BuildSendPrefix();
    __aicore__ inline void BuildRecvPrefixFinal();

    // ── B1/C1：记账与定稿 ──
    __aicore__ inline void ScatterLocalCollect();          // B1 本地行确定位直写（rdispls[me]+k）
    __aicore__ inline void ScatterCollectSerialFallback(); // 大 world 回退：逐核段扫描 + fill 累计
    __aicore__ inline void CollectReqRowsFromUb(AscendC::LocalTensor<int32_t> words, uint32_t rowStrideWords,
                                                uint32_t rows); // 块内多行：同源 run 批量计数
    __aicore__ inline void WriteRecvCounts();
    __aicore__ inline void StableScatterCollect();
    __aicore__ inline void FillSrcSortedBySegments(); // srcSorted 按源分段常量填充（C1）
    __aicore__ inline void CrossCheckFillAndClear();
    __aicore__ inline void BuildRespStrips();
    __aicore__ inline void ClearRelayTables();

    // ── B2/C2：响应散位 ──
    template <bool HasSf>
    __aicore__ inline void ScatterRespRowsFromUb(AscendC::LocalTensor<uint8_t> ub, uint32_t rowStride, uint32_t rows);
    template <bool HasSf>
    __aicore__ inline void ScatterLocalRespRowsBatched(LocalTensor<int32_t>& pairs, uint32_t pairCap, uint32_t rows,
                                                       uint32_t blockOffBytes, uint32_t dataStride);
    __aicore__ inline uint32_t LocalScatterRowStride() const;
    __aicore__ inline void SumRespCounts();

    // ── 阶段编排 ──
    __aicore__ inline void RunPhaseA(); // 排序 + 分类 + B1 任务表 + sdispls
    template <bool IsReq, bool HasSf>
    __aicore__ inline void DispatchLoops();         // 三组（S/F/O）按 aivId_ 分派
    __aicore__ inline void RunRecvFinalize();       // B1 收尾：计数/前缀/收集散射/交叉校验
    __aicore__ inline void PrepareRespFamily();     // B2 准备：条带 + 任务表 + 暂存表重清
    __aicore__ inline void WriteCrossCheckTotals(); // 核 0 断言 2 + num_recv 落盘
    __aicore__ inline void RunFinalCrossCheck();    // Σ响应计数 + 交叉校验

    // ── 三组循环（两子阶段翻转：IsReq = B1/req 族，!IsReq = B2/resp 族）──
    template <bool IsReq, bool HasSf>
    __aicore__ inline void SendLoopS();
    __aicore__ inline uint32_t InitSflowTaskTable(LocalTensor<int32_t>& sflow, uint32_t myDests, int32_t taskCnt,
                                                  uint32_t sCoreIdx, uint32_t sCoreCnt, uint32_t ranksPerSupernode,
                                                  uint32_t dests, uint32_t blockRows);
    template <bool IsReq>
    __aicore__ inline void DestAddrOf(uint32_t dIdx, uint64_t& handle, GM_ADDR& area);
    __aicore__ inline GM_ADDR CreditScratchOf(uint32_t sCoreIdx, uint32_t k, uint32_t sCoreCnt, uint32_t dests);
    __aicore__ inline void SendStagedBlock(RowSender& sender, uint64_t handle, GM_ADDR area,
                                           LocalTensor<uint8_t>& block, uint32_t rows, uint32_t rowStride,
                                           uint32_t sCoreIdx);
    __aicore__ inline void SendOwnReqRows(RowSender& sender, uint64_t handle, GM_ADDR area, LocalTensor<uint8_t>& block,
                                          LocalTensor<int32_t>& head, uint32_t rows, int64_t taskStart, int64_t off,
                                          uint32_t sCoreIdx);
    template <bool HasSf>
    __aicore__ inline void SendOwnRespRows(RowSender& sender, uint64_t handle, GM_ADDR area,
                                           LocalTensor<uint8_t>& block, LocalTensor<int32_t>& head, uint32_t rows,
                                           int64_t taskStart, int64_t off, uint32_t sCoreIdx);
    // 从 sflow 装载目的 k 的持久信用状态（写者计数 / 对端读数 / 在途标记）到 sender
    __aicore__ inline void LoadDestSender(RowSender& sender, uint32_t k, uint32_t myDests, uint32_t sCoreIdx,
                                          uint32_t sCoreCnt, uint32_t dests, const WinLayout& wfam,
                                          LocalTensor<int32_t>& sflow);
    template <bool IsReq, bool HasSf>
    __aicore__ inline void SendOwnBucketRows(RowSender& sender, uint64_t handle, GM_ADDR area,
                                             LocalTensor<int32_t>& sflow, LocalTensor<uint8_t>& block,
                                             LocalTensor<int32_t>& head, uint32_t k, uint32_t myDests,
                                             uint32_t sCoreIdx, uint32_t dIdx, uint32_t fCoreCnt, int64_t taskStart,
                                             int64_t taskRows, bool& sent);
    template <bool HasSf>
    __aicore__ inline void BuildRespBlockToStage(int64_t rowStart, uint32_t rows, GM_ADDR stage);
    __aicore__ inline void BuildReqBlockToStage(int64_t rowStart, uint32_t rows, GM_ADDR stage);
    template <bool IsReq, bool HasSf>
    __aicore__ inline void RunRailProducers(uint32_t producerIdx, uint32_t producerCnt);
    // 惰性 drain/ack：S 核每流只记 sflow 本地已发数；未 ack 行数攒到环容量 / 流追平 / idle
    // 轮兜底时 drain 一次并按 dirty 流批量回写 relayDrained（而非每批一 fence + 每流一 Wr32）
    template <bool IsReq>
    __aicore__ inline void DrainRelayRows(RowSender& sender, uint64_t handle, GM_ADDR area, LocalTensor<int32_t>& sflow,
                                          uint32_t myDests, uint32_t fCoreCnt, uint32_t k, uint32_t dIdx, uint32_t f,
                                          bool& sent, bool& caughtUp, uint32_t& pieceBudget,
                                          const LocalTensor<int32_t> snap, bool hasSnap);
    template <bool IsReq>
    __aicore__ inline void FlushRelayAck(uint64_t handle, LocalTensor<int32_t>& sflow, uint32_t myDests,
                                         uint32_t fCoreCnt, uint32_t k, uint32_t dIdx, bool force);
    __aicore__ inline void SnapshotRelayTables(LocalTensor<int32_t>& snap, uint32_t fCoreCnt, uint32_t rps);
    __aicore__ inline void FinishDestIfDone(RowSender& sender, uint64_t handle, GM_ADDR area,
                                            LocalTensor<int32_t>& sflow, int32_t taskIdx, int64_t taskRows, uint32_t k,
                                            uint32_t myDests, uint32_t dIdx, uint32_t ranksPerSupernode,
                                            uint32_t fCoreCnt, uint32_t& unfinished, bool& progressed);
    template <bool IsReq, bool HasSf>
    __aicore__ inline void ProcessDestOnce(uint32_t k, LocalTensor<int32_t>& sflow, LocalTensor<uint8_t>& block,
                                           LocalTensor<int32_t>& head, uint32_t myDests, uint32_t sCoreIdx,
                                           uint32_t sCoreCnt, uint32_t ranksPerSupernode, uint32_t fCoreCnt,
                                           uint32_t& unfinished, bool& progressed);
    template <bool IsReq>
    __aicore__ inline void WaitDestCredits(LocalTensor<int32_t>& sflow, uint32_t myDests, uint32_t sCoreIdx,
                                           uint32_t sCoreCnt);
    template <bool IsReq>
    __aicore__ inline void HandleIdleRound(LocalTensor<int32_t>& sflow, uint32_t myDests, uint32_t sCoreIdx,
                                           uint32_t sCoreCnt, uint32_t ranksPerSupernode, uint32_t fCoreCnt,
                                           uint64_t idleT0, uint32_t unfinished);
    template <bool IsReq, bool HasSf>
    __aicore__ inline void FwdLoopF();
    template <bool HasSf>
    __aicore__ inline void ParallelRailRecvResp(GM_ADDR area, uint32_t sn, uint32_t group, uint32_t worker,
                                                uint32_t groupSize, LocalTensor<int32_t>& staged,
                                                LocalTensor<int32_t>& published);
    template <bool HasSf, typename ConsumeFn>
    __aicore__ inline void ParallelRecvRespArea(GM_ADDR area, uint32_t group, uint32_t worker, uint32_t groupSize,
                                                GM_ADDR progressBase, ConsumeFn&& consume);
    __aicore__ inline GM_ADDR RelaySlotAddr(uint32_t slot, uint32_t fCoreIdx, uint32_t slots);
    __aicore__ inline uint32_t RelayRingRows(bool isReq) const; // 环容量（行）= mult × 批行数(族)
    __aicore__ inline uint32_t FwdB2ActiveCores();              // B2 rail 区并行消费有效 F 核数
    __aicore__ inline uint32_t RespCreditChunks() const; // 响应窗信用可容纳的块数（并行消费每组 worker 上限）
    template <bool IsReq, bool HasSf>
    __aicore__ inline void StageRelayRunFromUb(LocalTensor<uint8_t>& ub, uint32_t ubRowBeg, uint32_t runRows,
                                               uint32_t rowStride, uint32_t slot, LocalTensor<int32_t>& staged,
                                               uint32_t fCoreIdx, uint32_t slots);
    template <bool IsReq, bool HasSf>
    __aicore__ inline void HandleFwdRows(GM_ADDR blockGM, uint32_t rows, LocalTensor<int32_t>& staged,
                                         LocalTensor<int32_t>& published, uint32_t fCoreIdx, uint32_t slots,
                                         GM_ADDR readProgress, uint32_t progressRow);
    template <bool IsReq, bool HasSf>
    __aicore__ inline void OwnerLoopO();
    __aicore__ inline OwnerRespGroups OwnerRespGrouping() const; // owner-resp 区并行消费分组（不参与时 groups == 0）
    __aicore__ inline uint32_t OwnerPeerLocal(uint32_t peerIdx) const; // owner 区编号 → 写者本地号（自槽空置）
    template <bool IsReq, bool HasSf>
    __aicore__ inline void HandleOwnerRows(GM_ADDR blockGM, uint32_t rows, GM_ADDR readProgress = nullptr,
                                           uint32_t progressRow = 0U);
    __aicore__ inline void CountLocalB1(uint32_t oCoreIdx); // B1 本地桶计数（行由 ScatterLocalEarly 直散）
    template <bool HasSf>
    __aicore__ inline void ScatterLocalEarly(); // LOCAL 行 B1 空闲窗口直散（sortedIndices+perm 源）
    __aicore__ inline void CountLocalB2();      // B2 本地计数（散位已前移 B1 窗口）
    // ── 流式生产（cat 池 + B1 窗口 early / B2 入口 late）──
    __aicore__ inline uint32_t BankCap() const; // 生产者 bank 容量（UB 预算内）
    __aicore__ inline int64_t CatMaxFlushes(int64_t cat, int64_t ranksPerSupernode, int64_t producerCnt)
        const; // 单生产者对 cat 的最大发射次数（tiling ⑬ 同式）
    __aicore__ inline int64_t CatRegionBlocks(uint32_t cat) const; // cat 区块数（tiling ⑬ 同式）
    __aicore__ inline int64_t CatBase(uint32_t cat) const;         // cat 区基块号
    __aicore__ inline int32_t CatOfDst(uint32_t dst) const;        // 请求方 rank → cat（-1 = 自身/非法）
    __aicore__ inline int32_t CatOfDIdx(uint32_t dIdx) const;      // S 目的槽 → cat（-1 = 自槽）
    __aicore__ inline uint32_t SenderCoreCnt() const;              // 发送核数（= min(sendCoreEnd_, writerSlots)）
    __aicore__ inline bool ProducerCandidate(uint32_t aiv) const;  // 生产者候选（排除中继/O 收集值班）
    __aicore__ inline uint32_t ProducerIdxOf(uint32_t aiv) const;  // 生产者枚举序号
    __aicore__ inline bool IsProducer(uint32_t aiv) const;         // 序号 < P
    template <bool HasSf>
    __aicore__ inline void RunStreamProducers(uint32_t pIdx,
                                              bool early); // early：B1 窗口水位流式；late：补齐+尾块+fin/done
    template <bool HasSf>
    __aicore__ inline void FlushBank(LocalTensor<int32_t>& st, uint32_t pIdx, uint32_t cat); // bank → 池块
    template <bool HasSf>
    __aicore__ inline void SendLoopStream(
        bool resume = false); // S 核 B2：cat 池排空 + 中继 drain + 完结（替代任务表路径；resume：续 B1 早排空状态）
    template <bool HasSf>
    __aicore__ inline void DrainEarlyWindow(); // S 核 B1 窗口提前排空：B1 协议完结后即 WJE 池块（wire 藏进追赶窗）
    template <bool IsReq, bool HasSf>
    __aicore__ inline void ProcessDestOnceStream(uint32_t k, LocalTensor<int32_t>& sflow, uint32_t myDests,
                                                 uint32_t sCoreIdx, uint32_t sCoreCnt, uint32_t ranksPerSupernode,
                                                 uint32_t fCoreCnt, uint32_t& unfinished, bool& progressed,
                                                 bool early = false);

    // ── 成员 ──
    __gm__ EngramRailCtxHead* ctxHead_{nullptr}; // 平铺 rail ctx 头（localId/supernodeId/supernodeCnt/C；
                                                 // node 表经 NodeWinAt/NodeChannelAt 访问，与推理 node table 同构）
    RankCoord me_{};
    RailTopo topo_{}; // ranksPerSupernode 感知（attr）+ 超节点数/轨道数推导（kernel 唯一权威）
    uint32_t myGlobalRank_{0};
    WinLayout winReq_{};        // req 族布局：rowStride=32、四区中 req 侧两段基址
    WinLayout winResp_{};       // resp 族布局：rowStride=respRowStride、四区中 resp 侧两段基址
    GM_ADDR localWin_{nullptr}; // = NodeWinAt(ctx, localId)（本卡 WIN 基址；node 表自槽）
    uint32_t aivId_{0};
    uint32_t totalBlocks_{1};
    int32_t numEntriesPerRank_{0};
    int64_t numTokens_{0};
    int64_t maxTokensPerRank_{1}; // 全局单卡请求数上限（attr num_max_tokens_per_rank）
    int64_t hiddenBytes_{0};
    int64_t sfBytes_{0};
    uint64_t sfOffBytes_{0}; // resp 行内 sf 起始偏移（数据区起点 + align32(hiddenBytes)，UB 侧恒 32B 对齐）
    uint64_t cap_{0};        // 收集数组容量 = recv_local_entry.dim0 = tilingData.totalRecv
    uint32_t batchRowsReq_{1};
    uint32_t batchRowsResp_{1};
    uint32_t tempBufInts_{ENTRY_BATCH_CAP}; // tempBuf_ 容量（int32 个数）
    // sStage/F 暂存环单格步距 = max(两族批块字节)：只按一族开格会把另一族批尾行
    // 溢出进相邻格，两核互踩行数据 → 异主条目错投
    int64_t stageRingStride_{0};
    uint32_t relayRingMult_{RELAY_RING_MULT_MIN}; // 环容量倍率（tiling 落表，总量预算钳 [MIN, MAX]）
    uint64_t relayRingStride_{0};                 // = relayRingMult_ × stageRingStride_（F 暂存环单槽步距）
    uint32_t relayRingRowsReq_{0};
    uint32_t relayRingRowsResp_{0};
    // S 核 4 槽流水状态（SendLoopS 入口重置；槽为本核跨目的共享，复写前 drain 该槽上一写入通道）
    uint32_t stageSeq_{0};
    uint64_t stageSlotHandle_[S_STAGE_SLOTS] = {0, 0, 0, 0};
    uint32_t sortNumTileData_{0};
    uint32_t sortTmpUbSize_{0};
    uint32_t collectCursor_{0}; // 本核收集数组游标（B1 run 级落表；C1 两遍散射全局切片）
    int64_t collectCap_{0};     // 每核收集段容量 = 本卡请求行总数 cap（与 tiling 同式）

    // 输入/输出（GM_ADDR 展开含 *，只能单声明符一行——多声明符会把后续字段退化成 __gm__ uint8_t）
    GM_ADDR indicesGM_{nullptr};
    GM_ADDR fetchedGM_{nullptr};
    GM_ADDR fetchedSfGM_{nullptr};
    GM_ADDR permOutGM_{nullptr};
    GM_ADDR sendCountsOutGM_{nullptr};
    GM_ADDR recvCountsOutGM_{nullptr};
    GM_ADDR recvLocalEntryOutGM_{nullptr};
    GM_ADDR numRecvOutGM_{nullptr};
    GM_ADDR workspaceGM_{nullptr};
    uint64_t localStorageAddr_{0};
    __gm__ uint8_t* sfTableGM_{nullptr};

    // workspace 段（与 engram_fetch_tiling.cpp 分轨段 SetRailWorkSpace 逐段一致）
    GM_ADDR sortedIndicesGM_{nullptr};
    GM_ADDR srcSortedGM_{nullptr}; // C1 伴随：recv_local_entry 每行位的来源 src（B2 S 逐行取行头 dst）
    GM_ADDR recvTokenGM_{nullptr}; // C1 伴随：recv_local_entry 每行位的请求方 token（B2 RESP 头回带）
    GM_ADDR bucketSegGM_{nullptr};
    GM_ADDR relayGM_{nullptr}; // F 核暂存环：[fCoreCnt][ranksPerSupernode 槽][mult×batchRowsResp×P_resp]——F 私有格
    GM_ADDR relayStagedGM_{nullptr}; // [fCoreCnt][ranksPerSupernode]：F 已备行数（滚动累计，F 单写）
    GM_ADDR relayDrainedGM_{nullptr}; // [fCoreCnt][ranksPerSupernode]：属主 S 核已 ack 行数（惰性批量回写，S 单写）
    GM_ADDR relayEofGM_{nullptr}; // [fCoreCnt][ranksPerSupernode]：EOF 标记（F 相位完结后写 1）
    GM_ADDR sStageGM_{nullptr};
    GM_ADDR collectFlatGM_{nullptr}; // [aivNum][cap] 扁平 32B/行收集段（= req 行原样，run 级整拷）
    GM_ADDR histBaseGM_{nullptr}; // [aivNum][world] 切片直方图/基址表（两遍散射；world ≤ histWorldCap）
    GM_ADDR srcArriveGM_{nullptr}; // world×4B：B1 每源到达计数；C1 改作 fill[]；B2 改作每源响应计数
    GM_ADDR recvPrefixGM_{nullptr};        // world+1：rdispls（int32）+ [world]=Σ recv_counts
    GM_ADDR sendPrefixGM_{nullptr};        // world+1：sdispls（int32）+ [world]=numTokens
    GM_ADDR counterScratchGM_{nullptr};    // 每核 32B：barrier 通告/收尾 done 写暂存
    GM_ADDR creditScratchGM_{nullptr};     // [sendCoreCnt][名下目的]×32B：S 信用读/计数写每目的独占格
    GM_ADDR segCountGM_{nullptr};          // [0]=taskCount, [1+c]=核 c 段数；C2 兼作 Σ 分片暂存
    GM_ADDR coreStartGM_{nullptr};         // 前缀两遍 scratch
    GM_ADDR parallelReadGM_{nullptr};      // B2 rail 区并行消费游标（按 F 分组）
    GM_ADDR parallelReadOwnerGM_{nullptr}; // B2 owner 区并行消费游标（按 O 分组）
    GM_ADDR railStageGM_{nullptr}; // B2 rail 生产块池 [pool]×ringStride（块一次一用，跨调用由 epoch 屏障回收）
    GM_ADDR railFlagGM_{nullptr}; // B2 生产块就绪位（池同宽；B2 起点清零）
    uint32_t railPoolBlocks_{0};  // 生产池容量（与 tiling 同式推导）
    int64_t railStageStride_{0};  // 生产池格步距 = resp 批行×行距（跨块合成 WJE 需行连续）
    bool useRailPool_{false};     // B2 生产池启用（rail 总块数 ≤ 池 且有生产核）
    bool useRailPoolReq_{false};  // B1 生产池启用（req 头块，同式判定）
    // ── 流式生产池：cat 分区 + 交织槽 + 控制段（tiling ⑬ 同式）──
    GM_ADDR streamCtlGM_{nullptr}; // 流式生产控制段（布局见 EarlyDoneOf）
    GM_ADDR poolFlagGM_{nullptr};  // 池就绪位（值 = 块行数；0 = 未就绪/空洞）
    GM_ADDR poolStageGM_{nullptr}; // 池块区 [pool]×railStageStride
    __aicore__ inline int64_t StreamCtlInts(int64_t aiv) const;      // 控制段 int32 个数（tiling ⑬ 同式）
    __aicore__ inline GM_ADDR CollLiveOf(uint32_t aiv) const;        // 收集水位槽（[aiv]）
    __aicore__ inline GM_ADDR CollDoneOf(uint32_t aiv) const;        // 收集终通告槽（[aiv]）
    __aicore__ inline GM_ADDR FinOf(uint32_t p, uint32_t cat) const; // 生产者 p 对 cat 的发射数终值（[P][cats]）
    __aicore__ inline GM_ADDR DoneOf(uint32_t p) const;              // 生产者 p 晚产完结槽（[P]）
    __aicore__ inline GM_ADDR EarlyDoneOf(uint32_t p); // 早产返回标志槽（[P]；S 早排空出口判定）
    uint32_t catCnt_{0};                               // cat 数 = (ranksPerSupernode-1) + (snCnt-1)
    uint32_t producerCnt_{0};                          // 生产者数 P（tiling 同式，≤ PRODUCER_CAP）
    uint32_t poolBlocks_{0};                           // 池总块数（预算钳制后）
    bool poolUnclamped_{false}; // 池未被预算钳制（钳制即禁用流式生产、回退任务表路径）
    bool useStreamPool_{false}; // 流式生产池启用（几何就绪 + 运行时三组与 tiling 一致）
    GM_ADDR sortWorkspaceGm_{nullptr};
    // bucketSeg 内部布局
    GM_ADDR segCountsGM_{nullptr}; // 每核段数头（含 taskCount 在最前）
    GM_ADDR stripsGM_{nullptr};    // 核条带 (dst,start,cnt)×3 int32
    GM_ADDR taskTableGM_{nullptr}; // 任务表 (kind,dst,start,cnt)×4 int32
    uint32_t stripCap_{0};

    // 三组边界
    uint32_t sendCoreEnd_{0};
    uint32_t fwdCoreEnd_{0};

    // UB
    AscendC::TPipe* tpipe_{nullptr};
    const EngramFetchTilingData* tiling_{nullptr}; // 排序后重建常驻缓冲时复用
    TBuf<> hcommBuf_;
    TBuf<> creditBuf_;
    TBuf<> rowBlockBuf_;
    TBuf<> indicesBuf_;
    TBuf<> statusBuf_;
    TBuf<> tempBuf_;
    TBuf<> entryBuf_;
    TBuf<> gradBuf_;
    TBuf<> flowBuf_;
    TBuf<> sFlowBuf_;
    TBuf<> producerBuf_; // 生产者私有：bank(ent/token)×cats + fill + emitCnt + 每收集核游标
    uint32_t indicesBufElems_{0};
    uint32_t flowBufBytes_{0};
    AscendC::Hcomm<COMM_PROTOCOL_UBC_CTP> hcomm_;
    int32_t evCopy2To3_[2] = {0, 0}; // WinLocalCopy 乒乓（行搬运）
    int32_t evCopy3To2_[2] = {0, 0};
    // 超时统一走 win.h 的真墙钟 WIN_TIMEOUT_US（60s）
};

/// @brief tilingData 装载与运行期派生：拓扑、双族 WIN 布局、暂存环步距
__aicore__ inline void EngramFetchTrainRailAlignedArch35::LoadTilingData(const EngramFetchTilingData* t)
{
    numEntriesPerRank_ = t->numEntriesPerRank;
    numTokens_ = t->numTokens;
    maxTokensPerRank_ = (t->numMaxTokensPerRank > 0) ? t->numMaxTokensPerRank : t->totalRecv;
    hiddenBytes_ = t->hiddenBytes;
    sfBytes_ = static_cast<uint64_t>(t->numSfPacks) * static_cast<uint64_t>(t->sfElemSize);
    // resp 行内布局：[32B 头][hidden 数据][pad→32B][sf][pad→P_resp]
    // —— sfOff 对齐保证 S 拼块时全部 UB 侧 MTE 目的地址 32B 对齐
    sfOffBytes_ = (hiddenBytes_ + UB_ALIGN - 1) / UB_ALIGN * UB_ALIGN;
    cap_ = t->totalRecv;
    batchRowsReq_ = (t->batchRowsReq > 0U) ? t->batchRowsReq : 1U;
    batchRowsResp_ = (t->batchRowsResp > 0U) ? t->batchRowsResp : 1U;
    // 纵深防御：tiling 缺省值兜下限
    relayRingMult_ = (t->relayRingMult >= RELAY_RING_MULT_MIN) ? t->relayRingMult : RELAY_RING_MULT_MIN;
    sortNumTileData_ = t->sortNumTileData;
    sortTmpUbSize_ = t->sortTmpUbSize;
    topo_ = MakeRailTopo(t->ranksPerSupernode, t->rankSize);
    SetupWinLayouts(t);
    ClampBatchRows();
    FinalizeStageRing(t);
}

// ═══ 双族布局（两族共用一个 N；req 族在前、resp 族在后；每族 rail|owner 两区）═══
__aicore__ inline void EngramFetchTrainRailAlignedArch35::SetupWinLayouts(const EngramFetchTilingData* t)
{
    const uint32_t num = (t->numRows > 0U) ? t->numRows : 1U;
    const uint32_t snCnt = topo_.supernodeCnt;
    winReq_.topo = topo_;
    winReq_.rowStride = FWD_REQ_ROW_STRIDE;
    winReq_.numRows = num;
    winReq_.areaSize = RECV_AREA_HEAD + static_cast<uint64_t>(num) * winReq_.rowStride;
    winReq_.winHead = static_cast<uint64_t>(topo_.writerSlots + EPOCH_SLOT_TAIL) * STATE_OFFSET;
    winReq_.railBase = winReq_.winHead;
    winReq_.ownBase = winReq_.railBase + static_cast<uint64_t>(snCnt) * winReq_.areaSize;
    winResp_.topo = topo_;
    winResp_.rowStride =
        static_cast<uint32_t>((ROW_HEAD_BYTES + sfOffBytes_ + sfBytes_ + UB_ALIGN - 1) / UB_ALIGN * UB_ALIGN);
    winResp_.numRows = num;
    winResp_.areaSize = RECV_AREA_HEAD + static_cast<uint64_t>(num) * winResp_.rowStride;
    winResp_.winHead = winReq_.winHead;
    winResp_.railBase = winReq_.ownBase + static_cast<uint64_t>(topo_.ranksPerSupernode) * winReq_.areaSize;
    winResp_.ownBase = winResp_.railBase + static_cast<uint64_t>(snCnt) * winResp_.areaSize;
}

// 批行数按 DataCopyExtParams.blockLen（uint16）预算收敛
__aicore__ inline void EngramFetchTrainRailAlignedArch35::ClampBatchRows()
{
    const uint32_t maxReqRows = MAX_BLOCK_LEN_BYTES / FWD_REQ_ROW_STRIDE;
    if (batchRowsReq_ > maxReqRows) {
        batchRowsReq_ = maxReqRows;
    }
    if (winResp_.rowStride > 0U) {
        const uint32_t maxRespRows = MAX_BLOCK_LEN_BYTES / winResp_.rowStride;
        if (batchRowsResp_ > maxRespRows) {
            batchRowsResp_ = maxRespRows;
        }
    }
    // 纵深防御：与 tiling floor 1 同口径——行距错配把 maxRows 钳成 0 时兜回 1，防
    // %batchRows 除零与 rows=min(...,batchRows)=0 的零行批忙转（tiling 已硬拒绝 rowStride>65504）
    if (batchRowsReq_ == 0U) {
        batchRowsReq_ = 1U;
    }
    if (batchRowsResp_ == 0U) {
        batchRowsResp_ = 1U;
    }
    ascendc_assert(batchRowsReq_ > 0U && batchRowsResp_ > 0U, "rail fwd batchRows must be positive");
}

__aicore__ inline void EngramFetchTrainRailAlignedArch35::FinalizeStageRing(const EngramFetchTilingData* t)
{
    stageRingStride_ = static_cast<int64_t>(batchRowsReq_) * FWD_REQ_ROW_STRIDE;
    const int64_t respBlock = static_cast<int64_t>(batchRowsResp_) * winResp_.rowStride;
    if (respBlock > stageRingStride_) {
        stageRingStride_ = respBlock;
    }
    // F 暂存环单槽 = mult × 批块取大：容量扩 mult 倍后，S 可攒 mult×批行数不 drain（惰性 ack）
    relayRingStride_ = static_cast<uint64_t>(relayRingMult_) * static_cast<uint64_t>(stageRingStride_);
    relayRingRowsReq_ = relayRingMult_ * batchRowsReq_;
    relayRingRowsResp_ = relayRingMult_ * batchRowsResp_;
    // B2 rail 生产块池：全部 rail 任务块总数 ≤ ceil(numTokens/resp 批行数) + 超节点数；
    // RAIL_POOL_BUDGET 内钳制（不足时 kernel 回退单核拼发路径——与 tiling 同式判定）
    {
        int64_t pool = (numTokens_ + static_cast<int64_t>(batchRowsResp_) - 1) / static_cast<int64_t>(batchRowsResp_) +
                       static_cast<int64_t>(topo_.supernodeCnt);
        const int64_t stride = (stageRingStride_ > 0) ? stageRingStride_ : 1;
        const int64_t capBlocks = RAIL_POOL_BUDGET / stride;
        if (pool > capBlocks) {
            pool = capBlocks;
        }
        if (pool < 1) {
            pool = 1;
        }
        railPoolBlocks_ = static_cast<uint32_t>(pool);
        // 池格步距 = resp 批块精确字节（跨块合成 WJE 读 [gi0·stride, +rows·rowStride) 需行连续；
        // tiling 按更大 ringStride 预算，恒覆盖）
        railStageStride_ = static_cast<int64_t>(batchRowsResp_) * static_cast<int64_t>(winResp_.rowStride);
        // 每核收集段容量 = 本卡请求行总数 cap（各 rank T 可不同，不能按本卡 numTokens 推界）；各核只写
        // 自己的段，cap 为每核硬上界（与 tiling 同式）
        collectCap_ = (cap_ > 0) ? cap_ : 1;
    }
    // 流式生产池几何（与 tiling ⑬ 同式；几何/预算任一不满足 → useStreamPool_ false 走任务表回退）
    {
        const int64_t ranksPerSupernode = static_cast<int64_t>(topo_.ranksPerSupernode);
        const int64_t snCnt = static_cast<int64_t>(topo_.supernodeCnt);
        const int64_t tilingAivNum = (t->aivNum > 0U) ? static_cast<int64_t>(t->aivNum) : 1;
        const int64_t tilingSendCoreCnt = (t->sendCoreCnt > 0U) ? static_cast<int64_t>(t->sendCoreCnt) : 1;
        const int64_t tilingFwdCoreCnt = (t->fwdCoreCnt > 0U) ? static_cast<int64_t>(t->fwdCoreCnt) : 1;
        const int64_t ownerCoreCnt = tilingAivNum - tilingSendCoreCnt - tilingFwdCoreCnt;
        int64_t cats = (ranksPerSupernode - 1) + (snCnt - 1);
        if (cats < 0) {
            cats = 0;
        }
        // 生产者候选 = 全核 - 发送核 - F 中继值班(snCnt 个) - O 收集值班(ranksPerSupernode 个)；上限 PRODUCER_CAP
        int64_t senders =
            (tilingSendCoreCnt < ranksPerSupernode + snCnt) ? tilingSendCoreCnt : ranksPerSupernode + snCnt;
        int64_t relayExcl = (snCnt < tilingFwdCoreCnt) ? snCnt : tilingFwdCoreCnt;
        int64_t oColl = (ranksPerSupernode < ownerCoreCnt) ? ranksPerSupernode : ownerCoreCnt;
        if (oColl < 0) {
            oColl = 0;
        }
        int64_t producerCandidateCnt = tilingAivNum - senders - relayExcl - oColl;
        if (producerCandidateCnt < 0) {
            producerCandidateCnt = 0;
        }
        int64_t producerCnt = (producerCandidateCnt > static_cast<int64_t>(PRODUCER_CAP)) ?
                                  static_cast<int64_t>(PRODUCER_CAP) :
                                  producerCandidateCnt;
        catCnt_ = static_cast<uint32_t>(cats);
        producerCnt_ = static_cast<uint32_t>(producerCnt);
        // 单生产者发射次数 = 均摊 + chunk 轮转量化松弛（CatMaxFlushes）；slot = k×P + p 交织
        // → 区 = maxK×P + 余量槽数（CAT_REGION_MARGIN_BLOCKS）
        int64_t boundBlocks = 0;
        if (producerCnt > 0 && cats > 0) {
            for (int64_t c = 0; c < cats; ++c) {
                boundBlocks +=
                    CatMaxFlushes(c, ranksPerSupernode, producerCnt) * producerCnt + CAT_REGION_MARGIN_BLOCKS;
            }
        }
        const int64_t stride = (stageRingStride_ > 0) ? stageRingStride_ : 1;
        const int64_t capBlocks = STREAM_POOL_BUDGET / stride;
        int64_t pool = boundBlocks;
        if (pool > capBlocks) {
            pool = capBlocks;
        }
        if (pool < 1) {
            pool = 1;
        }
        poolBlocks_ = static_cast<uint32_t>(pool);
        poolUnclamped_ = (pool == boundBlocks) && (producerCnt > 0) && (cats > 0);
    }
}

/// @brief workspace 各段基址计算（与 SetRailWorkSpace 逐段一致）
__aicore__ inline void EngramFetchTrainRailAlignedArch35::CalcWorkSpaceOffset(const EngramFetchTilingData* t)
{
    const int64_t numTokens = numTokens_;
    const uint32_t aiv = (t->aivNum > 0U) ? static_cast<uint32_t>(t->aivNum) : 1U;
    const int64_t world = static_cast<int64_t>(t->rankSize);
    const int64_t cap = cap_;
    const uint32_t ranksPerSupernode = topo_.ranksPerSupernode;
    const int64_t ringStride = stageRingStride_; // 两族批块取大（见 LoadTilingData 注释）

    int64_t off = 0;
    sortedIndicesGM_ = workspaceGM_ + off;
    off += AlignUpUb(numTokens * RAIL_I32_BYTES);
    srcSortedGM_ = workspaceGM_ + off;
    off += AlignUpUb(cap * RAIL_I32_BYTES);
    recvTokenGM_ = workspaceGM_ + off;
    off += AlignUpUb(cap * RAIL_I32_BYTES);
    const int64_t stripCap =
        (numTokens > world ? numTokens : world) / aiv + 2; // 每核段数上界：行/核 + world 切片 + 边界分裂
    stripCap_ = static_cast<uint32_t>(stripCap);
    const int64_t bucketSegBytes = AlignUpUb((1 + aiv) * RAIL_I32_BYTES) +
                                   static_cast<int64_t>(aiv) * stripCap * RAIL_STRIP_ENT_BYTES +
                                   (numTokens + aiv) * RAIL_TASK_ENT_BYTES;
    bucketSegGM_ = workspaceGM_ + off;
    off += AlignUpUb(bucketSegBytes);
    segCountsGM_ = bucketSegGM_; // [0]=taskCount, [1+c]=核 c 段数
    stripsGM_ = bucketSegGM_ + AlignUpUb((1 + aiv) * RAIL_I32_BYTES);
    taskTableGM_ = stripsGM_ + static_cast<int64_t>(aiv) * stripCap * RAIL_STRIP_ENT_BYTES;
    off = CalcRelayCtlOffsets(off, t, world, cap, aiv, ranksPerSupernode, ringStride);
    CalcSortWspOffsets(off, t, numTokens);
}

// ═══ F 暂存环 + 三表（两族分时复用：环格按 mult × 两族批块取大开，req 族在其内用小步距）═══
__aicore__ inline int64_t EngramFetchTrainRailAlignedArch35::CalcRelayCtlOffsets(
    int64_t off, const EngramFetchTilingData* t, int64_t world, int64_t cap, uint32_t aiv, uint32_t ranksPerSupernode,
    int64_t ringStride)
{
    const uint32_t relaySlots = ranksPerSupernode;
    const uint32_t fCoreCnt = (t->fwdCoreCnt > 0U) ? t->fwdCoreCnt : 1U;
    const int64_t ringSlotStride = static_cast<int64_t>(relayRingMult_) * ringStride; // 环单槽 ×mult（惰性 ack）
    relayGM_ = workspaceGM_ + off;
    off += static_cast<int64_t>(fCoreCnt) * relaySlots * ringSlotStride;
    const int64_t relayCtlInts = static_cast<int64_t>(fCoreCnt) * relaySlots;
    relayStagedGM_ = workspaceGM_ + off;
    off += AlignUpUb(relayCtlInts * RAIL_I32_BYTES);
    relayDrainedGM_ = workspaceGM_ + off;
    off += AlignUpUb(relayCtlInts * RAIL_I32_BYTES);
    relayEofGM_ = workspaceGM_ + off;
    off += AlignUpUb(relayCtlInts * RAIL_I32_BYTES);
    parallelReadGM_ = workspaceGM_ + off;
    off += AlignUpUb(static_cast<int64_t>(fCoreCnt) * RAIL_I32_BYTES);
    parallelReadOwnerGM_ = workspaceGM_ + off; // B2 owner 区并行消费游标（与三表同段清零）
    off += AlignUpUb(static_cast<int64_t>(aiv) * RAIL_I32_BYTES);
    railFlagGM_ = workspaceGM_ + off; // B2 生产块就绪位（与三表同段清零）
    off += AlignUpUb(static_cast<int64_t>(railPoolBlocks_) * RAIL_I32_BYTES);
    railStageGM_ = workspaceGM_ + off; // B2 rail 生产块池（无需清零：就绪位门控读）
    // 池格步距 = 两族批块取大（railPoolBlocks_ 与 tiling 均按此预算；req 头块按 req 批块写入、resp 按 resp 批块）
    off += static_cast<int64_t>(railPoolBlocks_) * stageRingStride_;
    sStageGM_ = workspaceGM_ + off;
    off += static_cast<int64_t>(t->sendCoreCnt) * static_cast<int64_t>(S_STAGE_SLOTS) * ringStride; // 4 槽流水
    collectFlatGM_ = workspaceGM_ + off;
    off += AlignUpUb(static_cast<int64_t>(aiv) * collectCap_ * FWD_REQ_ROW_STRIDE); // 32B/行（req 行原样）
    histBaseGM_ = workspaceGM_ + off; // 切片直方图/基址表（world ≤ histWorldCap 才使用）
    off += AlignUpUb(static_cast<int64_t>(aiv) * world * RAIL_I32_BYTES);
    srcArriveGM_ = workspaceGM_ + off;
    off += AlignUpUb(world * RAIL_I32_BYTES);
    recvPrefixGM_ = workspaceGM_ + off;
    off += AlignUpUb((world + 1) * RAIL_I32_BYTES);
    sendPrefixGM_ = workspaceGM_ + off;
    off += AlignUpUb((world + 1) * RAIL_I32_BYTES);
    counterScratchGM_ = workspaceGM_ + off;
    off += static_cast<int64_t>(aiv) * UB_ALIGN;
    // S 信用读每目的独占格：[sendCoreCnt][ceil(dests/sendCoreCnt)]×32B（持久信用前提）
    {
        const uint32_t sCoreCnt = (t->sendCoreCnt > 0U) ? t->sendCoreCnt : 1U;
        const uint32_t dests = ranksPerSupernode + static_cast<uint32_t>(world / ranksPerSupernode);
        const uint32_t maxSDests = (dests + sCoreCnt - 1U) / sCoreCnt;
        creditScratchGM_ = workspaceGM_ + off;
        off += static_cast<int64_t>(sCoreCnt) * maxSDests * UB_ALIGN;
    }
    segCountGM_ = workspaceGM_ + off;
    off += AlignUpUb(aiv * RAIL_I32_BYTES);
    coreStartGM_ = workspaceGM_ + off;
    off += AlignUpUb(aiv * RAIL_I32_BYTES);
    // 流式生产：控制段（collLive/collDone/fin/done/earlyDone）+ 池就绪位 + 池块区
    // （块区按 railStageStride 计——tiling ⑬ 按更大 ringStride 预算，恒覆盖）
    {
        const int64_t ctlInts = StreamCtlInts(static_cast<int64_t>(aiv));
        streamCtlGM_ = workspaceGM_ + off;
        off += AlignUpUb(ctlInts * RAIL_I32_BYTES);
        poolFlagGM_ = workspaceGM_ + off;
        off += AlignUpUb(static_cast<int64_t>(poolBlocks_) * RAIL_I32_BYTES);
        poolStageGM_ = workspaceGM_ + off;
        off += static_cast<int64_t>(poolBlocks_) * railStageStride_;
    }
    return off;
}

// 排序 6 段（radix 各级临时区 + 索引/伴随）
__aicore__ inline int64_t EngramFetchTrainRailAlignedArch35::CalcSortWspOffsets(int64_t off,
                                                                                const EngramFetchTilingData* t,
                                                                                int64_t numTokens)
{
    const int64_t slTileCount = static_cast<int64_t>(t->sortTileCount);
    const int64_t seg0 = AlignUpUb(SORT_RADIX_BIN_NUM * SORT_RADIX_ROUNDS * RAIL_I32_BYTES);
    const int64_t seg1 = AlignUpUb(slTileCount * SORT_RADIX_BIN_NUM * SORT_RADIX_ROUNDS * RAIL_I32_BYTES);
    const int64_t seg2 = AlignUpUb(numTokens * RAIL_I32_BYTES);
    const int64_t seg3 =
        SORT_RADIX_HIST_ARRAY_NUM * AlignUpUb(slTileCount * SORT_RADIX_BIN_NUM * SORT_RADIX_HIST_ELEM_BYTES);
    const int64_t seg4 = AlignUpUb(slTileCount * t->sortNumTileData);
    const int64_t seg5 = AlignUpUb(numTokens * RAIL_I32_BYTES);
    sortWorkspaceGm_ = workspaceGM_ + off;
    off += seg0 + seg1 + seg2 + seg3 + seg4 + seg5;
    return off;
}

__aicore__ inline void EngramFetchTrainRailAlignedArch35::InitPipeAndBuffers()
{
    const uint32_t tilingAivNum = (tiling_->aivNum > 0U) ? tiling_->aivNum : 1U;
    tpipe_->InitBuffer(hcommBuf_, HCOMM_INIT_SIZE);
    hcomm_.Init(hcommBuf_.Get<uint8_t>(), HCOMM_INIT_SIZE);

    tpipe_->InitBuffer(creditBuf_, UB_ALIGN); // 信用读自旋/标量写暂存
    uint32_t rowBlockBytes =
        static_cast<uint32_t>(stageRingStride_); // 拼行块：两族批块取大
                                                 // （req 满批 65504B > resp 块，按 resp 开会写越界）
    tpipe_->InitBuffer(rowBlockBuf_, rowBlockBytes);
    tpipe_->InitBuffer(indicesBuf_, IDX_BUF_BYTES); // 排序产物分片扫描
    indicesBufElems_ = IDX_BUF_BYTES / sizeof(int32_t);

    uint32_t statusBytes =
        static_cast<uint32_t>((RAIL_STATUS_SLOT_NUM * STATE_OFFSET +
                               static_cast<uint64_t>(tilingAivNum) * RAIL_STATUS_PER_CORE_BYTES + UB_ALIGN - 1) /
                              UB_ALIGN * UB_ALIGN);
    tpipe_->InitBuffer(statusBuf_, statusBytes);
    uint32_t coreArrayBytes = static_cast<uint32_t>(
        (((static_cast<uint64_t>(tilingAivNum) * RAIL_I32_BYTES + UB_ALIGN - 1) / UB_ALIGN * UB_ALIGN) +
         static_cast<uint64_t>(tilingAivNum) * RAIL_I32_BYTES + UB_ALIGN - 1) /
        UB_ALIGN * UB_ALIGN);
    uint32_t tempBytes =
        (statusBytes > ENTRY_BATCH_CAP * RAIL_I32_BYTES) ? statusBytes : ENTRY_BATCH_CAP * RAIL_I32_BYTES;
    if (tempBytes < coreArrayBytes) {
        tempBytes = coreArrayBytes;
    }
    tempBufInts_ = tempBytes / RAIL_I32_BYTES;
    tpipe_->InitBuffer(tempBuf_, tempBytes);        // 清零 Duplicate 源 + 前缀 scratch
    tpipe_->InitBuffer(entryBuf_, ENTRY_BUF_BYTES); // WinLocalCopy ping
    tpipe_->InitBuffer(gradBuf_, GRAD_BUF_BYTES);   // WinLocalCopy pong

    // F 组流状态：F 核暂存计数（每槽滚动 staged + 已发布 published 各 ranksPerSupernode 个 int32）
    {
        flowBufBytes_ = static_cast<uint32_t>((2ULL * topo_.ranksPerSupernode * sizeof(int32_t) + UB_ALIGN - 1) /
                                              UB_ALIGN * UB_ALIGN);
    }
    tpipe_->InitBuffer(flowBuf_, flowBufBytes_);
    // S 核每目的流状态（UB 紧凑布局，下标 k ∈ [0, myDests)，f ∈ [0, fCoreCnt)）：
    //   [0,my)=flowW [my,2my)=flowR [2my,3my)=taskIdx [3my,4my)=ownOff [4my,5my)=fin
    //   [5my,6my)=creditInFlight [6my,7my)=pendingAck
    //   [7my,7my+my×f)=drainedLocal（每流已发送数，S 私有）
    //   [7my+my×f,7my+2my×f)=ackedLocal（已回写 relayDrained 的本地镜像，dirty 判据）
    {
        uint32_t sDests = topo_.ranksPerSupernode + topo_.supernodeCnt;
        uint32_t myDests = (sDests + sendCoreEnd_ - 1U) / sendCoreEnd_;
        uint32_t sFlowInts = SflowTotalInts(myDests, fwdCoreEnd_ - sendCoreEnd_); // 尾段：rail 池块基址/目的
        tpipe_->InitBuffer(sFlowBuf_,
                           (sFlowInts * static_cast<uint32_t>(sizeof(int32_t)) + UB_ALIGN - 1) / UB_ALIGN * UB_ALIGN);
    }
    // 生产者私有状态：bank(entry,token)×cats + fill + emitCnt + 每收集核游标（PRODUCER_BUF_BYTES）
    tpipe_->InitBuffer(producerBuf_, PRODUCER_BUF_BYTES);

    evCopy2To3_[0] = static_cast<int32_t>(tpipe_->FetchEventID(AscendC::HardEvent::MTE2_MTE3));
    evCopy2To3_[1] = static_cast<int32_t>(tpipe_->FetchEventID(AscendC::HardEvent::MTE2_MTE3));
    evCopy3To2_[0] = static_cast<int32_t>(tpipe_->FetchEventID(AscendC::HardEvent::MTE3_MTE2));
    evCopy3To2_[1] = static_cast<int32_t>(tpipe_->FetchEventID(AscendC::HardEvent::MTE3_MTE2));
}

// S/F/O 三组（tiling 落表值优先，不一致按 1:2:2 比例兜底；分轨硬要求 ≥4 AIV——三组各 ≥1）
/// @brief kernel 初始化：解析平铺 rail ctx（与 tiling 双源校验，违例 trap）、装载 tiling、
///        初始化通信与 UB 缓冲
template <bool HasSf>
__aicore__ inline void EngramFetchTrainRailAlignedArch35::Init(
    GM_ADDR commContext, GM_ADDR indices, GM_ADDR fetched, GM_ADDR fetchedSf, GM_ADDR permOut, GM_ADDR sendCountsOut,
    GM_ADDR recvCountsOut, GM_ADDR recvLocalEntryOut, GM_ADDR numRecvOut, GM_ADDR workspaceGM, GM_ADDR localStorageAddr,
    GM_ADDR sfTableAddr, TPipe* pipe, const EngramFetchTilingData* tilingData)
{
    tpipe_ = pipe;
    indicesGM_ = indices;
    fetchedGM_ = fetched;
    fetchedSfGM_ = fetchedSf;
    permOutGM_ = permOut;
    sendCountsOutGM_ = sendCountsOut;
    recvCountsOutGM_ = recvCountsOut;
    recvLocalEntryOutGM_ = recvLocalEntryOut;
    numRecvOutGM_ = numRecvOut;
    workspaceGM_ = workspaceGM;
    aivId_ = AscendC::GetBlockIdx();
    totalBlocks_ = AscendC::GetBlockNum();

    // 平铺 rail ctx 解析（头部标量 + node 表，纯数据——反向 route.h 复用；
    ctxHead_ = reinterpret_cast<__gm__ EngramRailCtxHead*>(commContext);
    topo_ = MakeRailTopo(tilingData->ranksPerSupernode, tilingData->rankSize);
    uint32_t myLocal = ctxHead_->localId;
    uint32_t mySn = ctxHead_->supernodeId;
    uint32_t expectCnt = topo_.supernodeCnt;
    ascendc_assert(ctxHead_->ranksPerSupernode == topo_.ranksPerSupernode && ctxHead_->supernodeCnt == expectCnt &&
                       mySn * topo_.ranksPerSupernode + myLocal < tilingData->rankSize,
                   "rail fwd ctx mismatch: C=%u(expect %u), snCnt=%u(expect %u), world=%u", ctxHead_->ranksPerSupernode,
                   topo_.ranksPerSupernode, ctxHead_->supernodeCnt, expectCnt, tilingData->rankSize);
    myGlobalRank_ = mySn * topo_.ranksPerSupernode + myLocal; // rank = sn×C + L（头部标量拼出）
    me_ = DecodeRank(topo_, myGlobalRank_);
    localWin_ = reinterpret_cast<GM_ADDR>(NodeWinAt(reinterpret_cast<GM_ADDR>(ctxHead_), myLocal)); // node 表自槽

    GlobalTensor<int64_t> localStorageTensor;
    localStorageTensor.SetGlobalBuffer((__gm__ int64_t*)localStorageAddr);
    localStorageAddr_ = static_cast<uint64_t>(localStorageTensor.GetValue(0));
    if constexpr (HasSf) {
        GlobalTensor<int64_t> sfAddrTensor;
        sfAddrTensor.SetGlobalBuffer((__gm__ int64_t*)sfTableAddr);
        sfTableGM_ = reinterpret_cast<__gm__ uint8_t*>(static_cast<uint64_t>(sfAddrTensor.GetValue(0)));
    }

    LoadTilingData(tilingData);
#if defined(ASCENDC_OOM) && ASCENDC_OOM == 1
    RegisterEngramTrainingTables<HasSf>(localStorageAddr_, reinterpret_cast<uint64_t>(sfTableGM_), numEntriesPerRank_,
                                        hiddenBytes_, sfBytes_);
    RegisterEngramWindows(reinterpret_cast<__gm__ uint64_t*>(commContext + RAIL_CTX_WIN_OFF), myLocal,
                          topo_.writerSlots, tilingData->commBufferSize);
#endif
    CalcWorkSpaceOffset(tilingData);
    tiling_ = tilingData;

    // 三组边界：tiling 落表值（sendCoreCnt/fwdCoreCnt/ownerCoreCnt 与 aivNum 一致时优先）
    uint32_t tilingS = tilingData->sendCoreCnt;
    uint32_t tilingF = tilingData->fwdCoreCnt;
    uint32_t tilingO = tilingData->ownerCoreCnt;
    if (tilingS >= 1U && tilingF >= 1U && tilingS + tilingF + tilingO == totalBlocks_) {
        sendCoreEnd_ = tilingS;
        fwdCoreEnd_ = tilingS + tilingF;
    } else {
        sendCoreEnd_ = 0; // 触发 InitCoreGroups 兜底
    }
    InitCoreGroups(totalBlocks_, sendCoreEnd_, fwdCoreEnd_);
    InitPipeAndBuffers();
}

__aicore__ inline void EngramFetchTrainRailAlignedArch35::BarrierWriteCallDone(uint32_t doneVal)
{
    WriteWriterSlots<true>(tpipe_, creditBuf_, hcomm_, topo_, me_, reinterpret_cast<GM_ADDR>(ctxHead_), aivId_,
                           sendCoreEnd_, counterScratchGM_, doneVal);
    if (aivId_ == 0) { // epoch 槽推进（下一调用轮① 的等待目标 = 本 done 值）
        Wr32(localWin_ + static_cast<uint64_t>(topo_.writerSlots) * STATE_OFFSET, static_cast<int32_t>(doneVal));
    }
    AscendC::SyncAll<true>();
}

__aicore__ inline void EngramFetchTrainRailAlignedArch35::CheckWinHeadInvariant(uint32_t epoch)
{
    if (aivId_ != 0U) {
        return;
    }
    const uint32_t writerSlots = topo_.writerSlots;
    uint32_t doneCnt = 0;
    uint32_t clrCnt = 0;
    uint32_t laggardCnt = 0;
    uint32_t badCnt = 0;
    uint32_t firstSlot = 0;
    int32_t firstVal = 0;
    int32_t minVal = INT32_MAX;
    int32_t maxVal = INT32_MIN;
    const bool hasPrevRound = epoch >= EPOCH_DONE_BIAS;
    for (uint32_t i = 0; i < writerSlots; ++i) {
        if (IsSelfWriterSlot(topo_, me_, i)) {
            continue; // 自槽永不置位
        }
        int32_t v = Rd32(localWin_ + static_cast<uint64_t>(i) * STATE_OFFSET);
        if (v == static_cast<int32_t>(epoch)) {
            doneCnt++;
            continue;
        }
        if (v == static_cast<int32_t>(epoch + EPOCH_CLR_BIAS)) {
            clrCnt++;
            continue;
        }
        if (hasPrevRound && v == static_cast<int32_t>(epoch - 1U)) {
            laggardCnt++;
            continue;
        }
        if (v < minVal) {
            minVal = v;
        }
        if (v > maxVal) {
            maxVal = v;
        }
        if (badCnt == 0U) {
            firstSlot = i;
            firstVal = v;
        }
        badCnt++;
    }
    ascendc_assert(badCnt == 0U,
                   "rail fwd win-head GARBAGE at entry: epoch=%u, doneCnt=%u, clrCnt=%u, laggardCnt=%u, "
                   "badSlots=%u, first[slot=%u]=%d, badMin=%d, badMax=%d (legal set is {epoch-1, epoch, epoch+1})",
                   epoch, doneCnt, clrCnt, laggardCnt, badCnt, firstSlot, firstVal, minVal, maxVal);
}

// GM 段清零（[r0, r1) 个 int32，本核分片；Duplicate → DataCopy 分块——DataCopyPad 兼容非对齐尾块）
__aicore__ inline void EngramFetchTrainRailAlignedArch35::ClearGmRange(GM_ADDR base, int64_t r0, int64_t r1)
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
        // DataCopyPad：缩比测试环境 world/段数 < 批容量时尾块 n*4 非 32B 对齐——裸 DataCopy 会整块丢弃
        AscendC::DataCopyParams cp{1U, static_cast<uint16_t>(n * RAIL_I32_BYTES), 0U, 0U};
        AscendC::DataCopyPad(rangeGM, zero, cp);
        done += n;
    }
    SyncEv<AscendC::HardEvent::MTE3_S>();
}

__aicore__ inline void EngramFetchTrainRailAlignedArch35::ClearRecvAreas()
{
    // 全核分片清四区（2W 个收件区 96B 头）+ srcArrive + relay 三表
    const uint32_t ranksPerSupernode = topo_.ranksPerSupernode;
    const uint64_t areasPerFamily = static_cast<uint64_t>(topo_.supernodeCnt) + ranksPerSupernode;
    const uint64_t totalAreas = RAIL_FAMILY_NUM * areasPerFamily;
    LocalTensor<int32_t> zero = tempBuf_.Get<int32_t>();
    AscendC::Duplicate<int32_t>(zero, 0, RECV_AREA_HEAD / sizeof(int32_t));
    SyncEv<AscendC::HardEvent::V_MTE3>();
    for (uint64_t i = aivId_; i < totalAreas; i += totalBlocks_) {
        // 每族 rail|owner 两区（rail 格按源超节点号 sn'、owner 格按写者本地号 L）
        const WinLayout& wfam = (i < areasPerFamily) ? winReq_ : winResp_;
        uint64_t j = (i < areasPerFamily) ? i : i - areasPerFamily;
        GM_ADDR area = nullptr;
        if (j < topo_.supernodeCnt) {
            area = RailArea(localWin_, wfam, static_cast<uint32_t>(j));
        } else {
            area = OwnArea(localWin_, wfam, static_cast<uint32_t>(j - topo_.supernodeCnt));
        }
        GlobalTensor<int32_t> headGM;
        headGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(area));
        AscendC::DataCopyParams headCp{1U, static_cast<uint16_t>(RECV_AREA_HEAD), 0U, 0U};
        AscendC::DataCopyPad(headGM, zero, headCp);
    }
    // 全核分片清零 [base, base + ints)：各核 contiguous 分片
    const auto clearSharded = [&](GM_ADDR base, int64_t ints) __attribute__((cce_aicore))
    {
        const int64_t per = (ints + totalBlocks_ - 1) / totalBlocks_;
        const int64_t s0 = static_cast<int64_t>(aivId_) * per;
        const int64_t s1 = (s0 + per > ints) ? ints : s0 + per;
        ClearGmRange(base, s0, s1);
    };
    // srcArrive 分片清零（world×4B）
    clearSharded(srcArriveGM_, static_cast<int64_t>(topo_.world));
    // relay 三表分片清零（staged/drained/eof 连续三段，各 align32(fCoreCnt×ranksPerSupernode×4)——
    // 含段间对齐 padding 一并清零，防止未对齐时 eof 尾部残留脏值）
    const uint32_t fCnt = (fwdCoreEnd_ > sendCoreEnd_) ? (fwdCoreEnd_ - sendCoreEnd_) : 1U;
    const int64_t rawInts = static_cast<int64_t>(fCnt) * static_cast<int64_t>(ranksPerSupernode);
    const int64_t alignInts = AlignUpUb(rawInts * RAIL_I32_BYTES) / RAIL_I32_BYTES;
    clearSharded(relayStagedGM_, RAIL_RELAY_CTL_TABLES * alignInts);
    // B1 生产池就绪位清零（B2 段由 ClearRelayTables 再清——两相位分时复用同一池）
    clearSharded(railFlagGM_, static_cast<int64_t>(railPoolBlocks_));
    // 控制段（collLive/collDone/fin/done）+ 池就绪位清零（两段连续，一次分片）
    // —— B1 窗口早生产在收件区清零通告后即写这些段，必须在调用起点清；
    //    ctl 段按 tiling aivNum 计宽（与 CalcRelayCtlOffsets 同口径，防运行时核数不一致时漏清）
    const int64_t tilingAivNum = (tiling_ != nullptr && tiling_->aivNum > 0U) ? static_cast<int64_t>(tiling_->aivNum) :
                                                                                static_cast<int64_t>(totalBlocks_);
    const int64_t flagInts = AlignUpUb(static_cast<int64_t>(poolBlocks_) * RAIL_I32_BYTES) / RAIL_I32_BYTES;
    clearSharded(streamCtlGM_, AlignUpUb(StreamCtlInts(tilingAivNum) * RAIL_I32_BYTES) / RAIL_I32_BYTES + flagInts);
}

// 输入排序（SortLib 全核参与，默认硬件屏障）：排序前 Reset 让 SortLib 用满 UB，
// 排序后 Reset + 重建常驻通信缓冲
__aicore__ inline void EngramFetchTrainRailAlignedArch35::SortInputIndicesRail()
{
    tpipe_->ReleaseEventID<AscendC::HardEvent::MTE2_MTE3>(evCopy2To3_[0]);
    tpipe_->ReleaseEventID<AscendC::HardEvent::MTE2_MTE3>(evCopy2To3_[1]);
    tpipe_->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(evCopy3To2_[0]);
    tpipe_->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(evCopy3To2_[1]);
    tpipe_->Reset();

    SortLib::SortParams p;
    p.numTileData = sortNumTileData_;
    p.tileCount = (numTokens_ + sortNumTileData_ - 1U) / sortNumTileData_;
    p.activeCores =
        (p.tileCount < static_cast<int64_t>(totalBlocks_)) ? static_cast<uint32_t>(p.tileCount) : totalBlocks_;
    p.tmpUbSize = sortTmpUbSize_;
    p.totalElements = numTokens_;
    p.isSingleCore = 0;
    p.jobIndex = aivId_; // 全核模式：物理核号即 job
    p.totalJobs = totalBlocks_;
    // radix 轮数按 entry 值域裁剪（V1 反向同款）：entry ∈ [0, numEntriesPerRank×world)
    uint64_t maxKeyId = static_cast<uint64_t>(numEntriesPerRank_) * static_cast<uint64_t>(topo_.world);
    maxKeyId = (maxKeyId > 0ULL) ? maxKeyId - 1ULL : 0ULL;
    uint32_t keyBits = 0;
    while (maxKeyId != 0ULL) {
        keyBits++;
        maxKeyId >>= 1;
    }
    constexpr uint32_t kRadixBits = 8U;
    uint32_t radixRounds = (keyBits + kRadixBits - 1U) / kRadixBits;
    if (radixRounds == 0U || p.activeCores < RADIX_TRIM_MIN_CORES) {
        radixRounds = 0U; // 0 = SortLib 回退全 sizeof(ValT) 轮
    }
    p.radixRounds = radixRounds;
    SortLib::SortInvoke<int32_t, int32_t, uint32_t, false>(
        tpipe_, reinterpret_cast<__gm__ int32_t*>(indicesGM_), reinterpret_cast<__gm__ int32_t*>(sortedIndicesGM_),
        reinterpret_cast<__gm__ int32_t*>(permOutGM_), reinterpret_cast<__gm__ char*>(sortWorkspaceGm_), p);

    tpipe_->Reset();
}

// 三桶条带（阶段 A）：每核扫自己切片 → 本核条带 (dst=owner,start,cnt)
// dst 升序不变量由排序保证（entry 升序 ⇒ owner 非降序）；越界条目立即报错
// 条带落表（单段出表）：strip 表项 (owner, startRow, rowCount)；必须 Wr32（UB→MTE3 DataCopy）：
// 裸标量存 GM 只进本核 L1（写回），SyncAll 不刷数据缓存——合并核 bypass 读只见陈旧零
// 条带扫描：sortedIndices 按 owner 非降序分条带落 strip 表，返回条带数
__aicore__ inline uint32_t EngramFetchTrainRailAlignedArch35::ScanStrips(int64_t start, int64_t end, GM_ADDR strip)
{
    GlobalTensor<int32_t> sortedGM;
    sortedGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sortedIndicesGM_));
    LocalTensor<int32_t> chunk = indicesBuf_.Get<int32_t>();
    uint32_t runCnt = 0;
    int64_t pos = start;
    int32_t curOwner = -1;
    int64_t runStart = start;
    int64_t runLen = 0;
    const int32_t maxEntry =
        static_cast<int32_t>(static_cast<int64_t>(numEntriesPerRank_) * static_cast<int64_t>(topo_.world));
    while (pos < end) {
        int64_t n = end - pos;
        if (n > indicesBufElems_) {
            n = indicesBufElems_;
        }
        AscendC::DataCopyExtParams cp{1U, static_cast<uint32_t>(n * RAIL_I32_BYTES), 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
        AscendC::DataCopyPad(chunk, sortedGM[static_cast<uint32_t>(pos)], cp, pad);
        SyncEv<AscendC::HardEvent::MTE2_S>();
        for (int64_t j = 0; j < n; ++j) {
            int32_t entry = chunk.GetValue(static_cast<int32_t>(j));
            // 越界条目立即报错
            ascendc_assert(entry >= 0 && entry < maxEntry,
                           "rail fwd entry out of range: core=%u row=%lld entry=%d max=%d", aivId_, pos + j, entry,
                           maxEntry);
            int32_t owner = entry / numEntriesPerRank_;
            if (owner != curOwner) {
                // dst 非降序不变量（"每收件区恰一任务"的数学前提）：回退 = 上游被写坏——fail-fast
                ascendc_assert(curOwner < 0 || owner > curOwner,
                               "rail fwd ownerSorted not ascending: core=%u row=%lld owner=%d prev=%d", aivId_, pos + j,
                               owner, curOwner);
                if (curOwner >= 0) {
                    EmitStripRun(tpipe_, creditBuf_, strip, runCnt, curOwner, runStart, runLen);
                }
                curOwner = owner;
                runStart = pos + j;
                runLen = 0;
            }
            runLen++;
        }
        pos += n;
    }
    if (curOwner >= 0) {
        EmitStripRun(tpipe_, creditBuf_, strip, runCnt, curOwner, runStart, runLen);
    }
    return runCnt;
}

__aicore__ inline void EngramFetchTrainRailAlignedArch35::BucketClassify()
{
    int64_t per = (numTokens_ + totalBlocks_ - 1) / totalBlocks_;
    int64_t start = static_cast<int64_t>(aivId_) * per;
    int64_t end = (start + per > numTokens_) ? numTokens_ : start + per;
    if (start >= end) {
        Wr32(segCountsGM_ + (1 + aivId_) * RAIL_I32_BYTES, 0); // 空段也落表（merge 读全核段数）
        return;
    }
    ascendc_assert(numEntriesPerRank_ > 0, "rail fwd numEntriesPerRank(%d) must be positive", numEntriesPerRank_);
    GM_ADDR strip = stripsGM_ + static_cast<uint64_t>(aivId_) * stripCap_ * RAIL_STRIP_ENT_BYTES;
    uint32_t runCnt = ScanStrips(start, end, strip);
    Wr32(segCountsGM_ + (1 + aivId_) * RAIL_I32_BYTES, static_cast<int32_t>(runCnt));
}

// 任务合并键（路由收件区）：DIRECT 键=dst 本地号、RAIL 键=dst 超节点号，一区一任务
// 出合并任务：任务表项 (kind, dstRank, startRow, rowCount)
// S0 合并：同收件区相邻段合并为单一任务（每目的一条流，一区一任务；dst 升序保证同区段连续）。
// accumulateCounts=true 时同步把每条带行数累进 send_counts_out（行程编码分块归约）
__aicore__ inline void EngramFetchTrainRailAlignedArch35::MergeSegmentsBySGroup(bool accumulateCounts)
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
            // bypass 读（跨核可见性）
            GM_ADDR seg = stripsGM_ + static_cast<uint64_t>(c) * stripCap_ * RAIL_STRIP_ENT_BYTES +
                          static_cast<uint32_t>(i) * RAIL_STRIP_ENT_BYTES;
            int32_t dst = Rd32(seg);
            int32_t stripStartRow = Rd32(seg + RAIL_STRIP_START_OFF);
            int32_t len = Rd32(seg + RAIL_STRIP_LEN_OFF);
            if (accumulateCounts) {
                // send_counts_out 累加（每条带恰加一次）：host 已清零（at::zeros）
                GM_ADDR slot = sendCountsOutGM_ + static_cast<uint64_t>(dst) * UB_ALIGN;
                Wr32(slot, Rd32(slot) + len);
            }
            if (curDst >= 0 && AreaKeyOf(topo_, me_, dst) == AreaKeyOf(topo_, me_, curDst) &&
                static_cast<int64_t>(stripStartRow) == runStart + runLen) {
                runLen += len; // 同收件区且行连续 → 拼接为一个任务
            } else {
                EmitMergedTask(tpipe_, creditBuf_, topo_, me_, taskTableGM_, curDst, runStart, runLen, taskCnt);
                curDst = dst;
                runStart = stripStartRow;
                runLen = len;
            }
        }
    }
    EmitMergedTask(tpipe_, creditBuf_, topo_, me_, taskTableGM_, curDst, runStart, runLen, taskCnt);
    Wr32(segCountsGM_, static_cast<int32_t>(taskCnt));
}

// 并行两遍前缀（segCount/coreStart 作 scratch）：源 send_counts（32B 槽距），目的 sendPrefix
// （int32，[world]=numTokens）——B2 scatter 摆位 perm[sdispls[src]+k] 的唯一前置
__aicore__ inline void EngramFetchTrainRailAlignedArch35::BuildSendPrefix()
{
    int64_t world = static_cast<int64_t>(topo_.world);
    int64_t per = (world + totalBlocks_ - 1) / totalBlocks_;
    int64_t r0 = static_cast<int64_t>(aivId_) * per;
    int64_t r1 = (r0 + per > world) ? world : r0 + per;
    if (r0 >= world) {
        r0 = world; // 空段不可早退：SyncAll 要求全核到达
        r1 = world;
    }
    int64_t segSum = 0;
    for (int64_t r = r0; r < r1; ++r) {
        segSum += Rd32(sendCountsOutGM_ + r * RAIL_SEND_CNT_STRIDE); // send_counts 每项 32B 槽距
    }
    Wr32(segCountGM_ + aivId_ * RAIL_I32_BYTES, static_cast<int32_t>(segSum));
    AscendC::SyncAll<true>();
    if (aivId_ == 0) {
        int64_t base = 0;
        for (uint32_t c = 0; c < totalBlocks_; ++c) {
            Wr32(coreStartGM_ + c * RAIL_I32_BYTES, static_cast<int32_t>(base));
            base += Rd32(segCountGM_ + c * RAIL_I32_BYTES);
        }
    }
    AscendC::SyncAll<true>();
    int64_t base = Rd32(coreStartGM_ + aivId_ * RAIL_I32_BYTES);
    // 逐条 Wr32：连续复用同一 creditBuf_ 时需尾部反向同步，防 MTE3 积压下源字未读走致前缀错表
    for (int64_t r = r0; r < r1; ++r) {
        Wr32(sendPrefixGM_ + r * RAIL_I32_BYTES, static_cast<int32_t>(base));
        base += Rd32(sendCountsOutGM_ + r * RAIL_SEND_CNT_STRIDE);
    }
    if (r0 < world && r1 == world) { // 末段核补 numTokens 总量（r0<world 防空段核误写）
        Wr32(sendPrefixGM_ + world * RAIL_I32_BYTES, static_cast<int32_t>(base));
    }
}

__aicore__ inline void EngramFetchTrainRailAlignedArch35::BuildRecvPrefixFinal()
{
    int64_t world = static_cast<int64_t>(topo_.world);
    int64_t per = (world + totalBlocks_ - 1) / totalBlocks_;
    int64_t r0 = static_cast<int64_t>(aivId_) * per;
    int64_t r1 = (r0 + per > world) ? world : r0 + per;
    if (r0 >= world) {
        r0 = world;
        r1 = world;
    }
    int64_t segSum = 0;
    for (int64_t r = r0; r < r1; ++r) {
        segSum += Rd32(recvCountsOutGM_ + r * RAIL_I32_BYTES); // recv_counts_out 每项 4B
    }
    Wr32(segCountGM_ + aivId_ * RAIL_I32_BYTES, static_cast<int32_t>(segSum));
    AscendC::SyncAll<true>();
    if (aivId_ == 0) {
        int64_t base = 0;
        for (uint32_t c = 0; c < totalBlocks_; ++c) {
            Wr32(coreStartGM_ + c * RAIL_I32_BYTES, static_cast<int32_t>(base));
            base += Rd32(segCountGM_ + c * RAIL_I32_BYTES);
        }
        ascendc_assert(base <= cap_, "rail fwd owner heat overflow: total=%lld cap=%lld", base,
                       static_cast<int64_t>(cap_));
    }
    AscendC::SyncAll<true>();
    int64_t base = Rd32(coreStartGM_ + aivId_ * RAIL_I32_BYTES);
    // 逐条 Wr32：连续复用同一 creditBuf_ 时需尾部反向同步，防 MTE3 积压下源字未读走致前缀错表
    for (int64_t r = r0; r < r1; ++r) {
        Wr32(recvPrefixGM_ + r * RAIL_I32_BYTES, static_cast<int32_t>(base));
        base += Rd32(recvCountsOutGM_ + r * RAIL_I32_BYTES);
    }
    if (r0 < world && r1 == world) {
        Wr32(recvPrefixGM_ + world * RAIL_I32_BYTES, static_cast<int32_t>(base));
    }
}

// 扁平收集：req 行 32B 原样入段（同源 run 在块内行连续 → run 级一次 MTE3 整拷）。
// 收集段 = 32B/行 = req 行原样（dst/src/entry/token），C1 散射按行读 3 字段。
__aicore__ inline void EngramFetchTrainRailAlignedArch35::CollectReqRowsFromUb(AscendC::LocalTensor<int32_t> words,
                                                                               uint32_t rowStrideWords, uint32_t rows)
{
    GlobalTensor<int32_t> segGm;
    segGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(collectFlatGM_ + static_cast<uint64_t>(aivId_) *
                                                                                 collectCap_ * FWD_REQ_ROW_STRIDE));
    const bool flatRows = (rowStrideWords * RAIL_I32_BYTES == FWD_REQ_ROW_STRIDE); // req 族恒 32B 平铺
    for (uint32_t i = 0U; i < rows;) {
        int32_t src = words.GetValue(static_cast<int32_t>(i * rowStrideWords + RAIL_ROWHEAD_SRC_IDX));
        ascendc_assert(src >= 0 && src < static_cast<int32_t>(topo_.world),
                       "rail fwd collect src out of range: src=%d world=%u", src, topo_.world);
        const uint32_t run = SameFieldRunLen(words, i, rows, rowStrideWords, RAIL_ROWHEAD_SRC_IDX, src);
        GM_ADDR cntAddr = srcArriveGM_ + static_cast<uint64_t>(src) * RAIL_I32_BYTES;
        Wr32(cntAddr, Rd32(cntAddr) + static_cast<int32_t>(run)); // run 计数一次摊完
        ascendc_assert(collectCursor_ + run <= collectCap_,
                       "rail fwd collect run overflow: core=%u cursor=%u run=%u collectCap=%lld", aivId_,
                       collectCursor_, run, collectCap_);
        if (flatRows) {
            // run 行在 UB 块内 32B 连续：一次整拷入段
            AscendC::DataCopyParams cp{1U, static_cast<uint16_t>(run * FWD_REQ_ROW_STRIDE), 0U, 0U};
            AscendC::DataCopyPad(segGm[static_cast<uint64_t>(collectCursor_) * (FWD_REQ_ROW_STRIDE / RAIL_I32_BYTES)],
                                 words[static_cast<int32_t>(i * rowStrideWords)], cp);
        } else {
            // resp 族布局（非 32B 平铺）不会进本路径——防御保持逐行
            for (uint32_t j = 0U; j < run; ++j) {
                int32_t entry = words.GetValue(static_cast<int32_t>((i + j) * rowStrideWords + RAIL_ROWHEAD_ENTRY_IDX));
                int32_t token = words.GetValue(static_cast<int32_t>((i + j) * rowStrideWords + RAIL_ROWHEAD_TOKEN_IDX));
                const int32_t segStride =
                    static_cast<int32_t>(FWD_REQ_ROW_STRIDE / RAIL_I32_BYTES); // 收集段每行 int32 字数
                segGm.SetValue(static_cast<int32_t>(collectCursor_ + j) * segStride + RAIL_ROWHEAD_SRC_IDX, src);
                segGm.SetValue(static_cast<int32_t>(collectCursor_ + j) * segStride + RAIL_ROWHEAD_ENTRY_IDX, entry);
                segGm.SetValue(static_cast<int32_t>(collectCursor_ + j) * segStride + RAIL_ROWHEAD_TOKEN_IDX, token);
            }
        }
        collectCursor_ += run;
        i += run;
    }
    if (useStreamPool_) {
        // 收集水位发布（run 拷贝已入 MTE3 队列，Wr32 的 MTE3 按序其后——落地即数据先落）
        Wr32(CollLiveOf(aivId_), static_cast<int32_t>(collectCursor_));
    }
}

__aicore__ inline void EngramFetchTrainRailAlignedArch35::WriteRecvCounts()
{
    int64_t world = static_cast<int64_t>(topo_.world);
    int64_t per = (world + totalBlocks_ - 1) / totalBlocks_;
    int64_t r0 = static_cast<int64_t>(aivId_) * per;
    int64_t r1 = (r0 + per > world) ? world : r0 + per;
    for (int64_t r = r0; r < r1; ++r) {
        Wr32(recvCountsOutGM_ + r * RAIL_I32_BYTES, Rd32(srcArriveGM_ + r * RAIL_I32_BYTES));
    }
    SyncEv<AscendC::HardEvent::MTE3_S>();
}

// 本地桶行（B1 LOCAL 任务）按确定位置 rdispls[me]+k 直写（k 切片并行，位置由 k 决定而非 fill 累计）；
// entry/token 分块读入 UB，src=me 段由 Duplicate 生成常量，三条 MTE3 落位
__aicore__ inline void EngramFetchTrainRailAlignedArch35::ScatterLocalCollect()
{
    const int32_t taskCnt = Rd32(segCountsGM_);
    const int64_t base = Rd32(recvPrefixGM_ + static_cast<uint64_t>(myGlobalRank_) * RAIL_I32_BYTES);
    LocalTensor<int32_t> entUb = entryBuf_.Get<int32_t>();
    LocalTensor<int32_t> tokenUb = gradBuf_.Get<int32_t>();
    LocalTensor<int32_t> srcUb = tempBuf_.Get<int32_t>();
    GlobalTensor<int32_t> sortedGm;
    sortedGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sortedIndicesGM_));
    GlobalTensor<int32_t> permGm;
    permGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(permOutGM_));
    GlobalTensor<int32_t> entryOutGm;
    entryOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(recvLocalEntryOutGM_));
    GlobalTensor<int32_t> srcOutGm;
    srcOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(srcSortedGM_));
    GlobalTensor<int32_t> tokenOutGm;
    tokenOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(recvTokenGM_));
    // 单批行数：src 常量段 staging 在 tempBuf_；n×4B 须落在 DataCopyParams.blockLen（uint16）内
    const uint32_t blkCap =
        (tempBufInts_ < MAX_BLOCK_LEN_BYTES / RAIL_I32_BYTES) ? tempBufInts_ : MAX_BLOCK_LEN_BYTES / RAIL_I32_BYTES;
    for (int32_t t = 0; t < taskCnt; ++t) {
        GM_ADDR taskG = taskTableGM_ + static_cast<uint64_t>(t) * RAIL_TASK_ENT_BYTES;
        if (Rd32(taskG) != BUCKET_LOCAL) {
            continue;
        }
        const int64_t startRow = Rd32(taskG + RAIL_TASK_START_OFF);
        const int64_t cnt = Rd32(taskG + RAIL_TASK_LEN_OFF);
        ascendc_assert(base + cnt <= static_cast<int64_t>(cap_),
                       "rail fwd local scatter oob: base=%lld cnt=%lld cap=%llu", base, cnt,
                       static_cast<uint64_t>(cap_));
        // fill[me] = cnt（fill 单写者保持：远端段无 src=me 行）
        if (aivId_ == 0U) {
            Wr32(srcArriveGM_ + static_cast<uint64_t>(myGlobalRank_) * RAIL_I32_BYTES, static_cast<int32_t>(cnt));
        }
        const int64_t per = (cnt + totalBlocks_ - 1) / totalBlocks_;
        const int64_t k0 = static_cast<int64_t>(aivId_) * per;
        const int64_t k1 = (k0 + per > cnt) ? cnt : (k0 + per);
        for (int64_t done = k0; done < k1;) {
            uint32_t n = static_cast<uint32_t>(k1 - done);
            if (n > blkCap) {
                n = blkCap;
            }
            AscendC::DataCopyExtParams rParams{1U, n * RAIL_I32_BYTES, 0U, 0U, 0U};
            AscendC::DataCopyPadExtParams<int32_t> rPad{false, 0, 0, 0};
            AscendC::DataCopyPad(entUb, sortedGm[static_cast<uint64_t>(startRow + done)], rParams, rPad);
            AscendC::DataCopyPad(tokenUb, permGm[static_cast<uint64_t>(startRow + done)], rParams, rPad);
            AscendC::Duplicate<int32_t>(srcUb, static_cast<int32_t>(myGlobalRank_), n);
            SyncEv<AscendC::HardEvent::MTE2_MTE3>(); // MTE2 数据落地后才可供 MTE3 取源
            SyncEv<AscendC::HardEvent::V_MTE3>();    // Duplicate（矢量）落地
            AscendC::DataCopyParams outParams{1U, static_cast<uint16_t>(n * RAIL_I32_BYTES), 0U, 0U};
            AscendC::DataCopyPad(entryOutGm[static_cast<uint64_t>(base + done)], entUb, outParams);
            AscendC::DataCopyPad(srcOutGm[static_cast<uint64_t>(base + done)], srcUb, outParams);
            AscendC::DataCopyPad(tokenOutGm[static_cast<uint64_t>(base + done)], tokenUb, outParams);
            SyncEv<AscendC::HardEvent::MTE3_S>();
            SyncEv<AscendC::HardEvent::MTE3_MTE2>(); // MTE3 取源完成后才允许下一片 MTE2 复写
            done += n;
        }
    }
}

__aicore__ inline void EngramFetchTrainRailAlignedArch35::StableScatterCollect()
{
    ScatterLocalCollect(); // 本地桶直写（B1 LOCAL 行确定位直写，k 切片并行）
    constexpr int64_t histWorldCap = ENTRY_BATCH_CAP; // 直方图 UB 预算 = tempBuf 最小容量（4KB）；超限回退逐核串行扫描
    const int32_t world = static_cast<int32_t>(topo_.world);
    constexpr int32_t HIST_PER_SRC_PLANES = 2;
    const int32_t sliceBaseOff =
        (world + static_cast<int32_t>(RAIL_ALIGN_INTS) - 1) & ~(static_cast<int32_t>(RAIL_ALIGN_INTS) - 1);
    const int32_t histSegOff = HIST_PER_SRC_PLANES * sliceBaseOff;
    if (static_cast<int64_t>(histSegOff) + static_cast<int64_t>(totalBlocks_) > histWorldCap) {
        ScatterCollectSerialFallback();
        return;
    }
    Wr32(segCountGM_ + static_cast<uint64_t>(aivId_) * RAIL_I32_BYTES, static_cast<int32_t>(collectCursor_));
    AscendC::SyncAll<true>();
    LocalTensor<int32_t> hist = tempBuf_.Get<int32_t>();
    LocalTensor<int32_t> segCnt = hist[histSegOff];
    // 段计数表整表读入 UB：其后 total 累加与两遍段定位扫描均查 UB
    GlobalTensor<int32_t> segCntGm;
    segCntGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(segCountGM_));
    AscendC::DataCopyExtParams segParams{1U, static_cast<uint32_t>(totalBlocks_) * RAIL_I32_BYTES, 0U, 0U, 0U};
    AscendC::DataCopyPadExtParams<int32_t> segPad{true, 0, 0, 0};
    DataCopyPad(segCnt, segCntGm, segParams, segPad);
    SyncEv<AscendC::HardEvent::MTE2_S>();
    int64_t total = 0;
    for (uint32_t c = 0; c < totalBlocks_; ++c) {
        total += segCnt.GetValue(static_cast<int32_t>(c));
    }
    const int64_t sliceBeg = total * static_cast<int64_t>(aivId_) / static_cast<int64_t>(totalBlocks_);
    const int64_t sliceEnd = total * static_cast<int64_t>(aivId_ + 1U) / static_cast<int64_t>(totalBlocks_);
    LocalTensor<int32_t> chunk = indicesBuf_.Get<int32_t>(); // 128 行/块（4KB）
    constexpr uint32_t chunkRows = IDX_BUF_BYTES / FWD_REQ_ROW_STRIDE;
    constexpr int32_t rowWords = static_cast<int32_t>(FWD_REQ_ROW_STRIDE / RAIL_I32_BYTES); // 收集段每行 int32 字数
    // pass① 大块读（rowBlock 65KB 本相位独占；pass③ 才用作散射 staging）
    LocalTensor<int32_t> bigChunk = rowBlockBuf_.Get<int32_t>();
    // 对齐收敛
    const uint32_t bigChunkRows = (static_cast<uint32_t>(stageRingStride_) / FWD_REQ_ROW_STRIDE) & ALIGN_I32_MASK;
    GlobalTensor<int32_t> chunkGm;
    chunkGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(collectFlatGM_));
    // ① 直方图（扫自己切片）——段游标增量推进（段切换 GM 直读次数 = 段数级，
    //    而非每块 O(aiv) 定位扫描）
    for (int32_t s = 0; s < world; ++s) {
        hist.SetValue(s, 0);
    }
    SegCursor histCur;
    LocateSeg(segCnt, totalBlocks_, sliceBeg, histCur);
    for (int64_t pos = sliceBeg; pos < sliceEnd;) {
        const int64_t rows = SegChunkRows(segCnt, histCur, pos, sliceEnd, bigChunkRows);
        AscendC::DataCopyExtParams rParams{1U, static_cast<uint32_t>(rows * FWD_REQ_ROW_STRIDE), 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<int32_t> rPad{false, 0, 0, 0};
        DataCopyPad(
            bigChunk,
            chunkGm[(static_cast<uint64_t>(histCur.seg) * collectCap_ + static_cast<uint64_t>(histCur.off)) * rowWords],
            rParams, rPad);
        SyncEv<AscendC::HardEvent::MTE2_S>();
        for (int64_t row = 0; row < rows; ++row) {
            const int32_t src = bigChunk.GetValue(static_cast<int32_t>(row * rowWords + RAIL_ROWHEAD_SRC_IDX));
            ascendc_assert(src >= 0 && src < world, "rail fwd collect src out of range: src=%d world=%d", src, world);
            hist.SetValue(src, hist.GetValue(src) + 1);
        }
        SyncEv<AscendC::HardEvent::S_MTE2>();
        pos += rows;
        AdvanceSeg(segCnt, totalBlocks_, histCur, rows);
    }
    for (int32_t s = 0; s < world; ++s) {
        Wr32(histBaseGM_ + (static_cast<uint64_t>(aivId_) * static_cast<uint64_t>(world) + static_cast<uint64_t>(s)) *
                               RAIL_I32_BYTES,
             hist.GetValue(s));
    }
    AscendC::SyncAll<true>();
    // ② 切片基址（核 0 单写，直方图原位换基址）；fill[src] = Σ 直方图（CrossCheck 对账；
    //    s==me 的 fill 由 ScatterLocalCollect 直写本地行数——收集段无 src=me 行，勿覆盖）
    if (aivId_ == 0U) {
        // 整表（aiv × world）一次读入 UB 做前缀、一次写回
        const int64_t tableBytes =
            static_cast<int64_t>(totalBlocks_) * static_cast<int64_t>(world) * static_cast<int64_t>(RAIL_I32_BYTES);
        const int64_t tableBytesAligned = (tableBytes + static_cast<int64_t>(UB_ALIGN) - 1) /
                                          static_cast<int64_t>(UB_ALIGN) * static_cast<int64_t>(UB_ALIGN);
        GlobalTensor<int32_t> histBaseGm;
        histBaseGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(histBaseGM_));
        if (tableBytesAligned <= stageRingStride_) {
            LocalTensor<int32_t> table = rowBlockBuf_.Get<int32_t>(); // pass① 大块读已结束，此处空闲
            AscendC::DataCopyExtParams tableParams{1U, static_cast<uint32_t>(tableBytes), 0U, 0U, 0U};
            AscendC::DataCopyPadExtParams<int32_t> tablePad{true, 0, 0, 0};
            DataCopyPad(table, histBaseGm, tableParams, tablePad);
            SyncEv<AscendC::HardEvent::MTE2_S>();
            for (int32_t s = 0; s < world; ++s) {
                const int64_t srcBase = Rd32(recvPrefixGM_ + static_cast<uint64_t>(s) * RAIL_I32_BYTES);
                int64_t cumRows = srcBase;
                for (uint32_t c = 0; c < totalBlocks_; ++c) {
                    const int32_t histVal = table.GetValue(static_cast<int32_t>(c) * world + s);
                    table.SetValue(static_cast<int32_t>(c) * world + s, static_cast<int32_t>(cumRows));
                    cumRows += histVal;
                }
                if (static_cast<uint32_t>(s) != myGlobalRank_) {
                    Wr32(srcArriveGM_ + static_cast<uint64_t>(s) * RAIL_I32_BYTES,
                         static_cast<int32_t>(cumRows - srcBase));
                }
            }
            SyncEv<AscendC::HardEvent::S_MTE3>();
            DataCopyPad(histBaseGm, table, tableParams);
            SyncEv<AscendC::HardEvent::MTE3_S>();
        } else {
            // 逐槽回退：直方图原位换基址（与整表路径语义一致）
            for (int32_t s = 0; s < world; ++s) {
                const int64_t srcBase = Rd32(recvPrefixGM_ + static_cast<uint64_t>(s) * RAIL_I32_BYTES);
                int64_t cumRows = srcBase;
                for (uint32_t c = 0; c < totalBlocks_; ++c) {
                    GM_ADDR slot = histBaseGM_ + (static_cast<uint64_t>(c) * static_cast<uint64_t>(world) +
                                                  static_cast<uint64_t>(s)) *
                                                     RAIL_I32_BYTES;
                    const int32_t histVal = Rd32(slot);
                    Wr32(slot, static_cast<int32_t>(cumRows));
                    cumRows += histVal;
                }
                if (static_cast<uint32_t>(s) != myGlobalRank_) {
                    Wr32(srcArriveGM_ + static_cast<uint64_t>(s) * RAIL_I32_BYTES,
                         static_cast<int32_t>(cumRows - srcBase));
                }
            }
        }
    }
    AscendC::SyncAll<true>();
    // 本切片基址表整段读入 UB（紧随 hist 之后），pass③ 散射位置全查 UB
    GlobalTensor<int32_t> sliceBaseGm;
    sliceBaseGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
        histBaseGM_ + static_cast<uint64_t>(aivId_) * static_cast<uint64_t>(world) * RAIL_I32_BYTES));
    AscendC::DataCopyExtParams sliceParams{1U, static_cast<uint32_t>(world) * RAIL_I32_BYTES, 0U, 0U, 0U};
    AscendC::DataCopyPadExtParams<int32_t> slicePad{true, 0, 0, 0};
    DataCopyPad(hist[sliceBaseOff], sliceBaseGm, sliceParams, slicePad);
    SyncEv<AscendC::HardEvent::MTE2_S>();
    // srcSorted 按源分段连续（[rdispls[s], rdispls[s+1]) 全为 s），由 FillSrcSortedBySegments 分段常量填充；
    // 本相位只散射 entry/token 两平面
    FillSrcSortedBySegments();
    // ③ 绝对位散射（位置 = 本切片基址 + 切片内本源累计——无竞争）
    for (int32_t s = 0; s < world; ++s) {
        hist.SetValue(s, 0); // 复用作切片内累计
    }
    // staging（int32）：[0, blockPairs) entry / [blockPairs, 2×blockPairs) token / 其后 run 表（pos/off/len）。
    // 每个 chunk 内先把各 run 攒进 staging，再一次同步、连发全部 MTE3
    LocalTensor<int32_t> stage = rowBlockBuf_.Get<int32_t>();
    const int64_t stageInts = static_cast<int64_t>(stageRingStride_) / RAIL_I32_BYTES;
    constexpr int64_t stageRunRows = IDX_BUF_BYTES / FWD_REQ_ROW_STRIDE;
    // run 表（pos/off/len）与 entry/token 两平面须落在 staging 内：int64 判界后再转无符号（防小 staging 回绕）
    constexpr int64_t pairAlignMask = ~static_cast<int64_t>(RAIL_ALIGN_INTS - 1U);
    const int64_t pairInts = ((stageInts - RUN_TABLE_PLANES * stageRunRows) / ENTRY_TOKEN_PLANES) & pairAlignMask;
    ascendc_assert(pairInts >= static_cast<int64_t>(RAIL_ALIGN_INTS) * stageRunRows,
                   "rail fwd scatter stage too small: blockPairs=%lld", pairInts);
    const uint32_t blockPairs = static_cast<uint32_t>(pairInts);
    LocalTensor<int32_t> entStage = stage;
    LocalTensor<int32_t> tokenStage = stage[static_cast<int32_t>(blockPairs)];
    const int32_t runTableBase = static_cast<int32_t>(ENTRY_TOKEN_PLANES * blockPairs);
    const int32_t runTableInts = static_cast<int32_t>(stageRunRows);
    LocalTensor<int32_t> runPosStage = stage[runTableBase + RUN_TABLE_POS * runTableInts];
    LocalTensor<int32_t> runOffStage = stage[runTableBase + RUN_TABLE_OFF * runTableInts];
    LocalTensor<int32_t> runLenStage = stage[runTableBase + RUN_TABLE_LEN * runTableInts];
    GlobalTensor<int32_t> entryOutGm;
    entryOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(recvLocalEntryOutGM_));
    GlobalTensor<int32_t> tokenOutGm;
    tokenOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(recvTokenGM_));
    // 段游标增量推进（同 pass①）——块源 indicesBuf 128 行
    SegCursor scatterCur;
    LocateSeg(segCnt, totalBlocks_, sliceBeg, scatterCur);
    for (int64_t pos = sliceBeg; pos < sliceEnd;) {
        const int64_t rows = SegChunkRows(segCnt, scatterCur, pos, sliceEnd, chunkRows);
        AscendC::DataCopyExtParams rParams{1U, static_cast<uint32_t>(rows * FWD_REQ_ROW_STRIDE), 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<int32_t> rPad{false, 0, 0, 0};
        DataCopyPad(
            chunk,
            chunkGm[(static_cast<uint64_t>(scatterCur.seg) * collectCap_ + static_cast<uint64_t>(scatterCur.off)) *
                    rowWords],
            rParams, rPad);
        SyncEv<AscendC::HardEvent::MTE2_S>();
        int32_t runCnt = 0;
        int32_t staged = 0;
        for (int64_t row = 0; row < rows;) {
            const int32_t src = chunk.GetValue(static_cast<int32_t>(row * rowWords + RAIL_ROWHEAD_SRC_IDX));
            ascendc_assert(src >= 0 && src < world, "rail fwd scatter src out of range: src=%d world=%d", src, world);
            const uint32_t run = SameFieldRunLen(chunk, static_cast<uint32_t>(row), static_cast<uint32_t>(rows),
                                                 rowWords, static_cast<int32_t>(RAIL_ROWHEAD_SRC_IDX), src);
            // 绝对位 = 本切片基址（UB）+ 切片内本源累计
            const int64_t base = hist.GetValue(src);
            const int64_t scatterPos = static_cast<int64_t>(hist.GetValue(sliceBaseOff + src)) + base;
            ascendc_assert(scatterPos >= 0 && scatterPos + static_cast<int64_t>(run) <= static_cast<int64_t>(cap_),
                           "rail fwd scatter pos oob: core=%u src=%d scatterPos=%lld run=%u cap=%llu total=%lld",
                           aivId_, src, scatterPos, run, static_cast<uint64_t>(cap_), total);
            // 每个 run 的平面起点 32B 对齐
            staged = (staged + static_cast<int32_t>(RAIL_ALIGN_INTS) - 1) / static_cast<int32_t>(RAIL_ALIGN_INTS) *
                     static_cast<int32_t>(RAIL_ALIGN_INTS);
            ascendc_assert(staged + static_cast<int32_t>(run) <= static_cast<int32_t>(blockPairs),
                           "rail fwd scatter stage overflow: staged=%d run=%u blockPairs=%u", staged, run, blockPairs);
            for (uint32_t runRow = 0U; runRow < run; ++runRow) {
                entStage.SetValue(
                    static_cast<int32_t>(staged + runRow),
                    chunk.GetValue(static_cast<int32_t>((row + runRow) * rowWords + RAIL_ROWHEAD_ENTRY_IDX)));
                tokenStage.SetValue(
                    static_cast<int32_t>(staged + runRow),
                    chunk.GetValue(static_cast<int32_t>((row + runRow) * rowWords + RAIL_ROWHEAD_TOKEN_IDX)));
            }
            runPosStage.SetValue(runCnt, static_cast<int32_t>(scatterPos));
            runOffStage.SetValue(runCnt, staged);
            runLenStage.SetValue(runCnt, static_cast<int32_t>(run));
            ++runCnt;
            staged += static_cast<int32_t>(run);
            hist.SetValue(src, static_cast<int32_t>(base + run));
            row += run;
        }
        SyncEv<AscendC::HardEvent::S_MTE3>();
        for (int32_t runIdx = 0; runIdx < runCnt; ++runIdx) {
            AscendC::DataCopyParams outParams{1U, static_cast<uint16_t>(runLenStage.GetValue(runIdx) * RAIL_I32_BYTES),
                                              0U, 0U};
            const int64_t dstPos = static_cast<int64_t>(runPosStage.GetValue(runIdx));
            const int32_t runOff = runOffStage.GetValue(runIdx);
            DataCopyPad(entryOutGm[static_cast<uint64_t>(dstPos)], entStage[runOff], outParams);
            DataCopyPad(tokenOutGm[static_cast<uint64_t>(dstPos)], tokenStage[runOff], outParams);
        }
        SyncEv<AscendC::HardEvent::MTE3_S>();
        SyncEv<AscendC::HardEvent::S_MTE2>();
        pos += rows;
        AdvanceSeg(segCnt, totalBlocks_, scatterCur, rows);
    }
}

// srcSorted 分段常量填充：位置 [rdispls[s], rdispls[s+1]) 全为 s（稳定散射的按源分段性质）。
// 各核按位置切片 [g0, g1) 扫描相交段，每段（≤ 64KB 分片）一次 Duplicate + MTE3。
__aicore__ inline void EngramFetchTrainRailAlignedArch35::FillSrcSortedBySegments()
{
    const int32_t world = static_cast<int32_t>(topo_.world);
    const int64_t numRecv = Rd32(recvPrefixGM_ + static_cast<uint64_t>(world) * RAIL_I32_BYTES);
    const int64_t sliceBeg = numRecv * static_cast<int64_t>(aivId_) / static_cast<int64_t>(totalBlocks_);
    const int64_t sliceEnd = numRecv * static_cast<int64_t>(aivId_ + 1U) / static_cast<int64_t>(totalBlocks_);
    LocalTensor<int32_t> fillBuf = rowBlockBuf_.Get<int32_t>();
    // 行块 UB（rowBlockBuf_）容量 = stageRingStride_ 字节（小通信缓冲时不足 64KB）：单次填充按实际容量钳制，
    // 单次 MTE3 ≤ MAX_BLOCK_LEN_BYTES
    constexpr int64_t maxFillInts = static_cast<int64_t>(MAX_BLOCK_LEN_BYTES) / RAIL_I32_BYTES;
    const int64_t stageFillInts = static_cast<int64_t>(stageRingStride_) / RAIL_I32_BYTES;
    const int64_t fillBufInts = (stageFillInts < maxFillInts) ? stageFillInts : maxFillInts;
    GlobalTensor<int32_t> srcOutGm;
    srcOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(srcSortedGM_));
    // segEnd = rdispls[seg + 1]：当前源段的结束位置
    int32_t seg = 0;
    int64_t segEnd = Rd32(recvPrefixGM_ + RAIL_I32_BYTES);
    int64_t pos = sliceBeg;
    while (pos < sliceEnd) {
        while (pos >= segEnd) {
            ascendc_assert(seg < world, "rail fwd srcSorted fill: pos=%lld beyond rdispls[world]=%lld", pos, numRecv);
            ++seg;
            segEnd = Rd32(recvPrefixGM_ + static_cast<uint64_t>(seg + 1) * RAIL_I32_BYTES);
        }
        const int64_t segSliceEnd = (sliceEnd < segEnd) ? sliceEnd : segEnd;
        for (int64_t done = pos; done < segSliceEnd;) {
            int64_t rows = segSliceEnd - done;
            if (rows > fillBufInts) {
                rows = fillBufInts;
            }
            AscendC::Duplicate<int32_t>(fillBuf, seg, static_cast<int32_t>(rows));
            SyncEv<AscendC::HardEvent::V_MTE3>();
            AscendC::DataCopyParams outParams{1U, static_cast<uint16_t>(rows * RAIL_I32_BYTES), 0U, 0U};
            DataCopyPad(srcOutGm[static_cast<uint64_t>(done)], fillBuf, outParams);
            SyncEv<AscendC::HardEvent::MTE3_V>(); // 下一次 Duplicate 复写 fillBuf 前，MTE3 须已取走源数据
            done += rows;
        }
        pos = segSliceEnd;
    }
    SyncEv<AscendC::HardEvent::MTE3_S>(); // rowBlockBuf_ 随后复用作 pass③ staging（标量写）
}

// 大 world 回退：逐核扫自己段 + 每源单写者 fill 累计（读扁平 32B 行）
__aicore__ inline void EngramFetchTrainRailAlignedArch35::ScatterCollectSerialFallback()
{
    if (collectCursor_ == 0U) {
        return;
    }
    GM_ADDR segBase = collectFlatGM_ + static_cast<uint64_t>(aivId_) * collectCap_ * FWD_REQ_ROW_STRIDE;
    LocalTensor<int32_t> chunk = indicesBuf_.Get<int32_t>();
    constexpr uint32_t chunkRows = IDX_BUF_BYTES / FWD_REQ_ROW_STRIDE;
    const uint32_t rowWords = FWD_REQ_ROW_STRIDE / RAIL_I32_BYTES;
    LocalTensor<int32_t> stage = rowBlockBuf_.Get<int32_t>();
    const uint32_t stageInts = static_cast<uint32_t>(stageRingStride_) / RAIL_I32_BYTES;
    const uint32_t blockPairs = (stageInts / 3U) & ALIGN_I32_MASK;
    LocalTensor<int32_t> entStage = stage;
    LocalTensor<int32_t> srcStage = stage[static_cast<int32_t>(blockPairs)];
    LocalTensor<int32_t> tokenStage = stage[static_cast<int32_t>(2U * blockPairs)];
    GlobalTensor<int32_t> chunkGm;
    chunkGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(segBase));
    GlobalTensor<int32_t> entryOutGm;
    entryOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(recvLocalEntryOutGM_));
    GlobalTensor<int32_t> srcOutGm;
    srcOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(srcSortedGM_));
    GlobalTensor<int32_t> tokenOutGm;
    tokenOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(recvTokenGM_));
    for (uint32_t p = 0; p < collectCursor_; p += chunkRows) {
        uint32_t n = (collectCursor_ - p < chunkRows) ? (collectCursor_ - p) : chunkRows;
        AscendC::DataCopyExtParams rParams{1U, static_cast<uint32_t>(n * FWD_REQ_ROW_STRIDE), 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<int32_t> rPad{false, 0, 0, 0};
        AscendC::DataCopyPad(chunk, chunkGm[static_cast<uint64_t>(p) * rowWords], rParams, rPad);
        SyncEv<AscendC::HardEvent::MTE2_S>();
        for (uint32_t i = 0; i < n;) {
            int32_t src = chunk.GetValue(static_cast<int32_t>(i * rowWords + RAIL_ROWHEAD_SRC_IDX));
            ascendc_assert(src >= 0 && src < static_cast<int32_t>(topo_.world),
                           "rail fwd serial scatter src out of range: src=%d world=%u", src, topo_.world);
            uint32_t run = 1U;
            while (i + run < n &&
                   chunk.GetValue(static_cast<int32_t>((i + run) * rowWords + RAIL_ROWHEAD_SRC_IDX)) == src) {
                ++run;
            }
            GM_ADDR fillAddr = srcArriveGM_ + static_cast<uint64_t>(src) * RAIL_I32_BYTES;
            int32_t fill = Rd32(fillAddr);
            int64_t base = Rd32(recvPrefixGM_ + static_cast<uint64_t>(src) * RAIL_I32_BYTES);
            int64_t scatterPos = base + fill;
            ascendc_assert(scatterPos >= 0 && scatterPos + static_cast<int64_t>(run) <= static_cast<int64_t>(cap_),
                           "rail fwd scatter pos oob: core=%u src=%d fill=%d scatterPos=%lld run=%u cap=%llu cursor=%u",
                           aivId_, src, fill, scatterPos, run, static_cast<uint64_t>(cap_), collectCursor_);
            for (uint32_t j = 0; j < run; ++j) {
                entStage.SetValue(static_cast<int32_t>(j),
                                  chunk.GetValue(static_cast<int32_t>((i + j) * rowWords + RAIL_ROWHEAD_ENTRY_IDX)));
                tokenStage.SetValue(static_cast<int32_t>(j),
                                    chunk.GetValue(static_cast<int32_t>((i + j) * rowWords + RAIL_ROWHEAD_TOKEN_IDX)));
            }
            AscendC::Duplicate<int32_t>(srcStage, src, run);
            SyncEv<AscendC::HardEvent::S_MTE3>();
            SyncEv<AscendC::HardEvent::V_MTE3>();
            AscendC::DataCopyParams outParams{1U, static_cast<uint16_t>(run * RAIL_I32_BYTES), 0U, 0U};
            AscendC::DataCopyPad(entryOutGm[static_cast<uint64_t>(scatterPos)], entStage, outParams);
            AscendC::DataCopyPad(srcOutGm[static_cast<uint64_t>(scatterPos)], srcStage, outParams);
            AscendC::DataCopyPad(tokenOutGm[static_cast<uint64_t>(scatterPos)], tokenStage, outParams);
            SyncEv<AscendC::HardEvent::MTE3_S>();
            int32_t nextFill = fill + static_cast<int32_t>(run);
            Wr32(fillAddr, nextFill);
            i += run;
        }
        SyncEv<AscendC::HardEvent::S_MTE2>();
    }
}

__aicore__ inline void EngramFetchTrainRailAlignedArch35::CrossCheckFillAndClear()
{
    int64_t world = static_cast<int64_t>(topo_.world);
    int64_t per = (world + totalBlocks_ - 1) / totalBlocks_;
    int64_t r0 = static_cast<int64_t>(aivId_) * per;
    int64_t r1 = (r0 + per > world) ? world : r0 + per;
    for (int64_t r = r0; r < r1; ++r) {
        int32_t fill = Rd32(srcArriveGM_ + r * RAIL_I32_BYTES);
        int32_t cnt = Rd32(recvCountsOutGM_ + r * RAIL_I32_BYTES);
        ascendc_assert(fill == cnt, "rail fwd accounting mismatch: src=%lld fill=%d recv_counts=%d", r, fill, cnt);
    }
    AscendC::SyncAll<true>();
    ClearGmRange(srcArriveGM_, r0, r1); // 归零 → B2 每源响应计数
}

// B2 任务条带：每核扫自己 world 切片的 recv_counts（4B），非零源出条带 (dst=src,start=rdispl,cnt)
__aicore__ inline void EngramFetchTrainRailAlignedArch35::BuildRespStrips()
{
    int64_t world = static_cast<int64_t>(topo_.world);
    int64_t per = (world + totalBlocks_ - 1) / totalBlocks_;
    int64_t r0 = static_cast<int64_t>(aivId_) * per;
    int64_t r1 = (r0 + per > world) ? world : r0 + per;
    if (r0 >= world) {
        r0 = world;
        r1 = world;
    }
    GM_ADDR strip = stripsGM_ + static_cast<uint64_t>(aivId_) * stripCap_ * RAIL_STRIP_ENT_BYTES;
    uint32_t runCnt = 0;
    for (int64_t r = r0; r < r1; ++r) {
        int32_t cnt = Rd32(recvCountsOutGM_ + r * RAIL_I32_BYTES);
        if (cnt <= 0) {
            continue;
        }
        Wr32(strip + runCnt * RAIL_STRIP_ENT_BYTES + 0, static_cast<int32_t>(r));
        Wr32(strip + runCnt * RAIL_STRIP_ENT_BYTES + RAIL_STRIP_START_OFF, Rd32(recvPrefixGM_ + r * RAIL_I32_BYTES));
        Wr32(strip + runCnt * RAIL_STRIP_ENT_BYTES + RAIL_STRIP_LEN_OFF, cnt);
        runCnt++;
    }
    Wr32(segCountsGM_ + (1 + aivId_) * RAIL_I32_BYTES, static_cast<int32_t>(runCnt));
}

__aicore__ inline void EngramFetchTrainRailAlignedArch35::ClearRelayTables()
{
    const uint32_t ranksPerSupernode = topo_.ranksPerSupernode;
    const uint32_t fCnt = (fwdCoreEnd_ > sendCoreEnd_) ? (fwdCoreEnd_ - sendCoreEnd_) : 1U;
    const int64_t rawInts = static_cast<int64_t>(fCnt) * static_cast<int64_t>(ranksPerSupernode);
    const int64_t alignInts = (rawInts * RAIL_I32_BYTES + UB_ALIGN - 1) / UB_ALIGN * UB_ALIGN / RAIL_I32_BYTES;
    const int64_t parallelInts =
        (static_cast<int64_t>(fCnt) * RAIL_I32_BYTES + UB_ALIGN - 1) / UB_ALIGN * UB_ALIGN / RAIL_I32_BYTES;
    const int64_t ownerParallelInts =
        (static_cast<int64_t>(totalBlocks_) * RAIL_I32_BYTES + UB_ALIGN - 1) / UB_ALIGN * UB_ALIGN / RAIL_I32_BYTES;
    const int64_t railFlagInts =
        (static_cast<int64_t>(railPoolBlocks_) * RAIL_I32_BYTES + UB_ALIGN - 1) / UB_ALIGN * UB_ALIGN / RAIL_I32_BYTES;
    const int64_t ctlCnt = RAIL_RELAY_CTL_TABLES * alignInts + parallelInts + ownerParallelInts + railFlagInts;
    int64_t per = (ctlCnt + totalBlocks_ - 1) / totalBlocks_;
    int64_t s0 = static_cast<int64_t>(aivId_) * per;
    int64_t s1 = (s0 + per > ctlCnt) ? ctlCnt : s0 + per;
    ClearGmRange(relayStagedGM_, s0, s1);
}

// B2 散位：token 已由 REQ 携带并在 RESP 头回带，行序不再参与摆位；直投行由当前
// 消费核原子累加 srcArrive，转发行只由目的 rank 的 O 核计数，避免跨 rank 双计。
// —— 调用方保证：本函数只入队 MTE3，块内所有行返回后由调用方 SyncEv<MTE3_S> 再复用 UB
template <bool HasSf>
__aicore__ inline void EngramFetchTrainRailAlignedArch35::ScatterRespRowsFromUb(AscendC::LocalTensor<uint8_t> ub,
                                                                                uint32_t rowStride, uint32_t rows)
{
    LocalTensor<int32_t> words = ub.ReinterpretCast<int32_t>();
    const uint32_t rowStrideWords = rowStride / RAIL_I32_BYTES;
    const uint32_t hiddenBytes32 = static_cast<uint32_t>(hiddenBytes_);
    const uint32_t sfBytes32 = static_cast<uint32_t>(sfBytes_);
    GlobalTensor<uint8_t> fetchedGm;
    fetchedGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(fetchedGM_));
    GlobalTensor<uint8_t> sfGm;
    if constexpr (HasSf) {
        sfGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(fetchedSfGM_));
    }
    for (uint32_t i = 0U; i < rows;) {
        if (words.GetValue(static_cast<int32_t>(i * rowStrideWords)) < 0) {
            ++i; // 哨兵填充行（尾块补齐，dst=-1）——不计 srcArrive、不散位
            continue;
        }
        int32_t src = words.GetValue(static_cast<int32_t>(i * rowStrideWords + RAIL_ROWHEAD_SRC_IDX));
        uint32_t run = 1U;
        while (i + run < rows) {
            int32_t s2 = words.GetValue(static_cast<int32_t>((i + run) * rowStrideWords + RAIL_ROWHEAD_SRC_IDX));
            if (s2 != src || words.GetValue(static_cast<int32_t>((i + run) * rowStrideWords)) < 0) {
                break;
            }
            ++run;
        }
        GM_ADDR cntAddr = srcArriveGM_ + static_cast<uint64_t>(src) * RAIL_I32_BYTES;
        (void)AscendC::AtomicAdd(reinterpret_cast<__gm__ int32_t*>(cntAddr), static_cast<int32_t>(run));
        for (uint32_t done = 0U; done < run;) {
            int32_t token = words.GetValue(static_cast<int32_t>((i + done) * rowStrideWords + RAIL_ROWHEAD_TOKEN_IDX));
            ascendc_assert(token >= 0 && token < numTokens_, "rail fwd resp token out of range: token=%d T=%lld", token,
                           numTokens_);
            uint32_t ubOff = (i + done) * rowStride + ROW_HEAD_BYTES;
            AscendC::DataCopyExtParams dParams{1U, hiddenBytes32, 0U, 0U, 0U};
            AscendC::DataCopyPad(fetchedGm[static_cast<uint64_t>(token) * hiddenBytes_], ub[ubOff], dParams);
            if constexpr (HasSf) {
                AscendC::DataCopyExtParams sfParams{1U, sfBytes32, 0U, 0U, 0U};
                AscendC::DataCopyPad(sfGm[static_cast<uint64_t>(token) * sfBytes_], ub[ubOff + sfOffBytes_], sfParams);
            }
            ++done;
        }
        i += run;
    }
}

// 本地段（src=自己）直读直散：entry/token 成对批量入 UB，一次批量 MTE2 读表 + 逐行 MTE3 落 fetched
template <bool HasSf>
__aicore__ inline void EngramFetchTrainRailAlignedArch35::ScatterLocalRespRowsBatched(LocalTensor<int32_t>& pairs,
                                                                                      uint32_t pairCap, uint32_t rows,
                                                                                      uint32_t blockOffBytes,
                                                                                      uint32_t dataStride)
{
    LocalTensor<uint8_t> block = rowBlockBuf_.Get<uint8_t>()[blockOffBytes];
    GlobalTensor<uint8_t> dataGm;
    dataGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(reinterpret_cast<GM_ADDR>(localStorageAddr_)));
    GlobalTensor<uint8_t> fetchedGm;
    fetchedGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(fetchedGM_));
    const bool fastRowCopy = (hiddenBytes_ % UB_ALIGN == 0U);
    AscendC::DataCopyParams fastParams{1U, static_cast<uint16_t>(hiddenBytes_ / UB_ALIGN), 0U, 0U};
    AscendC::DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
    AscendC::DataCopyExtParams dataParams{1U, static_cast<uint32_t>(hiddenBytes_), 0U, 0U, 0U};
    GlobalTensor<uint8_t> sfGm;
    GlobalTensor<uint8_t> fetchedSfGm;
    AscendC::DataCopyExtParams sfParams{1U, static_cast<uint32_t>(sfBytes_), 0U, 0U, 0U};
    if constexpr (HasSf) {
        sfGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(sfTableGM_));
        fetchedSfGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(fetchedSfGM_));
    }
    for (uint32_t row = 0U; row < rows; ++row) {
        const int32_t local =
            pairs.GetValue(static_cast<int32_t>(row)) - static_cast<int32_t>(myGlobalRank_) * numEntriesPerRank_;
        const int32_t token = pairs.GetValue(static_cast<int32_t>(pairCap + row));
        ascendc_assert(local >= 0 && local < numEntriesPerRank_, "rail fwd local entry out of range: entry=%d local=%d",
                       pairs.GetValue(static_cast<int32_t>(row)), local);
        ascendc_assert(token >= 0 && token < numTokens_, "rail fwd local token out of range: token=%d", token);
        const uint64_t ubOff = static_cast<uint64_t>(row) * dataStride;
        if (fastRowCopy) {
            DataCopy(block[ubOff], dataGm[static_cast<uint64_t>(local) * hiddenBytes_], fastParams);
        } else {
            DataCopyPad(block[ubOff], dataGm[static_cast<uint64_t>(local) * hiddenBytes_], dataParams, pad);
        }
        if constexpr (HasSf) {
            DataCopyPad(block[ubOff + sfOffBytes_], sfGm[static_cast<uint64_t>(local) * sfBytes_], sfParams, pad);
        }
    }
    SyncEv<AscendC::HardEvent::MTE2_MTE3>();
    for (uint32_t row = 0U; row < rows; ++row) {
        const int32_t token = pairs.GetValue(static_cast<int32_t>(pairCap + row));
        const uint64_t ubOff = static_cast<uint64_t>(row) * dataStride;
        DataCopyPad(fetchedGm[static_cast<uint64_t>(token) * hiddenBytes_], block[ubOff], dataParams);
        if constexpr (HasSf) {
            DataCopyPad(fetchedSfGm[static_cast<uint64_t>(token) * sfBytes_], block[ubOff + sfOffBytes_], sfParams);
        }
    }
    SyncEv<AscendC::HardEvent::MTE3_S>();
}

// 本地行块暂存行距：数据区 + SF 区各 32B 对齐
__aicore__ inline uint32_t EngramFetchTrainRailAlignedArch35::LocalScatterRowStride() const
{
    uint32_t stride = static_cast<uint32_t>(sfOffBytes_);
    if (sfBytes_ > 0U) {
        stride += static_cast<uint32_t>(AlignUpUb(sfBytes_));
    }
    return stride;
}

// 本核目的状态表初始化 + 任务 → 目的登记；返回未完结核数。
// sflow 布局（下标 k ∈ [0, myDests)，f ∈ [0, fCoreCnt)，my = myDests）：
// [0,my)=flowW [my,2my)=flowR [2my,3my)=taskIdx(−1 无任务) [3my,4my)=ownOff [4my,5my)=fin
// [5my,6my)=creditInFlight [6my,7my)=pendingAck
// [7my,7my+my×f)=drainedLocal（每流已发送数） [7my+my×f,7my+2my×f)=ackedLocal（已回写镜像）
__aicore__ inline uint32_t EngramFetchTrainRailAlignedArch35::InitSflowTaskTable(LocalTensor<int32_t>& sflow,
                                                                                 uint32_t myDests, int32_t taskCnt,
                                                                                 uint32_t sCoreIdx, uint32_t sCoreCnt,
                                                                                 uint32_t ranksPerSupernode,
                                                                                 uint32_t dests, uint32_t blockRows)
{
    const uint32_t fCoreCnt = (fwdCoreEnd_ > sendCoreEnd_) ? (fwdCoreEnd_ - sendCoreEnd_) : 1U;
    for (uint32_t i = 0; i < SflowTotalInts(myDests, fCoreCnt); ++i) {
        sflow.SetValue(static_cast<int32_t>(i), 0);
    }
    for (uint32_t k = 0; k < myDests; ++k) {
        sflow.SetValue(SflowSegIdx(SFLOW_SEG_TASK_IDX, myDests, k), -1);
    }
    uint32_t unfinished = 0;
    for (uint32_t k = 0; k < myDests; ++k) {
        uint32_t dIdx = sCoreIdx + k * sCoreCnt;
        bool selfSlot = (dIdx < ranksPerSupernode && dIdx == me_.local) ||
                        (dIdx >= ranksPerSupernode && dIdx == ranksPerSupernode + me_.supernode);
        if (selfSlot) {
            sflow.SetValue(SflowSegIdx(SFLOW_SEG_FWD_FIN, myDests, k), 1); // 自槽空置——永不完结工作
        } else {
            unfinished++;
        }
    }
    // 扫任务表一遍：任务 → 统一目的编号 → 属主核登记（任务按收件区合并，每目的 ≤1 任务）
    int64_t railBase = 0; // 前序 rail 任务累计块数（生产池全局限块号基址，按任务表顺序拼接）
    for (int32_t taskIdx = 0; taskIdx < taskCnt; ++taskIdx) {
        GM_ADDR taskG = taskTableGM_ + static_cast<uint64_t>(taskIdx) * RAIL_TASK_ENT_BYTES;
        int32_t kindV = Rd32(taskG);
        uint32_t dst = static_cast<uint32_t>(Rd32(taskG + RAIL_TASK_DST_OFF));
        RankCoord d = DecodeRank(topo_, dst);
        uint32_t dIdx = 0;
        if (static_cast<BucketKind>(kindV) == BUCKET_DIRECT) {
            dIdx = d.local; // 同伴卡 → owner 槽
        } else {
            dIdx = ranksPerSupernode + d.supernode; // 轨道槽（dst 超节点的同 L 卡；LOCAL 落自槽，跳过）
        }
        if (static_cast<BucketKind>(kindV) == BUCKET_RAIL) {
            const int64_t cnt = Rd32(taskG + RAIL_TASK_LEN_OFF);
            const int64_t blocks = (cnt + static_cast<int64_t>(blockRows) - 1) / blockRows;
            if (dIdx < dests && dIdx % sCoreCnt == sCoreIdx) {
                // 本核任务的池块基址（sflow 尾段 [7my+2my·f, +my)）——DIRECT 亦入池
                sflow.SetValue(SflowPoolBaseIdx(myDests, fCoreCnt, dIdx / sCoreCnt), static_cast<int32_t>(railBase));
            }
            railBase += blocks;
        }
        // 防御：dst 非法（上游产出垃圾）时 dIdx 越界——守卫内嵌（越界写会腐蚀 sflow 邻域 UB）
        if (dIdx < dests && dIdx % sCoreCnt == sCoreIdx) {
            // 同区第二任务 = 条带碎片化：按目的覆盖注册会静默丢行（本地桶例外——O 直读全表）
            int32_t regSlot = SflowSegIdx(SFLOW_SEG_TASK_IDX, myDests, dIdx / sCoreCnt);
            int32_t prev = sflow.GetValue(regSlot);
            ascendc_assert(prev < 0 || static_cast<BucketKind>(kindV) == BUCKET_LOCAL,
                           "rail fwd fragmented tasks on dest %u: task=%d shadows prev=%d, rows lost", dIdx, taskIdx,
                           prev);
            sflow.SetValue(regSlot, taskIdx);
        }
    }
    return unfinished;
}

// 目的 → 通道句柄/对端收件区（算术直出；自槽不可达——映射排除；node 表 = S 核目的编号 d 同表直查）
template <bool IsReq>
__aicore__ inline void EngramFetchTrainRailAlignedArch35::DestAddrOf(uint32_t dIdx, uint64_t& handle, GM_ADDR& area)
{
    const WinLayout& wfam = IsReq ? winReq_ : winResp_;
    GM_ADDR ctxBase = reinterpret_cast<GM_ADDR>(ctxHead_);
    handle = NodeChannelAt(ctxBase, dIdx);
    if (dIdx < topo_.ranksPerSupernode) { // owner 槽 L'：写同伴 owner 族[myL]
        area = reinterpret_cast<GM_ADDR>(NodeWinAt(ctxBase, dIdx)) + wfam.ownBase +
               static_cast<uint64_t>(me_.local) * wfam.areaSize;
    } else { // 轨道槽 sn'：写轨道对端（sn' 超节点的同 L 卡）rail 族[mySn]
        area = reinterpret_cast<GM_ADDR>(NodeWinAt(ctxBase, dIdx)) + wfam.railBase +
               static_cast<uint64_t>(me_.supernode) * wfam.areaSize;
    }
}

// S 信用读每目的独占格：[sCoreIdx × maxSDests + k]×32B（maxSDests = ceil(dests/sCoreCnt)）
// —— 持久信用的前提：跨目的不互踩，在途读跨轮存活
__aicore__ inline GM_ADDR EngramFetchTrainRailAlignedArch35::CreditScratchOf(uint32_t sCoreIdx, uint32_t k,
                                                                             uint32_t sCoreCnt, uint32_t dests)
{
    const uint32_t maxSDests = (dests + sCoreCnt - 1U) / sCoreCnt;
    return creditScratchGM_ + static_cast<uint64_t>(sCoreIdx * maxSDests + k) * UB_ALIGN;
}

// 拼好的批块 → sStage 暂存（4 槽流水）→ 远程写本目的；槽将复写前先 drain 该槽上一批的通道
// （WriteNbi 非阻塞取源——源格被通道取走前不得复写；本核跨目的共享 4 槽，均摊每 4 批一次 drain）
__aicore__ inline void EngramFetchTrainRailAlignedArch35::SendStagedBlock(RowSender& sender, uint64_t handle,
                                                                          GM_ADDR area, LocalTensor<uint8_t>& block,
                                                                          uint32_t rows, uint32_t rowStride,
                                                                          uint32_t sCoreIdx)
{
    const uint32_t slot = stageSeq_ & (S_STAGE_SLOTS - 1U);
    const uint64_t prevHandle = stageSlotHandle_[slot];
    if (prevHandle != 0U) {
        sender.DrainChannel(prevHandle); // 复写前先排空该槽上一批的通道（本槽源安全）
    }
    GM_ADDR stage = sStageGM_ + static_cast<uint64_t>(sCoreIdx * S_STAGE_SLOTS + slot) * stageRingStride_;
    GlobalTensor<uint8_t> stageGm;
    stageGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(stage));
    AscendC::DataCopyExtParams sParams{1U, rows * rowStride, 0U, 0U, 0U};
    AscendC::DataCopyPad(stageGm, block, sParams);
    SyncEv<AscendC::HardEvent::MTE3_S>();
    sender.SendBatch(handle, area, stage, rows);
    stageSlotHandle_[slot] = handle;
    ++stageSeq_;
}

// B1 生产拼块（REQ 头块，与 SendOwnReqRows 拼块同构，落 GM 池格）：
// entry/token 伴随批量读 → 逐行 4 字头（dst/src/entry/token）→ 一次 MTE3 整块落池格。
__aicore__ inline void EngramFetchTrainRailAlignedArch35::BuildReqBlockToStage(int64_t rowStart, uint32_t rows,
                                                                               GM_ADDR stage)
{
    const uint32_t rowStride = winReq_.rowStride;
    const uint32_t rowStrideWords = rowStride / RAIL_I32_BYTES;
    LocalTensor<int32_t> head = rowBlockBuf_.Get<int32_t>();
    LocalTensor<int32_t> headBlk = entryBuf_.Get<int32_t>();
    LocalTensor<int32_t> entUb = headBlk;
    LocalTensor<int32_t> tokenUb = headBlk[static_cast<int32_t>(RAIL_COLLECT_STAGE_PAIRS)];
    GlobalTensor<uint8_t> stageGm;
    stageGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(stage));
    uint32_t done = 0;
    while (done < rows) {
        uint32_t n = (rows - done > RAIL_COLLECT_STAGE_PAIRS) ? RAIL_COLLECT_STAGE_PAIRS : (rows - done);
        AscendC::DataCopyExtParams rParams{1U, n * RAIL_I32_BYTES, 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<int32_t> rPad{false, 0, 0, 0};
        GlobalTensor<int32_t> srcGm;
        srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
            sortedIndicesGM_ + static_cast<uint64_t>(rowStart + done) * RAIL_I32_BYTES));
        AscendC::DataCopyPad(entUb, srcGm, rParams, rPad);
        GlobalTensor<int32_t> tokenGm;
        tokenGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(permOutGM_ + static_cast<uint64_t>(rowStart + done) * RAIL_I32_BYTES));
        AscendC::DataCopyPad(tokenUb, tokenGm, rParams, rPad);
        SyncEv<AscendC::HardEvent::MTE2_S>();
        for (uint32_t j = 0; j < n; ++j) {
            int32_t entry = entUb.GetValue(static_cast<int32_t>(j));
            int32_t token = tokenUb.GetValue(static_cast<int32_t>(j));
            int32_t rowDst = entry / numEntriesPerRank_;
            head.SetValue(static_cast<int32_t>((done + j) * rowStrideWords), rowDst);
            head.SetValue(static_cast<int32_t>((done + j) * rowStrideWords + RAIL_ROWHEAD_SRC_IDX),
                          static_cast<int32_t>(myGlobalRank_));
            head.SetValue(static_cast<int32_t>((done + j) * rowStrideWords + RAIL_ROWHEAD_ENTRY_IDX), entry);
            head.SetValue(static_cast<int32_t>((done + j) * rowStrideWords + RAIL_ROWHEAD_TOKEN_IDX), token);
        }
        done += n;
        if (done < rows) {
            SyncEv<AscendC::HardEvent::S_MTE2>();
        }
    }
    SyncEv<AscendC::HardEvent::S_MTE3>();
    AscendC::DataCopyExtParams sParams{1U, rows * rowStride, 0U, 0U, 0U};
    AscendC::DataCopyPad(stageGm, rowBlockBuf_.Get<uint8_t>(), sParams);
    SyncEv<AscendC::HardEvent::MTE3_S>();
}

// REQ 自有桶行：纯 32B 头（dst 逐行算——同区任务可跨多个 dst；entry 骑头部保留区 +8）。
// entry 分块批量读（一次 MTE2 替代逐行 GM 读；1024 行/块 ≤ indicesBuf 容量）
__aicore__ inline void EngramFetchTrainRailAlignedArch35::SendOwnReqRows(RowSender& sender, uint64_t handle,
                                                                         GM_ADDR area, LocalTensor<uint8_t>& block,
                                                                         LocalTensor<int32_t>& head, uint32_t rows,
                                                                         int64_t taskStart, int64_t off,
                                                                         uint32_t sCoreIdx)
{
    const uint32_t rowStride = winReq_.rowStride;
    const uint32_t rowStrideWords = rowStride / RAIL_I32_BYTES; // 行距按 int32 字数（行头填充用）
    LocalTensor<int32_t> headBlk = entryBuf_.Get<int32_t>();
    LocalTensor<int32_t> entUb = headBlk;
    LocalTensor<int32_t> tokenUb = headBlk[static_cast<int32_t>(RAIL_COLLECT_STAGE_PAIRS)];
    uint32_t done = 0;
    while (done < rows) {
        uint32_t n = (rows - done > RAIL_COLLECT_STAGE_PAIRS) ? RAIL_COLLECT_STAGE_PAIRS : (rows - done);
        GlobalTensor<int32_t> srcGm;
        srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
            sortedIndicesGM_ + static_cast<uint64_t>(taskStart + off + done) * RAIL_I32_BYTES));
        AscendC::DataCopyExtParams rParams{1U, n * RAIL_I32_BYTES, 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<int32_t> rPad{false, 0, 0, 0};
        AscendC::DataCopyPad(entUb, srcGm, rParams, rPad);
        GlobalTensor<int32_t> tokenGm;
        tokenGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
            permOutGM_ + static_cast<uint64_t>(taskStart + off + done) * RAIL_I32_BYTES));
        AscendC::DataCopyPad(tokenUb, tokenGm, rParams, rPad);
        SyncEv<AscendC::HardEvent::MTE2_S>();
        for (uint32_t j = 0; j < n; ++j) {
            int32_t entry = entUb.GetValue(static_cast<int32_t>(j));
            int32_t token = tokenUb.GetValue(static_cast<int32_t>(j));
            int32_t rowDst = entry / numEntriesPerRank_;
            head.SetValue(static_cast<int32_t>((done + j) * rowStrideWords), rowDst);
            head.SetValue(static_cast<int32_t>((done + j) * rowStrideWords + RAIL_ROWHEAD_SRC_IDX),
                          static_cast<int32_t>(myGlobalRank_));
            head.SetValue(static_cast<int32_t>((done + j) * rowStrideWords + RAIL_ROWHEAD_ENTRY_IDX), entry);
            head.SetValue(static_cast<int32_t>((done + j) * rowStrideWords + RAIL_ROWHEAD_TOKEN_IDX), token);
        }
        done += n;
        if (done < rows) {
            SyncEv<AscendC::HardEvent::S_MTE2>(); // 下一块复写 entUb 前回收 S 读
        }
    }
    SyncEv<AscendC::HardEvent::S_MTE3>();
    SendStagedBlock(sender, handle, area, block, rows, rowStride, sCoreIdx);
}

// RESP 自有桶行：行头 dst 从 srcSorted 伴随取（同区任务跨多请求者）；
// 行数据 = 本地表行（+SF），读入 block 的 +32B 处（UB 侧恒 32B 对齐）。
// entry/dst/token 伴随三数组分块批量读（entryBuf 容量）
template <bool HasSf>
__aicore__ inline void EngramFetchTrainRailAlignedArch35::SendOwnRespRows(RowSender& sender, uint64_t handle,
                                                                          GM_ADDR area, LocalTensor<uint8_t>& block,
                                                                          LocalTensor<int32_t>& head, uint32_t rows,
                                                                          int64_t taskStart, int64_t off,
                                                                          uint32_t sCoreIdx)
{
    const uint32_t rowStride = winResp_.rowStride;
    const uint32_t rowStrideWords = rowStride / RAIL_I32_BYTES; // 行距按 int32 字数（行头填充用）
    const uint32_t rowHeadBytes = ROW_HEAD_BYTES;
    GlobalTensor<uint8_t> dataGm;
    dataGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(localStorageAddr_));
    AscendC::DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
    const uint32_t hiddenBytes32 = static_cast<uint32_t>(hiddenBytes_);
    const uint32_t sfBytes32 = static_cast<uint32_t>(sfBytes_);
    const bool fastRowCopy =
        (hiddenBytes_ % UB_ALIGN == 0) && ((rowStride % UB_ALIGN) == 0) && ((rowHeadBytes % UB_ALIGN) == 0);
    AscendC::DataCopyParams fastParams{1U, static_cast<uint16_t>(hiddenBytes_ / UB_ALIGN), 0U, 0U};
    LocalTensor<int32_t> headBlk = entryBuf_.Get<int32_t>();
    LocalTensor<int32_t> entUb = headBlk;
    LocalTensor<int32_t> dstUb = headBlk[static_cast<int32_t>(RAIL_COLLECT_STAGE_PAIRS)];
    LocalTensor<int32_t> tokenUb = headBlk[static_cast<int32_t>(2U * RAIL_COLLECT_STAGE_PAIRS)];
    uint32_t done = 0;
    while (done < rows) {
        uint32_t n = (rows - done > RAIL_COLLECT_STAGE_PAIRS) ? RAIL_COLLECT_STAGE_PAIRS : (rows - done);
        AscendC::DataCopyExtParams rParams{1U, n * RAIL_I32_BYTES, 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<int32_t> rPad{false, 0, 0, 0};
        GlobalTensor<int32_t> entGm;
        entGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
            recvLocalEntryOutGM_ + static_cast<uint64_t>(taskStart + off + done) * RAIL_I32_BYTES));
        AscendC::DataCopyPad(entUb, entGm, rParams, rPad);
        GlobalTensor<int32_t> dstGm;
        dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
            srcSortedGM_ + static_cast<uint64_t>(taskStart + off + done) * RAIL_I32_BYTES));
        AscendC::DataCopyPad(dstUb, dstGm, rParams, rPad);
        GlobalTensor<int32_t> tokenGm;
        tokenGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
            recvTokenGM_ + static_cast<uint64_t>(taskStart + off + done) * RAIL_I32_BYTES));
        AscendC::DataCopyPad(tokenUb, tokenGm, rParams, rPad);
        SyncEv<AscendC::HardEvent::MTE2_S>();
        for (uint32_t j = 0; j < n; ++j) {
            int32_t entry = entUb.GetValue(static_cast<int32_t>(j));
            int32_t rowDst = dstUb.GetValue(static_cast<int32_t>(j));
            int32_t token = tokenUb.GetValue(static_cast<int32_t>(j));
            ascendc_assert(token >= 0, "rail fwd resp token negative: token=%d",
                           token); // 请求方 token，上界由请求方校验
            int32_t local = entry - static_cast<int32_t>(myGlobalRank_) * numEntriesPerRank_;
            ascendc_assert(local >= 0 && local < numEntriesPerRank_,
                           "rail fwd resp entry out of range: entry=%d local=%d", entry, local);
            head.SetValue(static_cast<int32_t>((done + j) * rowStrideWords), rowDst);
            head.SetValue(static_cast<int32_t>((done + j) * rowStrideWords + RAIL_ROWHEAD_SRC_IDX),
                          static_cast<int32_t>(myGlobalRank_));
            head.SetValue(static_cast<int32_t>((done + j) * rowStrideWords + RAIL_ROWHEAD_TOKEN_IDX), token);
            AscendC::DataCopyExtParams dParams{1U, hiddenBytes32, 0U, 0U, 0U};
            if (fastRowCopy) { // 对齐走 DataCopy 快路径（Pad 描述符引擎处理慢）
                AscendC::DataCopy(block[static_cast<uint64_t>(done + j) * rowStride + rowHeadBytes],
                                  dataGm[static_cast<uint64_t>(local) * hiddenBytes_], fastParams);
            } else {
                AscendC::DataCopyPad(block[static_cast<uint64_t>(done + j) * rowStride + rowHeadBytes],
                                     dataGm[static_cast<uint64_t>(local) * hiddenBytes_], dParams, pad);
            }
            if constexpr (HasSf) {
                GlobalTensor<uint8_t> sfGm;
                sfGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(sfTableGM_));
                AscendC::DataCopyExtParams sfParams{1U, sfBytes32, 0U, 0U, 0U};
                AscendC::DataCopyPad(block[static_cast<uint64_t>(done + j) * rowStride + rowHeadBytes + sfOffBytes_],
                                     sfGm[static_cast<uint64_t>(local) * sfBytes_], sfParams, pad);
            }
        }
        done += n;
        if (done < rows) {
            SyncEv<AscendC::HardEvent::S_MTE2>(); // 下一块复写 headBlk 前回收 S 读
        }
    }
    SyncEv<AscendC::HardEvent::MTE2_MTE3>();
    SyncEv<AscendC::HardEvent::S_MTE3>();
    SendStagedBlock(sender, handle, area, block, rows, rowStride, sCoreIdx);
}

// B2 生产拼块（与 SendOwnRespRows 拼块同构，落 GM stage 而非 sStage 槽）：
// 头 + 本地表行数据入 UB 块 → 一次 MTE3 整块落池格。返回时全部 MTE2/MTE3 已同步——
// 调用方置就绪位后发送方可直接 WJE 取源。
template <bool HasSf>
__aicore__ inline void EngramFetchTrainRailAlignedArch35::BuildRespBlockToStage(int64_t rowStart, uint32_t rows,
                                                                                GM_ADDR stage)
{
    const uint32_t rowStride = winResp_.rowStride;
    const uint32_t rowStrideWords = rowStride / RAIL_I32_BYTES;
    const uint32_t rowHeadBytes = ROW_HEAD_BYTES;
    GlobalTensor<uint8_t> dataGm;
    dataGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(localStorageAddr_));
    AscendC::DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
    const uint32_t hiddenBytes32 = static_cast<uint32_t>(hiddenBytes_);
    const uint32_t sfBytes32 = static_cast<uint32_t>(sfBytes_);
    const bool fastRowCopy =
        (hiddenBytes_ % UB_ALIGN == 0) && ((rowStride % UB_ALIGN) == 0) && ((rowHeadBytes % UB_ALIGN) == 0);
    AscendC::DataCopyParams fastParams{1U, static_cast<uint16_t>(hiddenBytes_ / UB_ALIGN), 0U, 0U};
    LocalTensor<uint8_t> block = rowBlockBuf_.Get<uint8_t>();
    LocalTensor<int32_t> head = rowBlockBuf_.Get<int32_t>();
    LocalTensor<int32_t> headBlk = entryBuf_.Get<int32_t>();
    LocalTensor<int32_t> entUb = headBlk;
    LocalTensor<int32_t> dstUb = headBlk[static_cast<int32_t>(RAIL_COLLECT_STAGE_PAIRS)];
    LocalTensor<int32_t> tokenUb = headBlk[static_cast<int32_t>(2U * RAIL_COLLECT_STAGE_PAIRS)];
    GlobalTensor<uint8_t> stageGm;
    stageGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(stage));
    uint32_t done = 0;
    while (done < rows) {
        uint32_t n = (rows - done > RAIL_COLLECT_STAGE_PAIRS) ? RAIL_COLLECT_STAGE_PAIRS : (rows - done);
        AscendC::DataCopyExtParams rParams{1U, n * RAIL_I32_BYTES, 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<int32_t> rPad{false, 0, 0, 0};
        GlobalTensor<int32_t> entGm;
        entGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
            recvLocalEntryOutGM_ + static_cast<uint64_t>(rowStart + done) * RAIL_I32_BYTES));
        AscendC::DataCopyPad(entUb, entGm, rParams, rPad);
        GlobalTensor<int32_t> dstGm;
        dstGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(srcSortedGM_ + static_cast<uint64_t>(rowStart + done) * RAIL_I32_BYTES));
        AscendC::DataCopyPad(dstUb, dstGm, rParams, rPad);
        GlobalTensor<int32_t> tokenGm;
        tokenGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(recvTokenGM_ + static_cast<uint64_t>(rowStart + done) * RAIL_I32_BYTES));
        AscendC::DataCopyPad(tokenUb, tokenGm, rParams, rPad);
        SyncEv<AscendC::HardEvent::MTE2_S>();
        for (uint32_t j = 0; j < n; ++j) {
            int32_t entry = entUb.GetValue(static_cast<int32_t>(j));
            int32_t rowDst = dstUb.GetValue(static_cast<int32_t>(j));
            int32_t token = tokenUb.GetValue(static_cast<int32_t>(j));
            ascendc_assert(token >= 0, "rail fwd resp token negative: token=%d",
                           token); // 请求方 token，上界由请求方校验
            int32_t local = entry - static_cast<int32_t>(myGlobalRank_) * numEntriesPerRank_;
            ascendc_assert(local >= 0 && local < numEntriesPerRank_,
                           "rail fwd resp entry out of range: entry=%d local=%d", entry, local);
            head.SetValue(static_cast<int32_t>((done + j) * rowStrideWords), rowDst);
            head.SetValue(static_cast<int32_t>((done + j) * rowStrideWords + RAIL_ROWHEAD_SRC_IDX),
                          static_cast<int32_t>(myGlobalRank_));
            head.SetValue(static_cast<int32_t>((done + j) * rowStrideWords + RAIL_ROWHEAD_TOKEN_IDX), token);
            AscendC::DataCopyExtParams dParams{1U, hiddenBytes32, 0U, 0U, 0U};
            if (fastRowCopy) { // 对齐走 DataCopy 快路径（Pad 描述符引擎处理慢）
                AscendC::DataCopy(block[static_cast<uint64_t>(done + j) * rowStride + rowHeadBytes],
                                  dataGm[static_cast<uint64_t>(local) * hiddenBytes_], fastParams);
            } else {
                AscendC::DataCopyPad(block[static_cast<uint64_t>(done + j) * rowStride + rowHeadBytes],
                                     dataGm[static_cast<uint64_t>(local) * hiddenBytes_], dParams, pad);
            }
            if constexpr (HasSf) {
                GlobalTensor<uint8_t> sfGm;
                sfGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(sfTableGM_));
                AscendC::DataCopyExtParams sfParams{1U, sfBytes32, 0U, 0U, 0U};
                AscendC::DataCopyPad(block[static_cast<uint64_t>(done + j) * rowStride + rowHeadBytes + sfOffBytes_],
                                     sfGm[static_cast<uint64_t>(local) * sfBytes_], sfParams, pad);
            }
        }
        done += n;
        if (done < rows) {
            SyncEv<AscendC::HardEvent::S_MTE2>(); // 下一块复写 headBlk 前回收 S 读
        }
    }
    SyncEv<AscendC::HardEvent::MTE2_MTE3>();
    SyncEv<AscendC::HardEvent::S_MTE3>();
    AscendC::DataCopyExtParams sParams{1U, rows * rowStride, 0U, 0U, 0U};
    AscendC::DataCopyPad(stageGm, block, sParams);
    SyncEv<AscendC::HardEvent::MTE3_S>();
}

// rail 生产者：非发送核把 rail 任务按块拼进生产池（B1=req 头块 / B2=resp 数据块）。
// 全局限块号按任务表顺序拼接，静态分派 gi mod P；就绪位门控发送方取块。
// 池不足（总块数 > 池）时生产者退出、发送方回退任务表拼发路径——两侧同式判定，无双态分裂。
template <bool IsReq, bool HasSf>
__aicore__ inline void EngramFetchTrainRailAlignedArch35::RunRailProducers(uint32_t producerIdx, uint32_t producerCnt)
{
    if (producerCnt == 0U) {
        return;
    }
    const uint32_t blockRows = IsReq ? batchRowsReq_ : batchRowsResp_;
    // 池格步距按相位：req 头块 = req 批行×32B（跨块合成 WJE 需行连续）；resp = resp 批行×行距。
    // 两相位分时复用同一池区（B1 WJE 在 B2 生产前已由发送方 Finish drain 排空）
    const int64_t poolStride =
        IsReq ? (static_cast<int64_t>(batchRowsReq_) * static_cast<int64_t>(winReq_.rowStride)) : railStageStride_;
    const int32_t taskCnt = Rd32(segCountsGM_);
    int64_t totalBlocks = 0;
    for (int32_t t = 0; t < taskCnt; ++t) {
        GM_ADDR taskG = taskTableGM_ + static_cast<uint64_t>(t) * RAIL_TASK_ENT_BYTES;
        if (Rd32(taskG) != BUCKET_RAIL) {
            continue;
        }
        const int64_t cnt = Rd32(taskG + RAIL_TASK_LEN_OFF);
        totalBlocks += (cnt + static_cast<int64_t>(blockRows) - 1) / static_cast<int64_t>(blockRows);
    }
    if (totalBlocks > static_cast<int64_t>(railPoolBlocks_)) {
        return; // 池不足——发送方回退任务表路径（同式判定）
    }
    int64_t base = 0;
    for (int32_t t = 0; t < taskCnt; ++t) {
        GM_ADDR taskG = taskTableGM_ + static_cast<uint64_t>(t) * RAIL_TASK_ENT_BYTES;
        if (Rd32(taskG) != BUCKET_RAIL) {
            continue;
        }
        const int64_t startRow = Rd32(taskG + RAIL_TASK_START_OFF);
        const int64_t cnt = Rd32(taskG + RAIL_TASK_LEN_OFF);
        const int64_t blocks = (cnt + static_cast<int64_t>(blockRows) - 1) / static_cast<int64_t>(blockRows);
        for (int64_t gi = base + static_cast<int64_t>(producerIdx); gi < base + blocks;
             gi += static_cast<int64_t>(producerCnt)) {
            const int64_t off = (gi - base) * static_cast<int64_t>(blockRows);
            uint32_t rows =
                static_cast<uint32_t>((cnt - off > static_cast<int64_t>(blockRows)) ? blockRows : (cnt - off));
            if constexpr (IsReq) {
                BuildReqBlockToStage(startRow + off, rows, railStageGM_ + static_cast<uint64_t>(gi) * poolStride);
            } else {
                BuildRespBlockToStage<HasSf>(startRow + off, rows,
                                             railStageGM_ + static_cast<uint64_t>(gi) * poolStride);
            }
            Wr32(railFlagGM_ + static_cast<uint64_t>(gi) * RAIL_I32_BYTES, 1);
        }
        base += blocks;
    }
}

// ═══════════ 流式生产（B1 窗口 early + B2 入口 late；cat 交织池）═══════════
// producerBuf_ 布局（int32）：[0, cats×cap)=bankEnt [cats×cap, 2×)=bankTok [2×, 3×)=bankDst
//   [3×cap·cats, +cats)=fill [+cats, +cats)=emitCnt [+2cats, +aivNum)=每收集核游标
__aicore__ inline uint32_t EngramFetchTrainRailAlignedArch35::BankCap() const
{
    const uint32_t cats = (catCnt_ > 0U) ? catCnt_ : 1U;
    const int64_t budget = PRODUCER_BUF_INTS - PRODUCER_CTL_ARRAYS * static_cast<int64_t>(cats) -
                           static_cast<int64_t>(totalBlocks_) - PRODUCER_BUF_MARGIN;
    int64_t cap = budget / (PRODUCER_BANK_ARRAYS * static_cast<int64_t>(cats));
    if (cap > static_cast<int64_t>(batchRowsResp_)) {
        cap = batchRowsResp_;
    }
    if (cap < 1) {
        cap = 1;
    }
    return static_cast<uint32_t>(cap);
}

__aicore__ inline int64_t EngramFetchTrainRailAlignedArch35::CatRegionBlocks(uint32_t cat) const
{
    const int64_t ranksPerSupernode = static_cast<int64_t>(topo_.ranksPerSupernode);
    const int64_t producerCnt = (producerCnt_ > 0U) ? static_cast<int64_t>(producerCnt_) : 1;
    return CatMaxFlushes(static_cast<int64_t>(cat), ranksPerSupernode, producerCnt) * producerCnt +
           CAT_REGION_MARGIN_BLOCKS;
}

// 单生产者对某 cat 的最大发射（满 bank flush）次数——池区定尺依据（tiling ⑬ 必须同式）。
// cat 行数严格上界：池行是对端请求本卡取的 resp 行（收集段 = dst==self 的 req 行），超内 cat = 单 peer
// 请求数 ≤ maxTokensPerRank；跨超 cat = 对端超节点全部 rank 请求数 ≤ ranksPerSupernode×maxTokensPerRank；
// 均不超过本卡接收容量 cap。128 行 chunk 按 j mod P 分给生产者，单生产者每段最多比
// 均摊多 1 个 chunk；承载该 cat 的收集段数：超内 cat = 1 个 O 区；跨超 cat = 1 个 rail 区 + (ranksPerSupernode-1)
// 个 O 区（经超内 peer 中继的行）。每段松弛 WAVE_CHUNK_ROWS 行 → rowsPerProducer = rowsBound/P + 128×段数；
// maxK = ceil(rowsPerProducer/flushRows)+1（+1 = 尾块）。flushRows = BankCap()：bank 满即发射（≤ batch）。
__aicore__ inline int64_t EngramFetchTrainRailAlignedArch35::CatMaxFlushes(int64_t cat, int64_t ranksPerSupernode,
                                                                           int64_t producerCnt) const
{
    const int64_t batch = static_cast<int64_t>(batchRowsResp_);
    const int64_t flushRows = static_cast<int64_t>(BankCap());
    const int64_t catCap = (cat < ranksPerSupernode - 1) ? maxTokensPerRank_ : ranksPerSupernode * maxTokensPerRank_;
    const int64_t rowsBound = ((catCap < cap_) ? catCap : cap_) + batch;
    const int64_t segSlack =
        static_cast<int64_t>(WAVE_CHUNK_ROWS) * ((cat < ranksPerSupernode - 1) ? 1 : ranksPerSupernode);
    const int64_t rowsPerProducer = rowsBound / producerCnt + segSlack;
    return (rowsPerProducer + flushRows - 1) / flushRows + 1;
}

__aicore__ inline int64_t EngramFetchTrainRailAlignedArch35::CatBase(uint32_t cat) const
{
    int64_t base = 0;
    for (uint32_t c = 0; c < cat; ++c) {
        base += CatRegionBlocks(c);
    }
    return base;
}

// 流式生产控制段布局：[collLive(aiv)][collDone(aiv)][fin P×cats][done P][earlyDone P]（tiling ⑬ 同式）
__aicore__ inline int64_t EngramFetchTrainRailAlignedArch35::StreamCtlInts(int64_t aiv) const
{
    return STREAM_CTL_PER_CORE_ARRAYS * aiv +
           static_cast<int64_t>(producerCnt_) * (static_cast<int64_t>(catCnt_) + STREAM_CTL_PER_PRODUCER_TAILS);
}

__aicore__ inline GM_ADDR EngramFetchTrainRailAlignedArch35::CollLiveOf(uint32_t aiv) const
{
    return streamCtlGM_ + static_cast<uint64_t>(aiv) * RAIL_I32_BYTES;
}

__aicore__ inline GM_ADDR EngramFetchTrainRailAlignedArch35::CollDoneOf(uint32_t aiv) const
{
    return streamCtlGM_ + (static_cast<uint64_t>(totalBlocks_) + aiv) * RAIL_I32_BYTES;
}

__aicore__ inline GM_ADDR EngramFetchTrainRailAlignedArch35::FinOf(uint32_t p, uint32_t cat) const
{
    return streamCtlGM_ + (STREAM_CTL_PER_CORE_ARRAYS * static_cast<uint64_t>(totalBlocks_) +
                           static_cast<uint64_t>(p) * catCnt_ + cat) *
                              RAIL_I32_BYTES; // fin 段：P×cats
}

__aicore__ inline GM_ADDR EngramFetchTrainRailAlignedArch35::DoneOf(uint32_t p) const
{
    return streamCtlGM_ + (STREAM_CTL_PER_CORE_ARRAYS * static_cast<uint64_t>(totalBlocks_) +
                           static_cast<uint64_t>(producerCnt_) * catCnt_ + p) *
                              RAIL_I32_BYTES;
}

__aicore__ inline GM_ADDR EngramFetchTrainRailAlignedArch35::EarlyDoneOf(uint32_t p)
{
    return streamCtlGM_ + (STREAM_CTL_PER_CORE_ARRAYS * static_cast<uint64_t>(totalBlocks_) +
                           static_cast<uint64_t>(producerCnt_) * (catCnt_ + 1U) + p) *
                              RAIL_I32_BYTES;
}

__aicore__ inline int32_t EngramFetchTrainRailAlignedArch35::CatOfDst(uint32_t dst) const
{
    const uint32_t ranksPerSupernode = topo_.ranksPerSupernode;
    if (dst >= topo_.world) {
        return -1;
    }
    RankCoord d = DecodeRank(topo_, dst);
    if (d.supernode == me_.supernode) {
        if (d.local == me_.local) {
            return -1; // 自身（LOCAL 行不经收集段——防御跳过）
        }
        return static_cast<int32_t>((d.local < me_.local) ? d.local : d.local - 1);
    }
    const uint32_t snIdx = (d.supernode < me_.supernode) ? d.supernode : d.supernode - 1;
    return static_cast<int32_t>((ranksPerSupernode - 1U) + snIdx);
}

__aicore__ inline int32_t EngramFetchTrainRailAlignedArch35::CatOfDIdx(uint32_t dIdx) const
{
    const uint32_t ranksPerSupernode = topo_.ranksPerSupernode;
    if (dIdx < ranksPerSupernode) {
        if (dIdx == me_.local) {
            return -1; // 自槽（LOCAL——B2 无发送）
        }
        return static_cast<int32_t>((dIdx < me_.local) ? dIdx : dIdx - 1);
    }
    const uint32_t sn = dIdx - ranksPerSupernode;
    if (sn == me_.supernode) {
        return -1; // 自超节点轨道槽（不可达）
    }
    return static_cast<int32_t>((ranksPerSupernode - 1U) + ((sn < me_.supernode) ? sn : sn - 1));
}

__aicore__ inline uint32_t EngramFetchTrainRailAlignedArch35::SenderCoreCnt() const
{
    return (sendCoreEnd_ < topo_.writerSlots) ? sendCoreEnd_ : topo_.writerSlots;
}

__aicore__ inline bool EngramFetchTrainRailAlignedArch35::ProducerCandidate(uint32_t aiv) const
{
    if (aiv < SenderCoreCnt() || aiv >= totalBlocks_) {
        return false;
    }
    const uint32_t fCoreCnt = (fwdCoreEnd_ > sendCoreEnd_) ? (fwdCoreEnd_ - sendCoreEnd_) : 0U;
    const uint32_t oCoreCnt = (totalBlocks_ > fwdCoreEnd_) ? (totalBlocks_ - fwdCoreEnd_) : 0U;
    const uint32_t relayExcl = (topo_.supernodeCnt < fCoreCnt) ? topo_.supernodeCnt : fCoreCnt;
    const uint32_t oColl = (topo_.ranksPerSupernode < oCoreCnt) ? topo_.ranksPerSupernode : oCoreCnt;
    if (aiv >= sendCoreEnd_ && aiv < sendCoreEnd_ + relayExcl) {
        return false; // F 中继值班核（B1 轨道 req 中继）
    }
    if (aiv >= fwdCoreEnd_ && aiv < fwdCoreEnd_ + oColl) {
        return false; // O 收集值班核（B1 owner-req 区单消费者）
    }
    return true;
}

__aicore__ inline uint32_t EngramFetchTrainRailAlignedArch35::ProducerIdxOf(uint32_t aiv) const
{
    uint32_t idx = 0;
    for (uint32_t c = SenderCoreCnt(); c < aiv; ++c) {
        if (ProducerCandidate(c)) {
            ++idx;
        }
    }
    return idx;
}

__aicore__ inline bool EngramFetchTrainRailAlignedArch35::IsProducer(uint32_t aiv) const
{
    return useStreamPool_ && ProducerCandidate(aiv) && ProducerIdxOf(aiv) < producerCnt_;
}

// bank → 池块：行头 (dst=行 dst, me, token) + 512B 本地表行 → MTE3 落池格 → 就绪位 = 行数。
// 槽号 = 本核该 cat 第 emitCnt 次发射 × P + pIdx（cat 区内交织——无原子、无碰撞）。
template <bool HasSf>
__aicore__ inline void EngramFetchTrainRailAlignedArch35::FlushBank(LocalTensor<int32_t>& st, uint32_t pIdx,
                                                                    uint32_t cat)
{
    const uint32_t bankCap = BankCap();
    const int32_t rows = st.GetValue(static_cast<int32_t>(PRODUCER_BANK_ARRAYS * catCnt_ * bankCap + cat));
    if (rows <= 0) {
        return;
    }
    const int32_t emitCnt = st.GetValue(static_cast<int32_t>(PRODUCER_BANK_ARRAYS * catCnt_ * bankCap + catCnt_ + cat));
    const int64_t region = CatRegionBlocks(cat);
    const int64_t localSlot =
        static_cast<int64_t>(emitCnt) * static_cast<int64_t>(producerCnt_) + static_cast<int64_t>(pIdx);
    ascendc_assert(localSlot < region, "stream pool region overflow: cat=%u slot=%lld region=%lld emitCnt=%d P=%u", cat,
                   localSlot, region, emitCnt, producerCnt_);
    const int64_t globalSlot = CatBase(cat) + localSlot;
    const uint32_t rowStride = winResp_.rowStride;
    const uint32_t rowStrideWords = rowStride / RAIL_I32_BYTES;
    const uint32_t rowHeadBytes = ROW_HEAD_BYTES;
    LocalTensor<uint8_t> block = rowBlockBuf_.Get<uint8_t>();
    LocalTensor<int32_t> head = rowBlockBuf_.Get<int32_t>();
    const bool fastRowCopy =
        (hiddenBytes_ % UB_ALIGN == 0) && ((rowStride % UB_ALIGN) == 0) && ((rowHeadBytes % UB_ALIGN) == 0);
    AscendC::DataCopyParams fastParams{1U, static_cast<uint16_t>(hiddenBytes_ / UB_ALIGN), 0U, 0U};
    AscendC::DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
    AscendC::DataCopyExtParams dataParams{1U, static_cast<uint32_t>(hiddenBytes_), 0U, 0U, 0U};
    AscendC::DataCopyExtParams sfParams{1U, static_cast<uint32_t>(sfBytes_), 0U, 0U, 0U};
    GlobalTensor<uint8_t> dataGm;
    dataGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(reinterpret_cast<GM_ADDR>(localStorageAddr_)));
    GlobalTensor<uint8_t> stageGm;
    stageGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(
        poolStageGM_ + static_cast<uint64_t>(globalSlot) * static_cast<uint64_t>(railStageStride_)));
    GlobalTensor<uint8_t> sfGm;
    if constexpr (HasSf) {
        sfGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(sfTableGM_));
    }
    const int64_t entBase = static_cast<int64_t>(cat) * bankCap;
    const int64_t tokBase = static_cast<int64_t>(catCnt_) * bankCap + entBase;
    const int64_t dstBase = PRODUCER_DST_BANK * static_cast<int64_t>(catCnt_) * bankCap + entBase;
    // 行头 (dst, src=me, token)；行头与 SF 槽均 32B 对齐
    const auto setRowHead = [&](int32_t row, int32_t dst, int32_t token) __attribute__((cce_aicore))
    {
        const int32_t headOff = row * static_cast<int32_t>(rowStrideWords);
        head.SetValue(headOff + static_cast<int32_t>(RAIL_ROWHEAD_DST_IDX), dst);
        head.SetValue(headOff + static_cast<int32_t>(RAIL_ROWHEAD_SRC_IDX), static_cast<int32_t>(myGlobalRank_));
        head.SetValue(headOff + static_cast<int32_t>(RAIL_ROWHEAD_TOKEN_IDX), token);
    };
    for (int32_t row = 0; row < rows; ++row) {
        const int32_t entry = st.GetValue(static_cast<int32_t>(entBase + row));
        const int32_t token = st.GetValue(static_cast<int32_t>(tokBase + row));
        const int32_t dst = st.GetValue(static_cast<int32_t>(dstBase + row));
        // REQ 行 token 是请求方的 token 号（各 rank T 可不同），接收方只回填响应头、不按本卡 numTokens_ 索引——
        // 上界由请求方散位时校验（resp token out of range）。
        ascendc_assert(token >= 0, "stream token negative: token=%d", token);
        const int32_t local = entry - static_cast<int32_t>(myGlobalRank_) * numEntriesPerRank_;
        ascendc_assert(local >= 0 && local < numEntriesPerRank_, "stream entry out of range: entry=%d local=%d", entry,
                       local);
        setRowHead(row, dst, token);
        if (fastRowCopy) {
            AscendC::DataCopy(block[static_cast<uint64_t>(row) * rowStride + rowHeadBytes],
                              dataGm[static_cast<uint64_t>(local) * hiddenBytes_], fastParams);
        } else {
            AscendC::DataCopyPad(block[static_cast<uint64_t>(row) * rowStride + rowHeadBytes],
                                 dataGm[static_cast<uint64_t>(local) * hiddenBytes_], dataParams, pad);
        }
        if constexpr (HasSf) {
            AscendC::DataCopyPad(block[static_cast<uint64_t>(row) * rowStride + rowHeadBytes + sfOffBytes_],
                                 sfGm[static_cast<uint64_t>(local) * sfBytes_], sfParams, pad);
        }
    }
    // 尾块补齐：非满块填哨兵行（dst=-1/src=me/token=-1）到 bankCap，池内只有满块；
    // 接收侧 ScatterRespRowsFromUb / HandleRelayRows 按 dst<0 跳过哨兵行
    uint32_t outRows = static_cast<uint32_t>(rows);
    if (rows < static_cast<int32_t>(bankCap)) {
        for (int32_t padRow = rows; padRow < static_cast<int32_t>(bankCap); ++padRow) {
            setRowHead(padRow, -1, -1);
        }
        outRows = bankCap;
    }
    SyncEv<AscendC::HardEvent::MTE2_MTE3>();
    SyncEv<AscendC::HardEvent::S_MTE3>();
    AscendC::DataCopyExtParams stageParams{1U, outRows * rowStride, 0U, 0U, 0U};
    DataCopyPad(stageGm, block, stageParams);
    SyncEv<AscendC::HardEvent::MTE3_S>();
    Wr32(poolFlagGM_ + static_cast<uint64_t>(globalSlot) * RAIL_I32_BYTES, static_cast<int32_t>(outRows));
    st.SetValue(static_cast<int32_t>(PRODUCER_BANK_ARRAYS * catCnt_ * bankCap + cat), 0);
    st.SetValue(static_cast<int32_t>(PRODUCER_BANK_ARRAYS * catCnt_ * bankCap + catCnt_ + cat), emitCnt + 1);
}

// 流式生产主循环：收集段（collLive 水位门控，到达序）→ (src→cat, entry, token, dst) 入 bank →
// 满块落池。early：B1 窗口（水位随到达推进；全核 collDone 即返回——B1 尾屏障由调用方保证）；
// late：B2 入口（水位即终值）补齐剩余 + 尾块 flush + fin/done 落表。
template <bool HasSf>
__aicore__ inline void EngramFetchTrainRailAlignedArch35::RunStreamProducers(uint32_t pIdx, bool early)
{
    const uint32_t cats = catCnt_;
    const uint32_t bankCap = BankCap();
    const int64_t tokBase = static_cast<int64_t>(cats) * bankCap;
    const int64_t dstBase = PRODUCER_DST_BANK * static_cast<int64_t>(cats) * bankCap;
    const int64_t fillBase = PRODUCER_BANK_ARRAYS * static_cast<int64_t>(cats) * bankCap;
    const int64_t emisBase = fillBase + cats;
    const int64_t cursorBase = emisBase + cats;
    LocalTensor<int32_t> st = producerBuf_.Get<int32_t>();
    if (early) {
        for (uint32_t c = 0; c < cats; ++c) {
            st.SetValue(static_cast<int32_t>(fillBase + c), 0);
            st.SetValue(static_cast<int32_t>(emisBase + c), 0);
        }
        // [分区] 行空间按 128 行 chunk 切分、chunk j 归生产者 j mod P——本核游标从 pIdx×C 起，
        // 每满一块推进 P×C（跨生产者无重叠、无遗漏；段尾部分块由其属主在 late 相位补齐）
        for (uint32_t aiv = 0; aiv < totalBlocks_; ++aiv) {
            st.SetValue(static_cast<int32_t>(cursorBase + aiv),
                        static_cast<int32_t>(pIdx) * static_cast<int32_t>(WAVE_CHUNK_ROWS));
        }
    }
    LocalTensor<int32_t> chunk = indicesBuf_.Get<int32_t>(); // 128 行/块（4KB）——与 C1 分时复用
    AscendC::DataCopyPadExtParams<int32_t> rPad{false, 0, 0, 0};
    uint64_t spinT0 = WinNowUs();
    while (true) {
        bool progress = false;
        for (uint32_t aiv = 0; aiv < totalBlocks_; ++aiv) {
            const int32_t live = Rd32(CollLiveOf(aiv));
            const int32_t cursor = st.GetValue(static_cast<int32_t>(cursorBase + aiv));
            if (cursor >= live) {
                continue;
            }
            // 本 chunk 余量：游标恒在本核属主 chunk 内（起于 pIdx×C，整 chunk 推进 C×P），不越入邻居 chunk；
            // early 按水位取部分块（水位只增，已到行即稳定），late 水位即终值
            const int32_t chunkRem =
                static_cast<int32_t>(WAVE_CHUNK_ROWS) - (cursor % static_cast<int32_t>(WAVE_CHUNK_ROWS));
            int32_t n = live - cursor;
            if (n > chunkRem) {
                n = chunkRem;
            }
            if (n <= 0) {
                continue;
            }
            GlobalTensor<int32_t> segGm;
            segGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
                collectFlatGM_ + static_cast<uint64_t>(aiv) * static_cast<uint64_t>(collectCap_) * FWD_REQ_ROW_STRIDE +
                static_cast<uint64_t>(cursor) * FWD_REQ_ROW_STRIDE));
            AscendC::DataCopyExtParams rParams{1U, static_cast<uint32_t>(n) * FWD_REQ_ROW_STRIDE, 0U, 0U, 0U};
            AscendC::DataCopyPad(chunk, segGm, rParams, rPad);
            SyncEv<AscendC::HardEvent::MTE2_S>();
            const uint32_t rowWords = FWD_REQ_ROW_STRIDE / RAIL_I32_BYTES;
            for (int32_t row = 0; row < n; ++row) {
                const int32_t src = chunk.GetValue(static_cast<int32_t>(row * rowWords + RAIL_ROWHEAD_SRC_IDX));
                const int32_t entry = chunk.GetValue(static_cast<int32_t>(row * rowWords + RAIL_ROWHEAD_ENTRY_IDX));
                const int32_t token = chunk.GetValue(static_cast<int32_t>(row * rowWords + RAIL_ROWHEAD_TOKEN_IDX));
                const int32_t cat = CatOfDst(static_cast<uint32_t>(src));
                if (cat < 0 || cat >= static_cast<int32_t>(cats)) {
                    continue; // 防御：src==me / 越界行不产块（计数对账由 C2 兜底断言）
                }
                const int32_t fill = st.GetValue(static_cast<int32_t>(fillBase + cat));
                const int32_t fillNext = fill + 1;
                st.SetValue(static_cast<int32_t>(static_cast<int64_t>(cat) * bankCap + fill), entry);
                st.SetValue(static_cast<int32_t>(tokBase + static_cast<int64_t>(cat) * bankCap + fill), token);
                st.SetValue(static_cast<int32_t>(dstBase + static_cast<int64_t>(cat) * bankCap + fill), src);
                st.SetValue(static_cast<int32_t>(fillBase + cat), fillNext);
                if (fillNext >= static_cast<int32_t>(bankCap)) {
                    FlushBank<HasSf>(st, pIdx, static_cast<uint32_t>(cat));
                }
            }
            SyncEv<AscendC::HardEvent::S_MTE2>(); // chunk 复写前回收 S 读
            // chunk 完成 → 跳到本核下一属主 chunk（c ≡ pIdx mod P）；部分推进则留在 chunk 内续做
            int32_t nextCursor = cursor + n;
            if (nextCursor % static_cast<int32_t>(WAVE_CHUNK_ROWS) == 0) {
                nextCursor += static_cast<int32_t>(WAVE_CHUNK_ROWS) * (static_cast<int32_t>(producerCnt_) - 1);
            }
            st.SetValue(static_cast<int32_t>(cursorBase + aiv), nextCursor);
            progress = true;
            spinT0 = WinNowUs();
        }
        if (progress) {
            continue;
        }
        if (!early) {
            break; // late：水位即终值，全部游标到顶即完
        }
        // early：无新行时只等收集面核（O 组 + F 中继值班核）的 collDone，全终即返回；
        // 不等 S 发送核/空闲 F（其 collDone 在早产后才写，等则成环）
        {
            const uint32_t fCoreCnt = (fwdCoreEnd_ > sendCoreEnd_) ? (fwdCoreEnd_ - sendCoreEnd_) : 0U;
            const uint32_t relayExcl =
                (topo_.supernodeCnt < fCoreCnt) ? topo_.supernodeCnt : fCoreCnt; // B1 中继值班核数
            bool allDone = true;
            for (uint32_t c = fwdCoreEnd_; c < totalBlocks_ && allDone; ++c) {
                if (Rd32(CollDoneOf(c)) == 0) {
                    allDone = false;
                }
            }
            for (uint32_t c = sendCoreEnd_; c < sendCoreEnd_ + relayExcl && allDone; ++c) {
                if (Rd32(CollDoneOf(c)) == 0) {
                    allDone = false;
                }
            }
            if (allDone) {
                // 收集终后再核一遍水位：本轮逐段扫描可能先于末次发布读到旧 live，有余行则继续产；
                // 读到陈旧水位而早退时 late 仍按终值兜底（无丢失）。
                for (uint32_t aiv2 = 0; aiv2 < totalBlocks_; ++aiv2) {
                    if (st.GetValue(static_cast<int32_t>(cursorBase + aiv2)) < Rd32(CollLiveOf(aiv2))) {
                        allDone = false;
                        break;
                    }
                }
            }
            if (allDone) {
                break;
            }
        }
        ascendc_assert(WinNowUs() - spinT0 < WIN_TIMEOUT_US, "early producer starved: pIdx=%u wait>%lluus", pIdx,
                       WIN_TIMEOUT_US / 1000000ULL);
    }
    if (early) {
        // 早产返回通告：S 早排空据此收口（B1 内 prodDone 未写——晚产 B2 入口才终态）
        Wr32(EarlyDoneOf(pIdx), 1);
        return;
    }
    // 尾块 flush + fin/done 落表（S 排空终点判定输入）
    for (uint32_t cat = 0; cat < cats; ++cat) {
        FlushBank<HasSf>(st, pIdx, cat);
        const int32_t emitCnt = st.GetValue(static_cast<int32_t>(emisBase + cat));
        Wr32(FinOf(pIdx, cat), emitCnt);
    }
    Wr32(DoneOf(pIdx), 1);
}

__aicore__ inline void EngramFetchTrainRailAlignedArch35::LoadDestSender(RowSender& sender, uint32_t k,
                                                                         uint32_t myDests, uint32_t sCoreIdx,
                                                                         uint32_t sCoreCnt, uint32_t dests,
                                                                         const WinLayout& wfam,
                                                                         LocalTensor<int32_t>& sflow)
{
    sender.InitPersist(hcomm_, CreditScratchOf(sCoreIdx, k, sCoreCnt, dests), tpipe_, creditBuf_.Get<int32_t>(), wfam,
                       aivId_, myGlobalRank_,
                       static_cast<uint32_t>(sflow.GetValue(SflowSegIdx(SFLOW_SEG_FLOW_W, myDests, k))),
                       sflow.GetValue(SflowSegIdx(SFLOW_SEG_FLOW_R, myDests, k)),
                       sflow.GetValue(SflowSegIdx(SFLOW_SEG_CREDIT_INFLIGHT, myDests, k)) != 0);
}

template <bool IsReq, bool HasSf>
__aicore__ inline void EngramFetchTrainRailAlignedArch35::SendOwnBucketRows(
    RowSender& sender, uint64_t handle, GM_ADDR area, LocalTensor<int32_t>& sflow, LocalTensor<uint8_t>& block,
    LocalTensor<int32_t>& head, uint32_t k, uint32_t myDests, uint32_t sCoreIdx, uint32_t dIdx, uint32_t fCoreCnt,
    int64_t taskStart, int64_t taskRows, bool& sent)
{
    int64_t off = sflow.GetValue(SflowSegIdx(SFLOW_SEG_OWN_OFF, myDests, k));
    if (off >= taskRows) {
        return;
    }
    const uint32_t batchRows = IsReq ? batchRowsReq_ : batchRowsResp_;
    const bool usePool = IsReq ? useRailPoolReq_ : useRailPool_;
    if (usePool && dIdx >= topo_.ranksPerSupernode) {
        // 池块路径：全局限块号 = 本任务基址（sflow 尾段）+ 批号；就绪位门控。每次访问连发 POOL_SPAN_BLOCKS 块
        // 合成一个 WJE（多 WJE 突发会静默丢：SQ 覆盖致 write 落后 done、接收侧挂死）
        const int32_t railBase = sflow.GetValue(SflowPoolBaseIdx(myDests, fCoreCnt, k));
        const int64_t bi0 = off / static_cast<int64_t>(batchRows);
        const int64_t taskBlocks = (taskRows + static_cast<int64_t>(batchRows) - 1) / batchRows;
        // 连发块数按信用窗余量钳制（N 可能小于 POOL_SPAN_BLOCKS×batch；整 span 恒无信用则一块不发 → 死锁）
        const int32_t poolRoom = static_cast<int32_t>(IsReq ? winReq_.numRows : winResp_.numRows) -
                                 (static_cast<int32_t>(sender.WriteCnt()) - sender.RemoteReadCnt());
        int64_t maxBlocks = static_cast<int64_t>(poolRoom) / static_cast<int32_t>(batchRows);
        if (maxBlocks < 1) {
            maxBlocks = 1;
        }
        int64_t bi1 = (POOL_SPAN_BLOCKS < maxBlocks) ? bi0 + POOL_SPAN_BLOCKS : bi0 + maxBlocks;
        if (bi1 > taskBlocks) {
            bi1 = taskBlocks;
        }
        const int64_t spanEnd =
            (bi1 * static_cast<int64_t>(batchRows) > taskRows) ? taskRows : bi1 * static_cast<int64_t>(batchRows);
        uint32_t rows = static_cast<uint32_t>(spanEnd - off);
        if (rows == 0U) {
            return;
        }
        if (!sender.HasCredit(rows)) {
            sender.AskCredit(handle, area); // 异步信用读——让位后重访
            return;
        }
        for (int64_t b = bi0; b < bi1; ++b) {
            const int64_t gi = static_cast<int64_t>(railBase) + b;
            ascendc_assert(gi < static_cast<int64_t>(railPoolBlocks_), "rail fwd pool block oob: gi=%lld pool=%u", gi,
                           railPoolBlocks_);
            uint64_t waitT0 = WinNowUs();
            while (Rd32(railFlagGM_ + static_cast<uint64_t>(gi) * RAIL_I32_BYTES) == 0) {
                ascendc_assert(WinNowUs() - waitT0 < WIN_TIMEOUT_US,
                               "rail fwd pool block not ready: gi=%lld base=%d off=%lld", gi, railBase, off);
            }
        }
        const int64_t stageStride = IsReq ? static_cast<int64_t>(batchRowsReq_) * winReq_.rowStride : railStageStride_;
        sender.SendBatch(handle, area, railStageGM_ + static_cast<int64_t>(railBase + bi0) * stageStride, rows);
        off += rows;
        sflow.SetValue(SflowSegIdx(SFLOW_SEG_OWN_OFF, myDests, k), static_cast<int32_t>(off));
        sent = true;
        return;
    }
    uint32_t rows = static_cast<uint32_t>((taskRows - off > batchRows) ? batchRows : taskRows - off);
    if (!sender.HasCredit(rows)) {
        sender.AskCredit(handle, area); // 异步信用读——先转其它目的
        return;
    }
    if constexpr (IsReq) {
        SendOwnReqRows(sender, handle, area, block, head, rows, taskStart, off, sCoreIdx);
    } else {
        SendOwnRespRows<HasSf>(sender, handle, area, block, head, rows, taskStart, off, sCoreIdx);
    }
    sflow.SetValue(SflowSegIdx(SFLOW_SEG_OWN_OFF, myDests, k), static_cast<int32_t>(off + rows));
    sent = true;
}

// ② F 暂存转发行（行已整块在环，直接从环 GM 远程写；仅 owner 槽有）。惰性 drain：
// 每流已发数记 sflow（drainedLocal）；pendingAck ≥ 环容量时由 ProcessDestOnce 统一 FlushRelayAck
template <bool IsReq>
__aicore__ inline void EngramFetchTrainRailAlignedArch35::DrainRelayRows(
    RowSender& sender, uint64_t handle, GM_ADDR area, LocalTensor<int32_t>& sflow, uint32_t myDests, uint32_t fCoreCnt,
    uint32_t k, uint32_t dIdx, uint32_t f, bool& sent, bool& caughtUp, uint32_t& pieceBudget,
    const LocalTensor<int32_t> snap, bool hasSnap)
{
    const uint32_t ranksPerSupernode = topo_.ranksPerSupernode;
    const uint32_t idx = f * ranksPerSupernode + dIdx; // relay 三表按 (fCoreIdx, owner 槽 dIdx)——F/S 同构
    const uint32_t rowStride = IsReq ? winReq_.rowStride : winResp_.rowStride;
    const uint32_t ringRows = IsReq ? relayRingRowsReq_ : relayRingRowsResp_;
    // 单段 ≤ 批行数 × 倍率（环尾/信用余量再拆）——B1 req 族不限段
    const uint32_t pieceCap = IsReq ? batchRowsReq_ : batchRowsResp_ * relayRingMult_;
    const uint32_t dLocOff = static_cast<uint32_t>(SflowDrainedLocalIdx(myDests, fCoreCnt, k, f));
    // 环水位优先查快照（一次 MTE2 覆盖全环，替代逐环 Rd32——DCache 旁路 ~0.5us/次 × 环数 × 轮数）；
    // 无快照（任务表路径 / 快照超 producerBuf_ 容量回退）或本环真发过行后再直读 GM（F 可能续备）。
    // 有无快照以显式 hasSnap 判定：默认构造 LocalTensor 的 address_ 未初始化，GetSize() 读到的是未定值
    int32_t staged = (hasSnap && snap.GetSize() > 0) ? snap.GetValue(static_cast<int32_t>(idx)) :
                                                       Rd32(relayStagedGM_ + idx * RAIL_I32_BYTES);
    int32_t drainedLocal = sflow.GetValue(static_cast<int32_t>(dLocOff)); // S 私有——UB 读
    const uint32_t winRows = IsReq ? winReq_.numRows : winResp_.numRows;  // WIN 信用窗口 N
    while (drainedLocal < staged) {
        uint32_t run = static_cast<uint32_t>(staged - drainedLocal);
        const uint32_t ringPos = static_cast<uint32_t>(drainedLocal) % ringRows;
        uint32_t fit = ringRows - ringPos; // 源环不跨尾
        if (run > fit) {
            run = fit;
        }
        // 信用窗内再拆段：环容量可大于 WIN 窗口 N，单段发送不得超过窗口余量（整段无信用会一行不发而死锁）；
        // 余量按缓存 remoteRead 计（偏小 = 保守），tiling N ≥ 2×批行数保证余量 > 0 时拆段 ≥ 1 行
        int32_t creditRoom =
            static_cast<int32_t>(winRows) - (static_cast<int32_t>(sender.WriteCnt()) - sender.RemoteReadCnt());
        if (creditRoom <= 0) {
            sender.AskCredit(handle, area);
            break; // 窗口满：等对端 read（HandleIdleRound 自旋收编兜底）
        }
        if (run > static_cast<uint32_t>(creditRoom)) {
            run = static_cast<uint32_t>(creditRoom);
        }
        if (run > pieceCap) {
            run = pieceCap; // 单段 ≤ 批行数 × 倍率（hcomm 无 64KB 限制；池路径已发 MB 级 WJE）
        }
        if (!IsReq && pieceBudget == 0U) {
            break; // 本次访问段数用尽——回外层轮转（caughtUp=false，不强制 flush）
        }
        if (!sender.HasCredit(run)) {
            sender.AskCredit(handle, area);
            break; // 防御：余量由陈旧计数推出，正常不达此分支
        }
        GM_ADDR src =
            relayGM_ + static_cast<uint64_t>(idx) * relayRingStride_ + static_cast<uint64_t>(ringPos) * rowStride;
        sender.SendBatch(handle, area, src, run);
        if constexpr (!IsReq) {
            --pieceBudget;
        }
        drainedLocal += static_cast<int32_t>(run);
        sflow.SetValue(static_cast<int32_t>(dLocOff), drainedLocal);
        sflow.SetValue(
            SflowSegIdx(SFLOW_SEG_PENDING_ACK, myDests, k),
            sflow.GetValue(SflowSegIdx(SFLOW_SEG_PENDING_ACK, myDests, k)) + static_cast<int32_t>(run)); // pendingAck
        sent = true;
        staged = Rd32(relayStagedGM_ + idx * RAIL_I32_BYTES); // 消费中 F 可能续备（仅在真发过之后刷新）
    }
    caughtUp = caughtUp && (drainedLocal >= staged); // 流追平（含无行流）——追平 + pending > 0 触发 flush
}

// 中继三表快照：staged/drained/eof 各 fCoreCnt×rps 个 int32（各表 32B 对齐独立成段）。
// 一次 MTE2/目的/轮 替代逐环 Rd32（DCache 旁路 ~0.5us/次 × 环数 × 每轮多次）——S 标量热点。
__aicore__ inline void EngramFetchTrainRailAlignedArch35::SnapshotRelayTables(LocalTensor<int32_t>& snap,
                                                                              uint32_t fCoreCnt, uint32_t rps)
{
    const int32_t ints = static_cast<int32_t>(fCoreCnt) * static_cast<int32_t>(rps);
    const int32_t stride = (ints + RAIL_ALIGN_INTS - 1) / RAIL_ALIGN_INTS * RAIL_ALIGN_INTS;
    GlobalTensor<int32_t> gm;
    AscendC::DataCopyPadExtParams<int32_t> pad{true, 0, 0, 0};
    GM_ADDR bases[RAIL_RELAY_CTL_TABLES] = {relayStagedGM_, relayDrainedGM_, relayEofGM_};
    for (uint32_t table = 0; table < RAIL_RELAY_CTL_TABLES; ++table) {
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(bases[table]));
        AscendC::DataCopyExtParams params{1U, static_cast<uint32_t>(ints) * RAIL_I32_BYTES, 0U, 0U, 0U};
        DataCopyPad(snap[static_cast<int32_t>(table) * stride], gm, params, pad);
    }
    SyncEv<AscendC::HardEvent::MTE2_S>();
}

// 惰性 drain/ack 落地：pendingAck ≥ ackChunk（= 环容量）或 force（流追平 / idle 轮兜底）时
// drain 该目的通道一次 + dirty 流批量回写 relayDrained（WQE 完成量仅 Drain 回收，不回收会耗尽设备预算）
template <bool IsReq>
__aicore__ inline void EngramFetchTrainRailAlignedArch35::FlushRelayAck(uint64_t handle, LocalTensor<int32_t>& sflow,
                                                                        uint32_t myDests, uint32_t fCoreCnt, uint32_t k,
                                                                        uint32_t dIdx, bool force)
{
    const uint32_t ackChunk = IsReq ? relayRingRowsReq_ : relayRingRowsResp_;
    const int32_t pending = sflow.GetValue(SflowSegIdx(SFLOW_SEG_PENDING_ACK, myDests, k));
    if (!force && pending < static_cast<int32_t>(ackChunk)) {
        return;
    }
    int32_t ret = hcomm_.Drain(handle); // 该目的全部在途写（自有桶 + relay）落地并回收完成量
    ascendc_assert(ret == 0, "rail fwd relay ack Drain failed, ret=%d, rankId=%u, aivId=%u, dIdx=%u", ret,
                   myGlobalRank_, aivId_, dIdx);
    const uint32_t ranksPerSupernode = topo_.ranksPerSupernode;
    for (uint32_t f = 0; f < fCoreCnt; ++f) {
        int32_t drainedLocal = sflow.GetValue(SflowDrainedLocalIdx(myDests, fCoreCnt, k, f));
        int32_t acked = sflow.GetValue(SflowAckedLocalIdx(myDests, fCoreCnt, k, f));
        if (drainedLocal != acked) { // dirty 流——回写后对齐镜像
            Wr32(relayDrainedGM_ + static_cast<uint64_t>(f * ranksPerSupernode + dIdx) * RAIL_I32_BYTES, drainedLocal);
            sflow.SetValue(SflowAckedLocalIdx(myDests, fCoreCnt, k, f), drainedLocal);
        }
    }
    sflow.SetValue(SflowSegIdx(SFLOW_SEG_PENDING_ACK, myDests, k), 0);
}

// ③ 完结判定：自有行发完 + 全部 F 核 EOF + 暂存排空（轨道目的无暂存）。
// drainedLocal 取 sflow 本地镜像（S 私有），GM relayDrained 允许滞后（ack 惰性）
__aicore__ inline void EngramFetchTrainRailAlignedArch35::FinishDestIfDone(
    RowSender& sender, uint64_t handle, GM_ADDR area, LocalTensor<int32_t>& sflow, int32_t taskIdx, int64_t taskRows,
    uint32_t k, uint32_t myDests, uint32_t dIdx, uint32_t ranksPerSupernode, uint32_t fCoreCnt, uint32_t& unfinished,
    bool& progressed)
{
    bool ownDone = (taskIdx < 0) || (sflow.GetValue(SflowSegIdx(SFLOW_SEG_OWN_OFF, myDests, k)) >= taskRows);
    if (ownDone) {
        bool relayDone = true;
        if (dIdx < ranksPerSupernode && fCoreCnt > 0U) {
            for (uint32_t f = 0; f < fCoreCnt && relayDone; ++f) {
                uint64_t idx = static_cast<uint64_t>(f) * ranksPerSupernode + dIdx;
                relayDone = (Rd32(relayEofGM_ + idx * RAIL_I32_BYTES) != 0) &&
                            (sflow.GetValue(SflowDrainedLocalIdx(myDests, fCoreCnt, k, f)) ==
                             Rd32(relayStagedGM_ + idx * RAIL_I32_BYTES));
            }
        }
        if (relayDone) {
            sender.Finish(handle, area); // Drain + done = writeCnt+1（本地单写）
            sflow.SetValue(SflowSegIdx(SFLOW_SEG_FWD_FIN, myDests, k), 1);
            unfinished--;
            progressed = true;
        }
    }
}

// 单目的推进一轮：装载持久流状态 → 非阻塞收编在途读 → 自有桶行 → F 暂存转发 → 惰性 ack flush → 回写 → 完结判定。
// 信用 scratch 为每目的独占格，在途读跨轮存活；整圈无进展由 HandleIdleRound 自旋兜底
template <bool IsReq, bool HasSf>
__aicore__ inline void EngramFetchTrainRailAlignedArch35::ProcessDestOnce(uint32_t k, LocalTensor<int32_t>& sflow,
                                                                          LocalTensor<uint8_t>& block,
                                                                          LocalTensor<int32_t>& head, uint32_t myDests,
                                                                          uint32_t sCoreIdx, uint32_t sCoreCnt,
                                                                          uint32_t ranksPerSupernode, uint32_t fCoreCnt,
                                                                          uint32_t& unfinished, bool& progressed)
{
    uint32_t dIdx = sCoreIdx + k * sCoreCnt;
    uint64_t handle = 0;
    GM_ADDR area = nullptr;
    DestAddrOf<IsReq>(dIdx, handle, area);
    const WinLayout& wfam = IsReq ? winReq_ : winResp_;
    const uint32_t dests = ranksPerSupernode + topo_.supernodeCnt;
    RowSender sender;
    LoadDestSender(sender, k, myDests, sCoreIdx, sCoreCnt, dests, wfam, sflow);
    (void)sender.TrySyncCredit(); // 在途读已落地则取走新值；未落地留给下一轮（不等待）
    bool sent = false;
    int32_t taskIdx = sflow.GetValue(SflowSegIdx(SFLOW_SEG_TASK_IDX, myDests, k));
    int64_t taskStart = 0;
    int64_t taskRows = 0;
    if (taskIdx >= 0) {
        GM_ADDR taskG = taskTableGM_ + static_cast<uint64_t>(taskIdx) * RAIL_TASK_ENT_BYTES;
        taskStart = Rd32(taskG + RAIL_TASK_START_OFF);
        taskRows = Rd32(taskG + RAIL_TASK_LEN_OFF);
    }
    if (taskIdx >= 0) {
        SendOwnBucketRows<IsReq, HasSf>(sender, handle, area, sflow, block, head, k, myDests, sCoreIdx, dIdx, fCoreCnt,
                                        taskStart, taskRows, sent);
    }
    if (dIdx < ranksPerSupernode && fCoreCnt > 0U) {
        bool caughtUp = true;
        uint32_t pieceBudgetB1 = UINT32_MAX; // B1 req 族中继不限段（限段仅 B2 超内端口节拍）
        for (uint32_t f = 0; f < fCoreCnt; ++f) {
            DrainRelayRows<IsReq>(sender, handle, area, sflow, myDests, fCoreCnt, k, dIdx, f, sent, caughtUp,
                                  pieceBudgetB1, LocalTensor<int32_t>(), false);
        }
        // 流追平即 flush：把已发段落地 + 回写 ack——防在途 WQE 长期滞留耗尽设备完成量预算
        const bool pending = sflow.GetValue(SflowSegIdx(SFLOW_SEG_PENDING_ACK, myDests, k)) > 0;
        FlushRelayAck<IsReq>(handle, sflow, myDests, fCoreCnt, k, dIdx, caughtUp && pending);
    }
    sflow.SetValue(SflowSegIdx(SFLOW_SEG_FLOW_W, myDests, k), static_cast<int32_t>(sender.WriteCnt()));
    sflow.SetValue(SflowSegIdx(SFLOW_SEG_FLOW_R, myDests, k), sender.RemoteReadCnt());
    sflow.SetValue(SflowSegIdx(SFLOW_SEG_CREDIT_INFLIGHT, myDests, k), sender.CreditInFlight() ? 1 : 0);
    if (sent) {
        progressed = true;
    }
    FinishDestIfDone(sender, handle, area, sflow, taskIdx, taskRows, k, myDests, dIdx, ranksPerSupernode, fCoreCnt,
                     unfinished, progressed);
}

// 整圈无进展时逐目的兜底推进：装载持久信用状态 → 在途读已落地且窗口尚足则跳过；
// 否则自旋等在途/新读落地（唯一推进手段是对端 read）
template <bool IsReq>
__aicore__ inline void EngramFetchTrainRailAlignedArch35::WaitDestCredits(LocalTensor<int32_t>& sflow, uint32_t myDests,
                                                                          uint32_t sCoreIdx, uint32_t sCoreCnt)
{
    const WinLayout& wfam = IsReq ? winReq_ : winResp_;
    const uint32_t ranksPerSupernode = topo_.ranksPerSupernode;
    const uint32_t dests = ranksPerSupernode + topo_.supernodeCnt;
    for (uint32_t k = 0; k < myDests; ++k) {
        if (sflow.GetValue(SflowSegIdx(SFLOW_SEG_FWD_FIN, myDests, k)) != 0) {
            continue;
        }
        const uint32_t dIdx = sCoreIdx + k * sCoreCnt;
        uint64_t handle = 0;
        GM_ADDR area = nullptr;
        DestAddrOf<IsReq>(dIdx, handle, area);
        // idle 轮兜底 flush：整圈无进展时先 drain 该目的通道（完成量回收是设备侧有限资源，不回收会级联卡死）
        if (dIdx < ranksPerSupernode) {
            FlushRelayAck<IsReq>(handle, sflow, myDests,
                                 (fwdCoreEnd_ > sendCoreEnd_) ? (fwdCoreEnd_ - sendCoreEnd_) : 1U, k, dIdx, true);
        }
        RowSender sender;
        LoadDestSender(sender, k, myDests, sCoreIdx, sCoreCnt, dests, wfam, sflow);
        if (sender.TrySyncCredit() && sender.HasCredit(1U)) {
            ; // 在途读已落地且窗口尚足——本轮无需远程读（窗口满时 SendBatch 内部自会等）
        } else {
            sender.WaitCredit(handle, area); // 自旋等在途/新读落地
        }
        sflow.SetValue(SflowSegIdx(SFLOW_SEG_FLOW_R, myDests, k), sender.RemoteReadCnt());
        sflow.SetValue(SflowSegIdx(SFLOW_SEG_CREDIT_INFLIGHT, myDests, k), sender.CreditInFlight() ? 1 : 0);
    }
}

// 整圈无进展：60s 兜底 + 在途信用读自旋
template <bool IsReq>
__aicore__ inline void EngramFetchTrainRailAlignedArch35::HandleIdleRound(LocalTensor<int32_t>& sflow, uint32_t myDests,
                                                                          uint32_t sCoreIdx, uint32_t sCoreCnt,
                                                                          uint32_t ranksPerSupernode, uint32_t fCoreCnt,
                                                                          uint64_t idleT0, uint32_t unfinished)
{
    ascendc_assert(WinNowUs() - idleT0 < WIN_TIMEOUT_US, "rail fwd send idle timeout: aiv=%u, unfinished=%u", aivId_,
                   unfinished);
    WaitDestCredits<IsReq>(sflow, myDests, sCoreIdx, sCoreCnt);
}

// ── S 核统一发送：目的 d → 属主 S 核（d mod sCoreCnt）；自有桶行与 F 暂存转发行同核同流发出；
//    轮转推进（信用满/暂存空让位）；done = writeCnt + 1
/// @brief S 核统一发送循环：每目的一条流，自有桶行 + F 暂存转发行；完结后写 done
/// @tparam IsReq true=req 族（B1），false=resp 族（B2）
/// @return 无（aivId_ 不在 S 组时直接返回）
template <bool IsReq, bool HasSf>
__aicore__ inline void EngramFetchTrainRailAlignedArch35::SendLoopS()
{
    if (aivId_ >= sendCoreEnd_) {
        return;
    }
    const uint32_t sCoreIdx = aivId_;
    const uint32_t sCoreCnt = sendCoreEnd_;
    const uint32_t ranksPerSupernode = topo_.ranksPerSupernode;
    const uint32_t dests = topo_.writerSlots; // ranksPerSupernode + world/ranksPerSupernode（owner 槽 + 轨道槽）
    const uint32_t fCoreCnt = fwdCoreEnd_ - sendCoreEnd_;
    // 名下目的数：d ∈ [0,dests) 且 d mod sCoreCnt == 本核（dests < 核数时高编号核名下为空）
    const uint32_t myDests = (sCoreIdx < dests) ? ((dests - 1U - sCoreIdx) / sCoreCnt + 1U) : 0U;
    int32_t taskCnt = Rd32(segCountsGM_);
    stageSeq_ = 0; // 4 槽流水重置（每 SendLoopS 调用独立；B1/B2 入口通道均已排空）
    for (uint32_t s = 0; s < S_STAGE_SLOTS; ++s) {
        stageSlotHandle_[s] = 0;
    }
    // 本核目的状态：InitSflowTaskTable 顶部注释的 sflow 布局（7 段标量 + drainedLocal/ackedLocal 双块）
    LocalTensor<int32_t> sflow = sFlowBuf_.Get<int32_t>();
    const uint32_t phaseBlockRows = IsReq ? batchRowsReq_ : batchRowsResp_;
    uint32_t unfinished =
        InitSflowTaskTable(sflow, myDests, taskCnt, sCoreIdx, sCoreCnt, ranksPerSupernode, dests, phaseBlockRows);
    LocalTensor<uint8_t> block = rowBlockBuf_.Get<uint8_t>();
    LocalTensor<int32_t> head = rowBlockBuf_.Get<int32_t>();
    uint64_t idleT0 = WinNowUs(); // 距上次进展的真墙钟
    while (unfinished > 0U) {
        bool progressed = false;
        for (uint32_t k = 0; k < myDests; ++k) {
            if (sflow.GetValue(SflowSegIdx(SFLOW_SEG_FWD_FIN, myDests, k)) != 0) {
                continue;
            }
            ProcessDestOnce<IsReq, HasSf>(k, sflow, block, head, myDests, sCoreIdx, sCoreCnt, ranksPerSupernode,
                                          fCoreCnt, unfinished, progressed);
        }
        if (unfinished == 0U) {
            break;
        }
        if (!progressed) {
            // 整圈无进展：唯一推进手段是对端 read——自旋完成在途信用读后重转
            HandleIdleRound<IsReq>(sflow, myDests, sCoreIdx, sCoreCnt, ranksPerSupernode, fCoreCnt, idleT0, unfinished);
        } else {
            idleT0 = WinNowUs(); // 有进展——"距上次进展"计时复位
        }
    }
}

// S 核 B2 单目的推进：cat 池排空（span 连发满块 + 尾块单发 + 空洞跳过）+ F 中继 drain
// + 惰性 ack + 完结（cat 终点 = 全生产者 done 且游标扫完）。自槽（LOCAL/自轨道）恒预完结。
// early=true（B1 早排空窗口）：仅 cat 池 drain——不碰中继环（B1 原状态）/不发 done。
template <bool IsReq, bool HasSf>
__aicore__ inline void EngramFetchTrainRailAlignedArch35::ProcessDestOnceStream(
    uint32_t k, LocalTensor<int32_t>& sflow, uint32_t myDests, uint32_t sCoreIdx, uint32_t sCoreCnt,
    uint32_t ranksPerSupernode, uint32_t fCoreCnt, uint32_t& unfinished, bool& progressed, bool early)
{
    const uint32_t dIdx = sCoreIdx + k * sCoreCnt;
    uint64_t handle = 0;
    GM_ADDR area = nullptr;
    DestAddrOf<false>(dIdx, handle, area);
    const WinLayout& wfam = winResp_;
    const uint32_t dests = ranksPerSupernode + topo_.supernodeCnt;
    RowSender sender;
    LoadDestSender(sender, k, myDests, sCoreIdx, sCoreCnt, dests, wfam, sflow);
    // 信用窗远大于单目的总行数时发送前不读信用（信用读会等在途 ReadNbi，把 RTT 混进发送窗口）
    if (!sender.HasCredit(SPAN_BLOCKS * batchRowsResp_)) {
        (void)sender.TrySyncCredit();
    }
    bool sent = false;
    // ── cat 池排空（自槽 k 已预完结——InitSflowTaskTable 自槽 fin=1，此处不达）──
    const int32_t cat = CatOfDIdx(dIdx);
    // 早排空窗口只排跨超 cat；超内 cat 延后到 B2 入口一次发出
    const bool deferIntra = early && (dIdx < ranksPerSupernode);
    if (cat >= 0 && !deferIntra) {
        const int64_t catBase = CatBase(static_cast<uint32_t>(cat));
        const int64_t region = CatRegionBlocks(static_cast<uint32_t>(cat));
        int64_t cursor = sflow.GetValue(SflowSegIdx(SFLOW_SEG_OWN_OFF, myDests, k));
        int64_t endAll = -1; // 全生产者 done 后的有效槽终点（fin 稳定——每次调用最多算一次）
        // 就绪位批量读：S 核非生产者，复用 producerBuf_ 前 1KB 作扫描缓冲（256 槽）
        LocalTensor<int32_t> flagUb = producerBuf_.Get<int32_t>();
        GlobalTensor<int32_t> flagGm;
        flagGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(poolFlagGM_));
        AscendC::DataCopyExtParams fParams{1U, 0U, 0U, 0U, 0U};
        // isPad=true：blockLen = 槽数×4B 非 32B 对齐（isPad=false 要求 blockLen 32B 对齐，
        // 否则 MTE2 描述符非法、S 核卡死在 MTE2_S 同步）
        AscendC::DataCopyPadExtParams<int32_t> fPad{true, 0, 0, 0};
        while (cursor < region) {
            constexpr int64_t flagScanSlots = 256;
            const int64_t scanSlotCnt = (region - cursor < flagScanSlots) ? (region - cursor) : flagScanSlots;
            fParams.blockLen = static_cast<uint32_t>(scanSlotCnt) * RAIL_I32_BYTES;
            DataCopyPad(flagUb, flagGm[static_cast<uint64_t>(catBase + cursor)], fParams, fPad);
            SyncEv<AscendC::HardEvent::MTE2_S>();
            const int32_t rows = flagUb.GetValue(0);
            if (rows > 0 && rows == static_cast<int32_t>(batchRowsResp_)) {
                // 满块 → span 扩展（连续满块；未就绪即止——本轮先发已就绪部分）
                int64_t span = 1;
                while (span < static_cast<int64_t>(SPAN_BLOCKS) && span < scanSlotCnt) {
                    const int32_t r2 = flagUb.GetValue(static_cast<int32_t>(span));
                    if (r2 != static_cast<int32_t>(batchRowsResp_)) {
                        break;
                    }
                    ++span;
                }
                // span 按信用窗余量钳制：窗口 N 可能小于 span×batch（小通信缓冲），整 span 恒无信用 → 一块不发 → 死锁
                const int32_t spanRoom = static_cast<int32_t>(winResp_.numRows) -
                                         (static_cast<int32_t>(sender.WriteCnt()) - sender.RemoteReadCnt());
                if (spanRoom < static_cast<int32_t>(batchRowsResp_)) {
                    sender.AskCredit(handle, area);
                    break; // 信用不足一块——让位重访（游标未动）
                }
                const int64_t spanMax = static_cast<int64_t>(spanRoom) / static_cast<int32_t>(batchRowsResp_);
                if (span > spanMax) {
                    span = spanMax;
                }
                const uint32_t spanRows = static_cast<uint32_t>(span) * batchRowsResp_;
                if (!sender.HasCredit(spanRows)) {
                    sender.AskCredit(handle, area);
                    break; // 信用不足——让位重访（游标未动）
                }
                sender.SendBatch(
                    handle, area,
                    poolStageGM_ + static_cast<uint64_t>(catBase + cursor) * static_cast<uint64_t>(railStageStride_),
                    spanRows);
                cursor += span;
                sflow.SetValue(SflowSegIdx(SFLOW_SEG_OWN_OFF, myDests, k), static_cast<int32_t>(cursor));
                sent = true;
                SyncEv<AscendC::HardEvent::S_MTE2>(); // flagUb 复写前回收 S 读
                continue;
            }
            if (rows > 0) {
                // 尾块（< 满批）单发
                if (!sender.HasCredit(static_cast<uint32_t>(rows))) {
                    sender.AskCredit(handle, area);
                    break;
                }
                sender.SendBatch(
                    handle, area,
                    poolStageGM_ + static_cast<uint64_t>(catBase + cursor) * static_cast<uint64_t>(railStageStride_),
                    static_cast<uint32_t>(rows));
                cursor += 1;
                sflow.SetValue(SflowSegIdx(SFLOW_SEG_OWN_OFF, myDests, k), static_cast<int32_t>(cursor));
                sent = true;
                SyncEv<AscendC::HardEvent::S_MTE2>(); // flagUb 复写前回收 S 读
                continue;
            }
            // rows == 0：未就绪 or 空洞（生产者 p=cursor%P 已终且其发射数 ≤ k 序）
            const uint32_t p = static_cast<uint32_t>(cursor) % producerCnt_;
            if (Rd32(DoneOf(p)) != 0) {
                const int32_t fin = Rd32(FinOf(p, cat));
                if (static_cast<int64_t>(cursor) / producerCnt_ >= fin) {
                    // 全生产者 done 后只可跳过"最大有效槽"之后的尾部空洞（最大有效槽 = max_p(fin[p]×P + p)，
                    // 槽交织 slot = k×P + p 且各生产者 fin 不同）；其前的空洞仍须逐槽走
                    bool allProdDone = true;
                    for (uint32_t q = 0; q < producerCnt_ && allProdDone; ++q) {
                        if (Rd32(DoneOf(q)) == 0) {
                            allProdDone = false;
                        }
                    }
                    if (allProdDone) {
                        if (endAll < 0) {
                            endAll = 0;
                            for (uint32_t q = 0; q < producerCnt_; ++q) {
                                const int64_t finQ = Rd32(FinOf(q, cat));
                                const int64_t lastSlot = finQ * static_cast<int64_t>(producerCnt_) + q + 1;
                                if (lastSlot > endAll) {
                                    endAll = lastSlot;
                                }
                            }
                        }
                        cursor = (cursor >= endAll) ? region : cursor + 1; // 尾部空洞直跳区界
                    } else {
                        cursor += 1; // 空洞——跳过
                    }
                    sflow.SetValue(SflowSegIdx(SFLOW_SEG_OWN_OFF, myDests, k), static_cast<int32_t>(cursor));
                    SyncEv<AscendC::HardEvent::S_MTE2>();
                    continue;
                }
            }
            SyncEv<AscendC::HardEvent::S_MTE2>();
            break; // 未就绪——本轮让位（外层轮转 + idle 兜底；避免长期占核自旋）
        }
        if (sent) {
            progressed = true;
        }
    }
    // ── F 中继 drain（owner 槽目的）——同任务表路径；early 窗口跳过（B1 环原状态，B2 起才接管）──
    LocalTensor<int32_t> relaySnap; // 三表快照（hasSnap=false = 逐槽直读回退）
    bool hasSnap = false;
    if (!early && dIdx < ranksPerSupernode && fCoreCnt > 0U) {
        ascendc_assert(!IsProducer(aivId_), "rail fwd relay snapshot on producer core: aiv=%u", aivId_);
        const int32_t snapInts = static_cast<int32_t>(fCoreCnt) * static_cast<int32_t>(ranksPerSupernode);
        const int32_t snapStride = (snapInts + RAIL_ALIGN_INTS - 1) / RAIL_ALIGN_INTS * RAIL_ALIGN_INTS;
        // 三表快照 + 其后的生产者完结位快照共用 producerBuf_（PRODUCER_BUF_INTS）：F×rps 过大放不下时不快照，
        // 逐槽直读回退（与任务表路径同语义），杜绝 UB 越界
        hasSnap = static_cast<int64_t>(RAIL_RELAY_CTL_TABLES) * snapStride + static_cast<int64_t>(producerCnt_) <=
                  PRODUCER_BUF_INTS;
        if (hasSnap) {
            relaySnap = producerBuf_.Get<int32_t>(); // S 核 B2 非生产者——与 cat 池就绪位扫描分时复用
            SnapshotRelayTables(relaySnap, fCoreCnt, ranksPerSupernode);
        }
        bool caughtUp = true;
        uint32_t pieceBudget = RELAY_PIECES_PER_VISIT;  // 每次访问中继段数上限（超内池重扫节拍）
        const uint32_t relayCores = FwdB2ActiveCores(); // 仅 B2 有效消费核的环有行
        for (uint32_t f = 0; f < relayCores; ++f) {
            DrainRelayRows<false>(sender, handle, area, sflow, myDests, fCoreCnt, k, dIdx, f, sent, caughtUp,
                                  pieceBudget, relaySnap, hasSnap);
        }
        const bool pending = sflow.GetValue(SflowSegIdx(SFLOW_SEG_PENDING_ACK, myDests, k)) > 0;
        FlushRelayAck<false>(handle, sflow, myDests, fCoreCnt, k, dIdx, caughtUp && pending);
    }
    sflow.SetValue(SflowSegIdx(SFLOW_SEG_FLOW_W, myDests, k), static_cast<int32_t>(sender.WriteCnt()));
    sflow.SetValue(SflowSegIdx(SFLOW_SEG_FLOW_R, myDests, k), sender.RemoteReadCnt());
    sflow.SetValue(SflowSegIdx(SFLOW_SEG_CREDIT_INFLIGHT, myDests, k), sender.CreditInFlight() ? 1 : 0);
    // ── 完结判定：cat 扫完（全生产者 done 且游标 ≥ 区界）+ 中继追平；early 窗口不发 done ──
    if (!early && sflow.GetValue(SflowSegIdx(SFLOW_SEG_FWD_FIN, myDests, k)) == 0) {
        bool catDone = true;
        if (cat >= 0) {
            // 生产者完结位整段快照：替代每轮每目的逐生产者 Rd32（DCache 旁路 ~0.5us/次）；
            // 位于中继三表快照（三表 × snapStride，无快照则为 0）之后，与之不重叠
            const int32_t snapInts = static_cast<int32_t>(fCoreCnt) * static_cast<int32_t>(ranksPerSupernode);
            const int32_t snapStride = (snapInts + RAIL_ALIGN_INTS - 1) / RAIL_ALIGN_INTS * RAIL_ALIGN_INTS;
            const int32_t doneOff =
                hasSnap ? static_cast<int32_t>(RAIL_RELAY_CTL_TABLES) * snapStride : 0; // 容量已随 hasSnap 判定
            LocalTensor<int32_t> doneSnap = producerBuf_.Get<int32_t>()[doneOff];
            GlobalTensor<int32_t> doneGm;
            doneGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(DoneOf(0)));
            AscendC::DataCopyExtParams doneParams{1U, static_cast<uint32_t>(producerCnt_) * RAIL_I32_BYTES, 0U, 0U, 0U};
            AscendC::DataCopyPadExtParams<int32_t> donePad{true, 0, 0, 0};
            DataCopyPad(doneSnap, doneGm, doneParams, donePad);
            SyncEv<AscendC::HardEvent::MTE2_S>();
            for (uint32_t p = 0; p < producerCnt_ && catDone; ++p) {
                if (doneSnap.GetValue(static_cast<int32_t>(p)) == 0) {
                    catDone = false; // 生产者未终——cat 总量未知
                }
            }
            if (catDone) {
                // 终点 = max(fin[p]×P + p + 1)（其余槽皆空洞——游标 ≥ region 恒过终点）
                catDone = sflow.GetValue(SflowSegIdx(SFLOW_SEG_OWN_OFF, myDests, k)) >=
                          static_cast<int32_t>(CatRegionBlocks(static_cast<uint32_t>(cat)));
            }
        }
        if (catDone) {
            bool relayDone = true;
            if (dIdx < ranksPerSupernode && fCoreCnt > 0U) {
                const int32_t snapInts = static_cast<int32_t>(fCoreCnt) * static_cast<int32_t>(ranksPerSupernode);
                const int32_t snapStride = (snapInts + RAIL_ALIGN_INTS - 1) / RAIL_ALIGN_INTS * RAIL_ALIGN_INTS;
                for (uint32_t f = 0; f < fCoreCnt && relayDone; ++f) {
                    const uint64_t idx = static_cast<uint64_t>(f) * ranksPerSupernode + dIdx;
                    // eof 单调 0→1，快照见 1 即终（无快照则直读）；staged 只增、快照可能偏小，
                    // 追平判定一律直读（每目的仅终结时一次）
                    const bool eofSeen =
                        hasSnap ? (relaySnap.GetValue(static_cast<int32_t>(RAIL_RELAY_CTL_TABLES - 1U) * snapStride +
                                                      static_cast<int32_t>(idx)) != 0) :
                                  (Rd32(relayEofGM_ + idx * RAIL_I32_BYTES) != 0);
                    relayDone = eofSeen && (sflow.GetValue(SflowDrainedLocalIdx(myDests, fCoreCnt, k, f)) ==
                                            Rd32(relayStagedGM_ + idx * RAIL_I32_BYTES));
                }
            }
            if (relayDone) {
                sender.Finish(handle, area);
                sflow.SetValue(SflowSegIdx(SFLOW_SEG_FWD_FIN, myDests, k), 1);
                unfinished--;
                progressed = true;
            }
        }
    }
}

// S 核 B2 主循环：sflow 初始化（无任务表——自槽/普通目的流状态）+ 轮转推进。
// 生产者池以 cat 为单位交织（slot = k×P + p），S 排空按槽序（满块 span、尾块单发、空洞跳过）。
// resume=true：B1 早排空窗口已建流状态（游标/writeCnt/remoteRead 均在 sflow 持久）——跳过重置。
// earlyDrain 独立入口（B1 窗口）：只 drain 不完结，全生产者 done 即返回（不阻 B1 尾屏障）。
template <bool HasSf>
__aicore__ inline void EngramFetchTrainRailAlignedArch35::SendLoopStream(bool resume)
{
    if (aivId_ >= sendCoreEnd_) {
        return;
    }
    const uint32_t sCoreIdx = aivId_;
    const uint32_t sCoreCnt = sendCoreEnd_;
    const uint32_t ranksPerSupernode = topo_.ranksPerSupernode;
    const uint32_t dests = topo_.writerSlots;
    const uint32_t fCoreCnt = fwdCoreEnd_ - sendCoreEnd_;
    const uint32_t myDests = (sCoreIdx < dests) ? ((dests - 1U - sCoreIdx) / sCoreCnt + 1U) : 0U;
    stageSeq_ = 0;
    for (uint32_t s = 0; s < S_STAGE_SLOTS; ++s) {
        stageSlotHandle_[s] = 0;
    }
    LocalTensor<int32_t> sflow = sFlowBuf_.Get<int32_t>();
    uint32_t unfinished = 0;
    if (!resume) {
        // sflow 初始化（无任务：taskIdx 恒 -1、ownOff=0 即 cat 游标、fin 按自槽预置）
        for (uint32_t i = 0; i < SflowTotalInts(myDests, fCoreCnt); ++i) {
            sflow.SetValue(static_cast<int32_t>(i), 0);
        }
        for (uint32_t k = 0; k < myDests; ++k) {
            sflow.SetValue(SflowSegIdx(SFLOW_SEG_TASK_IDX, myDests, k), -1);
        }
        for (uint32_t k = 0; k < myDests; ++k) {
            const uint32_t dIdx = sCoreIdx + k * sCoreCnt;
            const bool selfSlot = (dIdx < ranksPerSupernode && dIdx == me_.local) ||
                                  (dIdx >= ranksPerSupernode && dIdx == ranksPerSupernode + me_.supernode);
            if (selfSlot) {
                sflow.SetValue(SflowSegIdx(SFLOW_SEG_FWD_FIN, myDests, k), 1); // 自槽空置——永不完结工作
            } else {
                unfinished++;
            }
        }
    } else {
        for (uint32_t k = 0; k < myDests; ++k) {
            if (sflow.GetValue(SflowSegIdx(SFLOW_SEG_FWD_FIN, myDests, k)) == 0) {
                unfinished++;
            }
        }
    }
    uint64_t idleT0 = WinNowUs();
    while (unfinished > 0U) {
        bool progressed = false;
        for (uint32_t k = 0; k < myDests; ++k) {
            if (sflow.GetValue(SflowSegIdx(SFLOW_SEG_FWD_FIN, myDests, k)) != 0) {
                continue;
            }
            ProcessDestOnceStream<false, HasSf>(k, sflow, myDests, sCoreIdx, sCoreCnt, ranksPerSupernode, fCoreCnt,
                                                unfinished, progressed);
        }
        if (unfinished == 0U) {
            break;
        }
        if (!progressed) {
            HandleIdleRound<false>(sflow, myDests, sCoreIdx, sCoreCnt, ranksPerSupernode, fCoreCnt, idleT0, unfinished);
        } else {
            idleT0 = WinNowUs(); // 有进展——"距上次进展"计时复位
        }
    }
}

// S 核 B1 早排空窗口：B1 协议完结（EOF/ack 收尾）后、B1 尾屏障前，把已就绪池块提前发出
// 仅 cat 池 drain：不碰 B1 中继环（F 原状态）、不发 done（B2 resume 接管：补剩余块 + Finish）。
// 流状态持久在 sflow（UB），C1 各 pass 不触碰 sFlowBuf_——resume 无缝续接。
template <bool HasSf>
__aicore__ inline void EngramFetchTrainRailAlignedArch35::DrainEarlyWindow()
{
    if (aivId_ >= sendCoreEnd_) {
        return;
    }
    const uint32_t sCoreIdx = aivId_;
    const uint32_t sCoreCnt = sendCoreEnd_;
    const uint32_t ranksPerSupernode = topo_.ranksPerSupernode;
    const uint32_t dests = topo_.writerSlots;
    const uint32_t fCoreCnt = fwdCoreEnd_ - sendCoreEnd_;
    const uint32_t myDests = (sCoreIdx < dests) ? ((dests - 1U - sCoreIdx) / sCoreCnt + 1U) : 0U;
    if (myDests == 0U) {
        return;
    }
    stageSeq_ = 0;
    for (uint32_t s = 0; s < S_STAGE_SLOTS; ++s) {
        stageSlotHandle_[s] = 0;
    }
    // sflow 初始化（同 SendLoopStream 非 resume；早排空建流，B2 resume 续）
    LocalTensor<int32_t> sflow = sFlowBuf_.Get<int32_t>();
    for (uint32_t i = 0; i < SflowTotalInts(myDests, fCoreCnt); ++i) {
        sflow.SetValue(static_cast<int32_t>(i), 0);
    }
    for (uint32_t k = 0; k < myDests; ++k) {
        sflow.SetValue(SflowSegIdx(SFLOW_SEG_TASK_IDX, myDests, k), -1);
        const uint32_t dIdx = sCoreIdx + k * sCoreCnt;
        const bool selfSlot = (dIdx < ranksPerSupernode && dIdx == me_.local) ||
                              (dIdx >= ranksPerSupernode && dIdx == ranksPerSupernode + me_.supernode);
        if (selfSlot) {
            sflow.SetValue(SflowSegIdx(SFLOW_SEG_FWD_FIN, myDests, k), 1);
        }
    }
    uint32_t dummy = 0;
    uint64_t idleT0 = WinNowUs();
    while (true) {
        bool progressed = false;
        bool allDrained = true;
        for (uint32_t k = 0; k < myDests; ++k) {
            if (sflow.GetValue(SflowSegIdx(SFLOW_SEG_FWD_FIN, myDests, k)) != 0) {
                continue; // 自槽
            }
            const uint32_t dIdx = sCoreIdx + k * sCoreCnt;
            const int32_t cat = CatOfDIdx(dIdx);
            if (cat < 0) {
                continue;
            }
            if (dIdx < ranksPerSupernode) {
                continue; // 超内 cat 延后 B2 突发——早窗口不计入排空判定
            }
            if (sflow.GetValue(SflowSegIdx(SFLOW_SEG_OWN_OFF, myDests, k)) >=
                static_cast<int32_t>(CatRegionBlocks(static_cast<uint32_t>(cat)))) {
                continue; // cat 已扫到界（生产者全 done + 空洞走完）
            }
            allDrained = false;
            ProcessDestOnceStream<false, HasSf>(k, sflow, myDests, sCoreIdx, sCoreCnt, ranksPerSupernode, fCoreCnt,
                                                dummy, progressed, true);
        }
        if (allDrained) {
            break;
        }
        if (!progressed) {
            // 无新块且全部早产已返回——早排空收口（剩余未就绪槽/尾块由 B2 resume 续排 + 完结）
            bool allEarlyDone = true;
            for (uint32_t p = 0; p < producerCnt_ && allEarlyDone; ++p) {
                if (Rd32(EarlyDoneOf(p)) == 0) {
                    allEarlyDone = false;
                }
            }
            if (allEarlyDone) {
                break;
            }
            // 无进展：块未就绪（生产者仍在产）或信用窗满——60s 兜底断言（生产有界）
            ascendc_assert(WinNowUs() - idleT0 < WIN_TIMEOUT_US, "early drain starved: aiv=%u", aivId_);
        } else {
            idleT0 = WinNowUs();
        }
    }
}

// ── F 核：纯消费 + 暂存（不碰通道）。行块分块入 UB → 同 dst 连续行 run 扫描：
//    dst==self 本地终点（UB 直处理）；否则 run 一次批量拷入暂存环。rail 区收齐即置 EOF。
/// @brief F 核纯消费循环：单相消费 rail 区（行块批处理）
/// @return 无（aivId_ 不在 F 组时直接返回）
template <bool IsReq, bool HasSf>
__aicore__ inline void EngramFetchTrainRailAlignedArch35::FwdLoopF()
{
    if (aivId_ < sendCoreEnd_ || aivId_ >= fwdCoreEnd_) {
        return;
    }
    uint32_t fCoreIdx = aivId_ - sendCoreEnd_;
    uint32_t fCoreCnt = fwdCoreEnd_ - sendCoreEnd_;
    if (fCoreCnt == 0U) {
        return;
    }
    const uint32_t ranksPerSupernode = topo_.ranksPerSupernode;
    const uint32_t slots = ranksPerSupernode; // [0,ranksPerSupernode)=owner 槽（键 L_T）
    const WinLayout& wfam = IsReq ? winReq_ : winResp_;

    LocalTensor<int32_t> staged = flowBuf_.Get<int32_t>();                // [0,slots)：每槽滚动 staged
    LocalTensor<int32_t> published = staged[static_cast<int32_t>(slots)]; // [slots,2slots)：已发布对账
    for (uint32_t i = 0; i < 2U * slots; ++i) {
        staged.SetValue(static_cast<int32_t>(i), 0);
    }

    if constexpr (IsReq) {
        // B1 保持单消费者：(src,entry,token) 收集段的到达序仍是 C1 稳定散射输入。
        for (uint32_t sn = fCoreIdx; sn < topo_.supernodeCnt; sn += fCoreCnt) {
            if (sn == me_.supernode) {
                continue;
            }
            RecvLoop(
                RailArea(localWin_, wfam, sn), wfam, *tpipe_, creditBuf_.Get<int32_t>(),
                [ this, &staged, &published, fCoreIdx, slots ](GM_ADDR blockGM, uint32_t rows)
                    __attribute__((cce_aicore)) {
                        HandleFwdRows<true, HasSf>(blockGM, rows, staged, published, fCoreIdx, slots, nullptr, 0U);
                    });
        }
    } else {
        // B2 行自带 token：rail 区不再要求行序，单 rail 区可按块 round-robin 分给一组 F 核。
        uint32_t railAreas = (topo_.supernodeCnt > 1U) ? (topo_.supernodeCnt - 1U) : 0U;
        uint32_t groups = (railAreas < fCoreCnt) ? railAreas : fCoreCnt;
        const uint32_t activeCores = FwdB2ActiveCores(); // 含信用窗收缩与 FWD_B2_CORE_CAP 上限
        uint32_t groupSize = (groups > 0U) ? activeCores / groups : 0U;
        if (fCoreIdx < activeCores) {
            uint32_t group = fCoreIdx / groupSize;
            uint32_t worker = fCoreIdx % groupSize;
            for (uint32_t sn = group; sn < topo_.supernodeCnt; sn += groups) {
                if (sn == me_.supernode) {
                    continue;
                }
                ParallelRailRecvResp<HasSf>(RailArea(localWin_, wfam, sn), sn, group, worker, groupSize, staged,
                                            published);
            }
        }
    }
    PublishRelayEof(tpipe_, creditBuf_, relayEofGM_, 0, ranksPerSupernode, fCoreIdx,
                    slots); // owner 槽仅本相供行——rail 族收齐即 EOF
}

// F 暂存环单槽基址（环格按 mult × 两族批块取大开）
__aicore__ inline GM_ADDR EngramFetchTrainRailAlignedArch35::RelaySlotAddr(uint32_t slot, uint32_t fCoreIdx,
                                                                           uint32_t slots)
{
    return relayGM_ + (static_cast<uint64_t>(fCoreIdx) * slots + slot) * relayRingStride_;
}

// 环容量（行）：mult × 批行数(族)——F 背压上限 = 环容量（S 惰性 ack 阈值同款）
__aicore__ inline uint32_t EngramFetchTrainRailAlignedArch35::RelayRingRows(bool isReq) const
{
    return isReq ? relayRingRowsReq_ : relayRingRowsResp_;
}

// B2 rail 区并行消费的有效 F 核数（F 分发与 S 中继环扫描同式）：groups = min(railAreas, fCoreCnt)，
// groupSize = min(fCoreCnt/groups, 信用窗块数, FWD_B2_CORE_CAP)；f < 返回值的核才会在 B2 向中继环写行。
__aicore__ inline uint32_t EngramFetchTrainRailAlignedArch35::FwdB2ActiveCores()
{
    const uint32_t fCoreCnt = fwdCoreEnd_ - sendCoreEnd_;
    const uint32_t railAreas = (topo_.supernodeCnt > 1U) ? (topo_.supernodeCnt - 1U) : 0U;
    const uint32_t groups = (railAreas < fCoreCnt) ? railAreas : fCoreCnt;
    uint32_t groupSize = (groups > 0U) ? fCoreCnt / groups : 0U;
    const uint32_t creditChunks = RespCreditChunks();
    if (groupSize > creditChunks) {
        groupSize = creditChunks;
    }
    if (groupSize > FWD_B2_CORE_CAP) {
        groupSize = FWD_B2_CORE_CAP;
    }
    return groups * groupSize;
}

__aicore__ inline uint32_t EngramFetchTrainRailAlignedArch35::RespCreditChunks() const
{
    return (batchRowsResp_ > 0U) ? (winResp_.numRows + batchRowsResp_ - 1U) / batchRowsResp_ : 1U;
}

// run 批量暂存：run 行已连续位于 UB 块（ubRowBeg 起），按环余量分段拷入 owner 槽环区
// （UB→GM 单次 MTE3 段拷、段间环回绕拆分；调用方保证本函数返回时全部 MTE3 已入队，
// 块尾统一 SyncEv<MTE3_S> 后发布计数）。行原样（含 32B 头）。
template <bool IsReq, bool HasSf>
__aicore__ inline void EngramFetchTrainRailAlignedArch35::StageRelayRunFromUb(LocalTensor<uint8_t>& ub,
                                                                              uint32_t ubRowBeg, uint32_t runRows,
                                                                              uint32_t rowStride, uint32_t slot,
                                                                              LocalTensor<int32_t>& staged,
                                                                              uint32_t fCoreIdx, uint32_t slots)
{
    const uint64_t idx = static_cast<uint64_t>(fCoreIdx) * slots + slot;
    const uint32_t ringRows = RelayRingRows(IsReq);
    const uint32_t pieceCap = MAX_BLOCK_LEN_BYTES / rowStride; // 单段 ≤ MAX_BLOCK_LEN_BYTES（blockLen uint16）
    GlobalTensor<uint8_t> ringGm;
    ringGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(RelaySlotAddr(slot, fCoreIdx, slots)));
    uint32_t done = 0U;
    uint64_t t0 = WinNowUs();
    while (done < runRows) {
        const int32_t n = staged.GetValue(static_cast<int32_t>(slot));
        int32_t acked = Rd32(relayDrainedGM_ + idx * RAIL_I32_BYTES); // S 惰性 ack——GM 读最新
        int32_t room = static_cast<int32_t>(ringRows) - (n - acked); // 环余量（SPSC：F 单写 n、S 单写 acked）
        if (room <= 0) {
            // 背压：环满——等属主 S 核 drain+ack（真墙钟 60s 兜底）
            ascendc_assert(WinNowUs() - t0 < WIN_TIMEOUT_US,
                           "rail fwd relay backpressure timeout: f=%u, slot=%u, staged=%d", fCoreIdx, slot, n);
            continue;
        }
        uint32_t ringPos = static_cast<uint32_t>(n) % ringRows;
        uint32_t fit = ringRows - ringPos; // 环回绕拆段
        uint32_t piece = runRows - done;
        if (piece > static_cast<uint32_t>(room)) {
            piece = static_cast<uint32_t>(room);
        }
        if (piece > fit) {
            piece = fit;
        }
        if (piece > pieceCap) {
            piece = pieceCap;
        }
        AscendC::DataCopyExtParams dParams{1U, piece * rowStride, 0U, 0U, 0U};
        AscendC::DataCopyPad(ringGm[static_cast<uint64_t>(ringPos) * rowStride], ub[(ubRowBeg + done) * rowStride],
                             dParams);
        staged.SetValue(static_cast<int32_t>(slot), n + static_cast<int32_t>(piece));
        done += piece;
        t0 = WinNowUs(); // 有进展——背压计时复位
    }
}

// 行块批处理：分块整拷入 UB（req 行恒 32B：块即全行；resp 含头+数据）→ 同 dst 连续 run 扫描
// → relay run 段拷入环 / dst==self 终点行（B1 收集 / B2 散位）UB 直处理 → 块尾一次 MTE3_S
// + touched 槽计数发布（对账 published，仅 dirty 槽写 GM）
template <bool IsReq, bool HasSf>
__aicore__ inline void EngramFetchTrainRailAlignedArch35::HandleFwdRows(GM_ADDR blockGM, uint32_t rows,
                                                                        LocalTensor<int32_t>& staged,
                                                                        LocalTensor<int32_t>& published,
                                                                        uint32_t fCoreIdx, uint32_t slots,
                                                                        GM_ADDR readProgress, uint32_t progressRow)
{
    const uint32_t rowStride = IsReq ? winReq_.rowStride : winResp_.rowStride;
    LocalTensor<uint8_t> ub = rowBlockBuf_.Get<uint8_t>(); // F 核独用（S 核才用 rowBlock 拼块）
    const uint32_t ubBytes = static_cast<uint32_t>(stageRingStride_);
    const uint32_t chunkCap = ubBytes / rowStride;
    const uint32_t rowStrideWords = rowStride / RAIL_I32_BYTES;
    for (uint32_t beg = 0U; beg < rows;) {
        uint32_t n = (rows - beg < chunkCap) ? (rows - beg) : chunkCap;
        GlobalTensor<uint8_t> srcGm;
        srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(blockGM + static_cast<uint64_t>(beg) * rowStride));
        AscendC::DataCopyExtParams rParams{1U, n * rowStride, 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<uint8_t> rPad{false, 0, 0, 0};
        AscendC::DataCopyPad(ub, srcGm, rParams, rPad);
        SyncEv<AscendC::HardEvent::MTE2_MTE3>(); // 块数据供 MTE3 段拷（relay 终点行含数据）
        SyncEv<AscendC::HardEvent::MTE2_S>();    // S 扫描行头
        if (readProgress != nullptr) {
            // GM→UB 完成即可释放远端行格；relay/散位继续在本地流水，不被 MTE3 拖住信用。
            Wr32(readProgress, static_cast<int32_t>(progressRow + beg + n));
        }
        LocalTensor<int32_t> words = ub.ReinterpretCast<int32_t>();
        uint32_t row = 0U;
        while (row < n) {
            uint32_t dst = static_cast<uint32_t>(words.GetValue(static_cast<int32_t>(row * rowStrideWords)));
            // 同 dst 连续行 run（对端 S 按任务序发送，dst 段天然连续）
            const uint32_t runEnd =
                row + SameFieldRunLen(words, row, n, rowStrideWords, RAIL_ROWHEAD_DST_IDX, static_cast<int32_t>(dst));
            if (static_cast<int32_t>(dst) < 0) {
                row = runEnd; // 哨兵填充行（尾块补齐）——不中继、不散位
                continue;
            }
            if (dst == myGlobalRank_) { // 轨道对端即终点（dst==self）→ 直接本地终点
                if constexpr (IsReq) {
                    // (entry, src) 收集 + 同源 run 计数——传入 run 起点的切片视图（行距不变）
                    CollectReqRowsFromUb(words[static_cast<int32_t>(row * rowStrideWords)], rowStrideWords,
                                         runEnd - row);
                } else {
                    ScatterRespRowsFromUb<HasSf>(ub[static_cast<uint32_t>(row * rowStride)], rowStride, runEnd - row);
                }
            } else {
                uint32_t ownerLocal = 0;
                (void)FwdRoute(topo_, me_, dst, ownerLocal); // 轨道区行 dst 必在本超节点
                StageRelayRunFromUb<IsReq, HasSf>(ub, row, runEnd - row, rowStride, ownerLocal, staged, fCoreIdx,
                                                  slots);
            }
            row = runEnd;
        }
        SyncEv<AscendC::HardEvent::MTE3_S>();  // 本块全部 MTE3 落地 → UB 可复写 / 计数可发布
        for (uint32_t s = 0; s < slots; ++s) { // 只发布本块动过的槽（staged 与 published 对账）
            int32_t cur = staged.GetValue(static_cast<int32_t>(s));
            int32_t pub = published.GetValue(static_cast<int32_t>(s));
            if (cur != pub) {
                Wr32(relayStagedGM_ + (static_cast<uint64_t>(fCoreIdx) * slots + s) * RAIL_I32_BYTES, cur);
                published.SetValue(static_cast<int32_t>(s), cur);
            }
        }
        beg += n;
    }
}

// B2 单 rail 区并行消费：chunk = 发送批行数，数据 worker 按 round-robin 分块。
// worker 0 专职汇总数据 worker 的最小已入 UB 行数并回写 read credit；token 自带使块间顺序可变。
template <bool HasSf>
__aicore__ inline void EngramFetchTrainRailAlignedArch35::ParallelRailRecvResp(GM_ADDR area, uint32_t sn,
                                                                               uint32_t group, uint32_t worker,
                                                                               uint32_t groupSize,
                                                                               LocalTensor<int32_t>& staged,
                                                                               LocalTensor<int32_t>& published)
{
    const uint32_t rowStride = winResp_.rowStride;
    const uint32_t chunkRows = batchRowsResp_;
    const uint32_t fCoreIdx = aivId_ - sendCoreEnd_;
    const uint32_t slots = topo_.ranksPerSupernode;
    GM_ADDR progress = parallelReadGM_ + static_cast<uint64_t>(group * groupSize + worker) * RAIL_I32_BYTES;
    const uint32_t dataWorkers = (groupSize > 1U) ? (groupSize - 1U) : 1U;
    uint32_t nextRow = ((groupSize > 1U && worker > 0U) ? (worker - 1U) : 0U) * chunkRows;
    uint32_t readRows = 0U;
    uint64_t lastProgressUs = WinNowUs();
    for (;;) {
        int32_t writeRows = ReadCnt(area, CNT_WRITE_OFF);
        int32_t doneRows = ReadCnt(area, CNT_DONE_OFF);
        if (doneRows > 0 && writeRows < doneRows - 1) {
            writeRows = doneRows - 1; // done 可见即 [0, done-1) 行已落地（同 ParallelRecvRespArea）
        }
        if (worker == 0U && groupSize > 1U) {
            int32_t minNext = writeRows;
            for (uint32_t w = 1U; w < groupSize; ++w) {
                int32_t value = Rd32(parallelReadGM_ + static_cast<uint64_t>(group * groupSize + w) * RAIL_I32_BYTES);
                if (value < minNext) {
                    minNext = value;
                }
            }
            if (minNext > static_cast<int32_t>(readRows)) {
                readRows = static_cast<uint32_t>(minNext);
                WriteLocalReadCnt(area, readRows, *tpipe_, creditBuf_.Get<int32_t>());
                lastProgressUs = WinNowUs();
            }
            if (doneRows > 0) {
                const uint32_t totalRows = static_cast<uint32_t>(doneRows - 1);
                bool allDone = true;
                for (uint32_t w = 1U; w < groupSize; ++w) {
                    if (Rd32(parallelReadGM_ + static_cast<uint64_t>(group * groupSize + w) * RAIL_I32_BYTES) <
                        static_cast<int32_t>(totalRows)) {
                        allDone = false;
                        break;
                    }
                }
                if (allDone) {
                    WriteLocalReadCnt(area, totalRows, *tpipe_, creditBuf_.Get<int32_t>());
                    return;
                }
            }
            ascendc_assert(WinNowUs() - lastProgressUs < WIN_TIMEOUT_US,
                           "rail fwd parallel credit timeout: sn=%u write=%d done=%d read=%u", sn, writeRows, doneRows,
                           readRows);
            continue;
        }
        if (worker == 0U) {
            int32_t value = Rd32(progress);
            if (value > static_cast<int32_t>(readRows)) {
                readRows = static_cast<uint32_t>(value);
                WriteLocalReadCnt(area, readRows, *tpipe_, creditBuf_.Get<int32_t>());
            }
        }
        if (nextRow < static_cast<uint32_t>(writeRows)) {
            const bool finalBlock = (doneRows > 0) && (writeRows == doneRows - 1);
            if (writeRows - static_cast<int32_t>(nextRow) >= static_cast<int32_t>(chunkRows) || finalBlock) {
                uint32_t rows = static_cast<uint32_t>(writeRows) - nextRow;
                if (rows > chunkRows) {
                    rows = chunkRows;
                }
                uint32_t done = 0U;
                while (done < rows) {
                    const uint32_t slot = (nextRow + done) % winResp_.numRows;
                    uint32_t piece = winResp_.numRows - slot;
                    if (piece > rows - done) {
                        piece = rows - done;
                    }
                    HandleFwdRows<false, HasSf>(RowSlot(area, winResp_, slot), piece, staged, published, fCoreIdx,
                                                slots, progress, nextRow + done);
                    done += piece;
                }
                nextRow += dataWorkers * chunkRows;
                lastProgressUs = WinNowUs();
            }
        }
        if (doneRows > 0) {
            const uint32_t totalRows = static_cast<uint32_t>(doneRows - 1);
            if (nextRow >= totalRows) {
                Wr32(progress, static_cast<int32_t>(totalRows));
                if (worker == 0U) {
                    uint64_t waitStart = WinNowUs();
                    for (uint32_t w = 1U; w < groupSize; ++w) {
                        GM_ADDR slot = parallelReadGM_ + static_cast<uint64_t>(group * groupSize + w) * RAIL_I32_BYTES;
                        while (Rd32(slot) < static_cast<int32_t>(totalRows)) {
                            ascendc_assert(WinNowUs() - waitStart < WIN_TIMEOUT_US,
                                           "rail fwd parallel recv drain timeout: sn=%u worker=%u total=%u", sn, w,
                                           totalRows);
                        }
                    }
                    WriteLocalReadCnt(area, totalRows, *tpipe_, creditBuf_.Get<int32_t>());
                }
                return;
            }
        }
        ascendc_assert(WinNowUs() - lastProgressUs < WIN_TIMEOUT_US,
                       "rail fwd parallel recv timeout: sn=%u worker=%u write=%d done=%d next=%u", sn, worker,
                       writeRows, doneRows, nextRow);
    }
}

// 发布本 F 核 [fromSlot, toSlot) 的 EOF 标志
// B2 单区并行消费（通用版）：chunk = 发送批行数，数据 worker 按 round-robin 分块。
// worker 0 专职汇总数据 worker 的最小已入 UB 行数并回写 read credit；token 自带使块间顺序可变。
// progressBase 为本组 worker 游标数组基址（rail 区/F 组与 owner 区/O 组各自独立）。
template <bool HasSf, typename ConsumeFn>
__aicore__ inline void EngramFetchTrainRailAlignedArch35::ParallelRecvRespArea(GM_ADDR area, uint32_t group,
                                                                               uint32_t worker, uint32_t groupSize,
                                                                               GM_ADDR progressBase,
                                                                               ConsumeFn&& consume)
{
    const uint32_t chunkRows = batchRowsResp_;
    GM_ADDR progress = progressBase + static_cast<uint64_t>(group * groupSize + worker) * RAIL_I32_BYTES;
    const uint32_t dataWorkers = (groupSize > 1U) ? (groupSize - 1U) : 1U;
    uint32_t nextRow = ((groupSize > 1U && worker > 0U) ? (worker - 1U) : 0U) * chunkRows;
    uint32_t readRows = 0U;
    uint32_t idleRounds = 0U;
    uint64_t lastProgressUs = WinNowUs();
    for (;;) {
        int32_t writeRows = ReadCnt(area, CNT_WRITE_OFF);
        int32_t doneRows = ReadCnt(area, CNT_DONE_OFF);
        if (doneRows > 0 && writeRows < doneRows - 1) {
            // done 在全部数据+notify Drain 之后单写：done 可见即 [0, done-1) 行已全部落地；
            // 以 done-1 兜底 write，不依赖最后一次计数写的可见性（数据缺失仍由 exactly equal 校验暴露）。
            writeRows = doneRows - 1;
        }
        if (worker == 0U && groupSize > 1U) {
            int32_t minNext = writeRows;
            uint32_t minW = 0U; // 最落后数据 worker（仅随超时 assert 打出）
            for (uint32_t w = 1U; w < groupSize; ++w) {
                int32_t value = Rd32(progressBase + static_cast<uint64_t>(group * groupSize + w) * RAIL_I32_BYTES);
                if (value < minNext) {
                    minNext = value;
                    minW = w;
                }
            }
            if (minNext > static_cast<int32_t>(readRows)) {
                readRows = static_cast<uint32_t>(minNext);
                WriteLocalReadCnt(area, readRows, *tpipe_, creditBuf_.Get<int32_t>());
                lastProgressUs = WinNowUs();
                idleRounds = 0U;
            }
            if (doneRows > 0) {
                const uint32_t totalRows = static_cast<uint32_t>(doneRows - 1);
                bool allDone = true;
                for (uint32_t w = 1U; w < groupSize; ++w) {
                    if (Rd32(progressBase + static_cast<uint64_t>(group * groupSize + w) * RAIL_I32_BYTES) <
                        static_cast<int32_t>(totalRows)) {
                        allDone = false;
                        break;
                    }
                }
                if (allDone) {
                    WriteLocalReadCnt(area, totalRows, *tpipe_, creditBuf_.Get<int32_t>());
                    return;
                }
            }
            ascendc_assert(WinNowUs() - lastProgressUs < WIN_TIMEOUT_US,
                           "rail fwd parallel credit timeout: write=%d done=%d read=%u minNext=%d minW=%u grp=%u sz=%u",
                           writeRows, doneRows, readRows, minNext, minW, group, groupSize);
        } else {
            if (worker == 0U) {
                int32_t value = Rd32(progress);
                if (value > static_cast<int32_t>(readRows)) {
                    readRows = static_cast<uint32_t>(value);
                    WriteLocalReadCnt(area, readRows, *tpipe_, creditBuf_.Get<int32_t>());
                }
            }
            if (nextRow < static_cast<uint32_t>(writeRows)) {
                const bool finalBlock = (doneRows > 0) && (writeRows == doneRows - 1);
                if (writeRows - static_cast<int32_t>(nextRow) >= static_cast<int32_t>(chunkRows) || finalBlock) {
                    uint32_t rows = static_cast<uint32_t>(writeRows) - nextRow;
                    if (rows > chunkRows) {
                        rows = chunkRows;
                    }
                    uint32_t done = 0U;
                    while (done < rows) {
                        const uint32_t slot = (nextRow + done) % winResp_.numRows;
                        uint32_t piece = winResp_.numRows - slot;
                        if (piece > rows - done) {
                            piece = rows - done;
                        }
                        consume(RowSlot(area, winResp_, slot), piece, nextRow + done, progress);
                        done += piece;
                    }
                    nextRow += dataWorkers * chunkRows;
                    lastProgressUs = WinNowUs();
                    idleRounds = 0U;
                }
            }
            if (doneRows > 0) {
                const uint32_t totalRows = static_cast<uint32_t>(doneRows - 1);
                if (nextRow >= totalRows) {
                    Wr32(progress, static_cast<int32_t>(totalRows));
                    if (worker == 0U) {
                        uint64_t waitStart = WinNowUs();
                        for (uint32_t w = 1U; w < groupSize; ++w) {
                            GM_ADDR slot = progressBase + static_cast<uint64_t>(group * groupSize + w) * RAIL_I32_BYTES;
                            while (Rd32(slot) < static_cast<int32_t>(totalRows)) {
                                ascendc_assert(WinNowUs() - waitStart < WIN_TIMEOUT_US,
                                               "rail fwd parallel recv drain timeout: worker=%u total=%u", w,
                                               totalRows);
                            }
                        }
                        WriteLocalReadCnt(area, totalRows, *tpipe_, creditBuf_.Get<int32_t>());
                    }
                    return;
                }
            }
        }
        ascendc_assert(WinNowUs() - lastProgressUs < WIN_TIMEOUT_US,
                       "rail fwd parallel recv timeout: worker=%u write=%d done=%d next=%u", worker, writeRows,
                       doneRows, nextRow);
        if (++idleRounds >= WIN_RECV_BACKOFF_ROUNDS) {
            volatile uint32_t spin = WIN_RECV_BACKOFF_SPIN;
            while (spin--) {
            }
            idleRounds = 0U;
        }
    }
}

// ── O 核：B1 轮询 owner-req 区做 (src,entry) 记账；B2 轮询 owner-resp 区散位进 fetched。
//    行块分块入 UB → 批 MTE3 散位 / SoA 攒批收集
/// @brief O 核收集循环：轮询名下 owner 区 + 本地桶任务（行块批处理）
/// @return 无（aivId_ 不在 O 组时直接返回）
__aicore__ inline OwnerRespGroups EngramFetchTrainRailAlignedArch35::OwnerRespGrouping() const
{
    OwnerRespGroups plan{0U, 0U, 0U, 0U, 0U};
    if (aivId_ < fwdCoreEnd_ || totalBlocks_ <= fwdCoreEnd_) {
        return plan;
    }
    const uint32_t oCoreIdx = aivId_ - fwdCoreEnd_;
    const uint32_t oCoreCnt = totalBlocks_ - fwdCoreEnd_;
    const uint32_t ranksPerSupernode = topo_.ranksPerSupernode;
    plan.ownerAreas = (ranksPerSupernode > 1U) ? (ranksPerSupernode - 1U) : 0U;
    if (plan.ownerAreas == 0U) {
        return plan;
    }
    plan.groups = (plan.ownerAreas < oCoreCnt) ? plan.ownerAreas : oCoreCnt;
    const uint32_t groupSize = oCoreCnt / plan.groups;
    const uint32_t creditChunks = RespCreditChunks();
    plan.workers = (groupSize > creditChunks) ? creditChunks : groupSize;
    if (plan.workers == 0U || oCoreIdx >= plan.groups * plan.workers) {
        plan.groups = 0U;
        return plan;
    }
    plan.group = oCoreIdx / plan.workers;
    plan.worker = oCoreIdx % plan.workers;
    return plan;
}

__aicore__ inline uint32_t EngramFetchTrainRailAlignedArch35::OwnerPeerLocal(uint32_t peerIdx) const
{
    return (peerIdx < me_.local) ? peerIdx : peerIdx + 1U;
}

template <bool IsReq, bool HasSf>
__aicore__ inline void EngramFetchTrainRailAlignedArch35::OwnerLoopO()
{
    if (aivId_ < fwdCoreEnd_) {
        return;
    }
    uint32_t oCoreIdx = aivId_ - fwdCoreEnd_;
    uint32_t oCoreCnt = totalBlocks_ - fwdCoreEnd_;
    if (oCoreCnt == 0U) {
        return;
    }
    const WinLayout& wfam = IsReq ? winReq_ : winResp_;
    if constexpr (IsReq) {
        // B1 保持单消费者：owner-req 区的到达序是 C1 稳定散射输入（与 host golden 对齐）。
        // 名下 owner 收件区轮转（L' = 写者本地号；ranksPerSupernode 格，自槽 myL 空置）
        const uint32_t ranksPerSupernode = topo_.ranksPerSupernode;
        for (uint32_t peerLocal = oCoreIdx; peerLocal < ranksPerSupernode; peerLocal += oCoreCnt) {
            if (peerLocal == me_.local) {
                continue;
            }
            RecvLoop(
                OwnArea(localWin_, wfam, peerLocal), wfam, *tpipe_,
                creditBuf_.Get<int32_t>(), [this](GM_ADDR blockGM, uint32_t rows) __attribute__((cce_aicore)) {
                    HandleOwnerRows<IsReq, HasSf>(blockGM, rows);
                });
        }
    } else {
        // B2 行自带 token（散位按 token 摆位、计数原子累加），owner-resp 区可分块并行消费；
        // O 组从"每区 1 消费者"扩展为全组 worker（对齐 F 组 rail 区并行消费同款协议）。
        const OwnerRespGroups plan = OwnerRespGrouping();
        if (plan.groups == 0U) {
            return;
        }
        for (uint32_t peerIdx = plan.group; peerIdx < plan.ownerAreas; peerIdx += plan.groups) {
            ParallelRecvRespArea<HasSf>(
                OwnArea(localWin_, wfam, OwnerPeerLocal(peerIdx)), plan.group, plan.worker, plan.workers,
                parallelReadOwnerGM_,
                [this](GM_ADDR blockGM, uint32_t rows, uint32_t progressRow, GM_ADDR progress)
                    __attribute__((cce_aicore)) {
                        HandleOwnerRows<false, HasSf>(blockGM, rows, progress, progressRow); // 逐块发布进度
                    });
        }
    }
    if constexpr (IsReq) {
        CountLocalB1(oCoreIdx);
    }
}

// owner 区行块批处理：分块整拷入 UB → B1 同源 run 收集（SoA 攒批 + run 计数一次摊）；
// B2 同源 run 散位（计数一次摊 + 逐行 token 查表 + 批 MTE3 散位，块尾一次 MTE3_S）
template <bool IsReq, bool HasSf>
__aicore__ inline void EngramFetchTrainRailAlignedArch35::HandleOwnerRows(GM_ADDR blockGM, uint32_t rows,
                                                                          GM_ADDR readProgress, uint32_t progressRow)
{
    const uint32_t rowStride = IsReq ? winReq_.rowStride : winResp_.rowStride;
    LocalTensor<uint8_t> ub = rowBlockBuf_.Get<uint8_t>(); // O 核独用（S 核才用 rowBlock 拼块）
    const uint32_t ubBytes = static_cast<uint32_t>(stageRingStride_);
    const uint32_t chunkCap = ubBytes / rowStride;
    const uint32_t rowStrideWords = rowStride / RAIL_I32_BYTES;
    for (uint32_t beg = 0U; beg < rows;) {
        uint32_t n = (rows - beg < chunkCap) ? (rows - beg) : chunkCap;
        GlobalTensor<uint8_t> srcGm;
        srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(blockGM + static_cast<uint64_t>(beg) * rowStride));
        AscendC::DataCopyExtParams rParams{1U, n * rowStride, 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<uint8_t> rPad{false, 0, 0, 0};
        AscendC::DataCopyPad(ub, srcGm, rParams, rPad);
        SyncEv<AscendC::HardEvent::MTE2_MTE3>(); // 块数据供 MTE3 散位（B2）
        SyncEv<AscendC::HardEvent::MTE2_S>();    // S 扫描行头
        if (readProgress != nullptr) {
            // 数据 worker 逐块发布进度：行格已入 UB 即可释放 → worker 0 取 min 回写信用
            // （只在区末发布时，响应量 > 信用窗 N 会让发送方阻塞等信用 → done 永不写）
            Wr32(readProgress, static_cast<int32_t>(progressRow + beg + n));
        }
        if constexpr (IsReq) {
            LocalTensor<int32_t> words = ub.ReinterpretCast<int32_t>();
            CollectReqRowsFromUb(words, rowStrideWords, n);
        } else {
            ScatterRespRowsFromUb<HasSf>(ub, rowStride, n);
        }
        SyncEv<AscendC::HardEvent::MTE3_S>(); // 本块 MTE3（散位）落地 → UB 可复写
        beg += n;
    }
}

// LOCAL 行提前散位：B1 任务表的 LOCAL 段（sortedIndices+permOut 源）在 B1 空闲核窗口直写 fetched。
// 空闲参与集 = S 空闲核 + F 非值班核 + O 非收段核（B1 各组仅少量值班核，其余核组循环即刻返回）。
// 行切片按参与集枚举（各核独立同算）。srcArrive[me] 计数不在此——B2 入口 CountLocalB2 单写。
template <bool HasSf>
__aicore__ inline void EngramFetchTrainRailAlignedArch35::ScatterLocalEarly()
{
    const int32_t taskCnt = Rd32(segCountsGM_);
    const uint32_t fCoreCnt = fwdCoreEnd_ - sendCoreEnd_;
    const uint32_t oCoreCnt = totalBlocks_ - fwdCoreEnd_;
    const uint32_t fBusy = (topo_.supernodeCnt < fCoreCnt) ? topo_.supernodeCnt : fCoreCnt;
    const uint32_t oBusy = (topo_.ranksPerSupernode < oCoreCnt) ? topo_.ranksPerSupernode : oCoreCnt;
    const uint32_t senders = (sendCoreEnd_ < topo_.writerSlots) ? sendCoreEnd_ : topo_.writerSlots;
    // 参与判定：≥senders 且非 F/O 值班核（S 组 [senders, sendCoreEnd) 恒空闲）；生产者核排除（参与集全核一致枚举，
    // 切片不重不漏）。排除后为空时退化为含生产者（生产者早产后同样执行到此处）
    uint32_t participants = 0;
    uint32_t myIdx = 0;
    bool selfOk = false;
    for (uint32_t pass = 0; pass < 2U && participants == 0U; ++pass) {
        participants = 0;
        myIdx = 0;
        selfOk = false;
        for (uint32_t c = 0; c < totalBlocks_; ++c) {
            const bool busyF = (c >= sendCoreEnd_ && c < sendCoreEnd_ + fBusy);
            const bool busyO = (c >= fwdCoreEnd_ && c < fwdCoreEnd_ + oBusy);
            const bool ok = (c >= senders) && !busyF && !busyO && (pass == 1U || !IsProducer(c));
            if (ok) {
                if (c < aivId_) {
                    myIdx++;
                }
                if (c == aivId_) {
                    selfOk = true;
                }
                participants++;
            }
        }
    }
    if (!selfOk || participants == 0U) {
        return; // 非参与核（S/F/O 值班核）早退——防双重散位
    }
    LocalTensor<int32_t> pairs = rowBlockBuf_.Get<int32_t>();
    const uint32_t dataStride = LocalScatterRowStride();
    // 对表（entry/token 两平面）+ 行块暂存共用 rowBlockBuf_：常规 2KB 对表批量 MTE2 读入；行距超大
    // （batchRowsResp_==1 → stage ≈ 单行距）时 2KB 对表 + 1 行放不下，对表缩为 32B（4 行）、entry/token 逐行
    // 标量读 GM 填入，保证 blockMaxRows ≥ 1（否则 m 钳成 0 空转死循环）。int64 判界后再转无符号（防小 staging 回绕）
    const int64_t stageBytes = static_cast<int64_t>(stageRingStride_);
    const int64_t dataStrideI = static_cast<int64_t>(dataStride);
    constexpr int64_t pairRowBytes = static_cast<int64_t>(ENTRY_TOKEN_PLANES) * RAIL_I32_BYTES;
    constexpr uint32_t pairCapFull = LOCAL_PAIR_ROWS;
    constexpr uint32_t pairCapScalar = RAIL_ALIGN_INTS / ENTRY_TOKEN_PLANES; // 两平面合计 32B
    const bool fullPairs = pairRowBytes * static_cast<int64_t>(pairCapFull) + dataStrideI <= stageBytes;
    const uint32_t pairCap = fullPairs ? pairCapFull : pairCapScalar;
    const uint32_t blockOffBytes = static_cast<uint32_t>(pairRowBytes * static_cast<int64_t>(pairCap));
    ascendc_assert(stageBytes > static_cast<int64_t>(blockOffBytes) && dataStride > 0U,
                   "rail fwd local block stage too small: bytes=%lld stride=%u", stageBytes, dataStride);
    const uint32_t blockMaxRows =
        static_cast<uint32_t>((stageBytes - static_cast<int64_t>(blockOffBytes)) / dataStrideI);
    ascendc_assert(blockMaxRows > 0U, "rail fwd local block cannot stage one row: bytes=%lld stride=%u", stageBytes,
                   dataStride);
    for (int32_t taskIdx = 0; taskIdx < taskCnt; ++taskIdx) {
        GM_ADDR taskG = taskTableGM_ + static_cast<uint64_t>(taskIdx) * RAIL_TASK_ENT_BYTES;
        if (Rd32(taskG) != BUCKET_LOCAL) {
            continue;
        }
        const int64_t startRow = Rd32(taskG + RAIL_TASK_START_OFF);
        const int64_t cnt = Rd32(taskG + RAIL_TASK_LEN_OFF);
        const int64_t per = (cnt + participants - 1) / participants;
        const int64_t c0 = static_cast<int64_t>(myIdx) * per;
        const int64_t c1 = (c0 + per > cnt) ? cnt : c0 + per;
        if (c0 >= c1) {
            continue;
        }
        for (int64_t done = c0; done < c1;) {
            uint32_t m = static_cast<uint32_t>(c1 - done);
            if (m > pairCap) {
                m = pairCap;
            }
            if (m > blockMaxRows) {
                m = blockMaxRows;
            }
            GlobalTensor<int32_t> entGm;
            entGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
                sortedIndicesGM_ + static_cast<uint64_t>(startRow + done) * RAIL_I32_BYTES));
            AscendC::DataCopyExtParams entParams{1U, m * RAIL_I32_BYTES, 0U, 0U, 0U};
            AscendC::DataCopyPadExtParams<int32_t> entPad{false, 0, 0, 0};
            GlobalTensor<int32_t> tokenGm;
            tokenGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
                permOutGM_ + static_cast<uint64_t>(startRow + done) * RAIL_I32_BYTES));
            if (fullPairs) {
                AscendC::DataCopyPad(pairs, entGm, entParams, entPad);
                AscendC::DataCopyPad(pairs[static_cast<int32_t>(pairCap)], tokenGm, entParams, entPad);
                SyncEv<AscendC::HardEvent::MTE2_S>();
            } else {
                // 回退：无对表 MTE2（无需同步），entry/token 逐行标量读 GM 写入 32B 对表
                for (uint32_t row = 0U; row < m; ++row) {
                    const uint64_t src =
                        static_cast<uint64_t>(startRow + done + static_cast<int64_t>(row)) * RAIL_I32_BYTES;
                    pairs.SetValue(static_cast<int32_t>(row), Rd32(sortedIndicesGM_ + src));
                    pairs.SetValue(static_cast<int32_t>(pairCap + row), Rd32(permOutGM_ + src));
                }
            }
            ScatterLocalRespRowsBatched<HasSf>(pairs, pairCap, m, blockOffBytes, dataStride);
            SyncEv<AscendC::HardEvent::MTE3_MTE2>();
            done += m;
        }
    }
}

// B2 本地计数：散位已前移 B1 窗口（ScatterLocalEarly），此处仅补 srcArrive[me]（C2 对账）
__aicore__ inline void EngramFetchTrainRailAlignedArch35::CountLocalB2()
{
    if (aivId_ != 0U) {
        return;
    }
    const int32_t taskCnt = Rd32(segCountsGM_);
    GM_ADDR cntAddr = srcArriveGM_ + static_cast<uint64_t>(myGlobalRank_) * RAIL_I32_BYTES;
    for (int32_t taskIdx = 0; taskIdx < taskCnt; ++taskIdx) {
        GM_ADDR taskG = taskTableGM_ + static_cast<uint64_t>(taskIdx) * RAIL_TASK_ENT_BYTES;
        if (Rd32(taskG) != BUCKET_LOCAL) {
            continue;
        }
        Wr32(cntAddr, Rd32(cntAddr) + Rd32(taskG + RAIL_TASK_LEN_OFF));
    }
}

// B1 本地桶计数：dst==me 的任务行由 ScatterLocalEarly 直写 fetched，此处仅 O 组 0 号核把各任务行数
// 一次摊到 srcArrive[me]（单写者不变量保持；C2 对账输入）
__aicore__ inline void EngramFetchTrainRailAlignedArch35::CountLocalB1(uint32_t oCoreIdx)
{
    if (oCoreIdx != 0U) {
        return;
    }
    const int32_t taskCnt = Rd32(segCountsGM_);
    GM_ADDR cntAddr = srcArriveGM_ + static_cast<uint64_t>(myGlobalRank_) * RAIL_I32_BYTES;
    for (int32_t taskIdx = 0; taskIdx < taskCnt; ++taskIdx) {
        GM_ADDR taskG = taskTableGM_ + static_cast<uint64_t>(taskIdx) * RAIL_TASK_ENT_BYTES;
        if (Rd32(taskG) != BUCKET_LOCAL) {
            continue;
        }
        Wr32(cntAddr, Rd32(cntAddr) + Rd32(taskG + RAIL_TASK_LEN_OFF));
    }
}

__aicore__ inline void EngramFetchTrainRailAlignedArch35::SumRespCounts()
{
    int64_t world = static_cast<int64_t>(topo_.world);
    int64_t per = (world + totalBlocks_ - 1) / totalBlocks_;
    int64_t r0 = static_cast<int64_t>(aivId_) * per;
    int64_t r1 = (r0 + per > world) ? world : r0 + per;
    int32_t segSum = 0;
    for (int64_t r = r0; r < r1; ++r) {
        segSum += Rd32(srcArriveGM_ + r * RAIL_I32_BYTES);
    }
    Wr32(segCountGM_ + aivId_ * RAIL_I32_BYTES, segSum);
}

// 阶段 A：排序 → 通信缓冲重建 → 桶分类 → B1 任务表 → sdispls（同步点次序不变）
__aicore__ inline void EngramFetchTrainRailAlignedArch35::RunPhaseA()
{
    SortInputIndicesRail();
    InitPipeAndBuffers(); // 排序后重建常驻通信缓冲
    AscendC::SyncAll<true>();
    BucketClassify();
    AscendC::SyncAll<true>();
    MergeSegmentsBySGroup(true); // S0 合并 → B1 任务表 + send_counts 累加
    AscendC::SyncAll<true>();
    BuildSendPrefix(); // sdispls（含内部两遍 SyncAll）
    AscendC::SyncAll<true>();
}

// 三组（S/F/O）按 aivId_ 分派——常驻消费组是死锁硬要求
template <bool IsReq, bool HasSf>
__aicore__ inline void EngramFetchTrainRailAlignedArch35::DispatchLoops()
{
    // 生产池启用判定（先行——生产者/发送方同式，B1/B2 各自表）：有非发送核且 rail 总块数 ≤ 池。
    // 发送核 = S 组内有目的的核 [0, min(sendCoreEnd_, dests))；生产者全局限号静态分派。
    const uint32_t senders = (sendCoreEnd_ < topo_.writerSlots) ? sendCoreEnd_ : topo_.writerSlots;
    uint32_t producerCnt = (totalBlocks_ > senders) ? (totalBlocks_ - senders) : 0U;
    if (producerCnt > PRODUCER_CAP) { // 限容：其余核即刻进组循环
        producerCnt = PRODUCER_CAP;
    }
    const uint32_t blockRows = IsReq ? batchRowsReq_ : batchRowsResp_;
    int64_t railBlockTotal = 0;
    const int32_t taskCnt = Rd32(segCountsGM_);
    for (int32_t t = 0; t < taskCnt; ++t) {
        GM_ADDR taskG = taskTableGM_ + static_cast<uint64_t>(t) * RAIL_TASK_ENT_BYTES;
        if (Rd32(taskG) != BUCKET_RAIL) {
            continue;
        }
        const int64_t cnt = Rd32(taskG + RAIL_TASK_LEN_OFF);
        railBlockTotal += (cnt + static_cast<int64_t>(blockRows) - 1) / static_cast<int64_t>(blockRows);
    }
    const bool usePool = (producerCnt > 0U) && (railBlockTotal <= static_cast<int64_t>(railPoolBlocks_));
    if constexpr (IsReq) {
        useRailPoolReq_ = usePool;
    } else {
        useRailPool_ = usePool;
    }
    // rail 生产前置：非发送核先为生产池拼块（B1 头块 / B2 数据块），再进主循环；
    // useStreamPool_ 时由流式生产者分支接管（req 头块由生产者集同覆盖；B2 全走 cat 池）
    if (!useStreamPool_ && static_cast<uint32_t>(aivId_) >= senders && usePool &&
        static_cast<uint32_t>(aivId_) - senders < producerCnt) {
        RunRailProducers<IsReq, HasSf>(aivId_ - senders, producerCnt);
    }
    // ── 流式生产前置：B1 窗口 early（收集水位驱动）/ B2 入口 late（补齐+fin/done）──
    // 生产者核的组循环仍必须执行（F 核 PublishRelayEof 是 B1 S 完结判定的输入）
    if (IsProducer(aivId_)) {
        if constexpr (IsReq) {
            if (useRailPoolReq_) {
                RunRailProducers<IsReq, HasSf>(ProducerIdxOf(aivId_), producerCnt_); // req 头块（生产者集同覆盖）
            }
            if (aivId_ >= sendCoreEnd_) {
                // F 组生产者核的 B1 中继 EOF 前置发布：其 B1 中继本无流（fCoreIdx ≥ snCnt 不轮询
                // rail 区），但 S 发送核完结判定依赖全体 F 核 eof——若延到早产后会形成跨 rank
                // \"O 收集 ← 对端 S ← 对端 F 生产者 eof ← 对端 O 收集\" 环（60s 死锁）
                PublishRelayEof(tpipe_, creditBuf_, relayEofGM_, 0, topo_.ranksPerSupernode, aivId_ - sendCoreEnd_,
                                topo_.ranksPerSupernode);
            }
            Wr32(CollDoneOf(aivId_),
                 1); // 本核无收集段——先行通告收集终
            RunStreamProducers<HasSf>(ProducerIdxOf(aivId_), true);
        } else {
            RunStreamProducers<HasSf>(ProducerIdxOf(aivId_), false);
        }
    }
    if constexpr (!IsReq) {
        CountLocalB2(); // 本地散位已前移 B1 窗口——B2 仅补 srcArrive[me] 计数（C2 对账）
    }
    if (useStreamPool_ && !IsReq && aivId_ < sendCoreEnd_) {
        SendLoopStream<HasSf>(true); // S 核 B2：cat 池排空（resume——续 B1 早排空流状态）
    } else if (aivId_ < sendCoreEnd_) {
        SendLoopS<IsReq, HasSf>();
    } else if (aivId_ < fwdCoreEnd_) {
        FwdLoopF<IsReq, HasSf>();
    } else {
        OwnerLoopO<IsReq, HasSf>();
    }
    if constexpr (IsReq) {
        // S 核 B1 早排空窗口：B1 协议完结即提前 WJE 池块（wire 藏进生产者追赶窗；
        // 生产者核 myDests=0 空转返回）
        if (useStreamPool_ && aivId_ < sendCoreEnd_) {
            DrainEarlyWindow<HasSf>();
        }
        if (useStreamPool_ && !IsProducer(aivId_)) {
            // B1 收集终通告（组循环退出即本核收集面定——early 生产者据此返回；生产者已在分支前置；
            // 任务表回退模式无读者，不写）
            Wr32(CollDoneOf(aivId_), 1);
        }
        // B1 空闲核窗口：LOCAL 行直散 fetched（源=sortedIndices+perm，B1 任务表即得）
        ScatterLocalEarly<HasSf>();
    }
}

// B1 收尾：recv_counts / fill 归零（分片）/ rdispls / 收集散射 / 交叉校验
__aicore__ inline void EngramFetchTrainRailAlignedArch35::RunRecvFinalize()
{
    WriteRecvCounts(); // recv_counts[r] = srcArrive[r]
    AscendC::SyncAll<true>();
    {
        // 归零 → fill[]（分片）
        int64_t world = static_cast<int64_t>(topo_.world);
        int64_t per = (world + totalBlocks_ - 1) / totalBlocks_;
        int64_t s0 = static_cast<int64_t>(aivId_) * per;
        int64_t s1 = (s0 + per > world) ? world : s0 + per;
        ClearGmRange(srcArriveGM_, s0, s1);
    }
    AscendC::SyncAll<true>();
    BuildRecvPrefixFinal(); // rdispls + [world]=Σ（含热度上限守卫）
    AscendC::SyncAll<true>();
    StableScatterCollect(); // 收集数组稳定散射 → recv_local_entry(+srcSorted)
    AscendC::SyncAll<true>();
    CrossCheckFillAndClear(); // fill==recv_counts 交叉校验；srcArrive 再清（B2 count）
    AscendC::SyncAll<true>();
}

// B2 准备：非零源条带 → B2 任务表 → 暂存三表重清（环必空——B1 全收齐）
__aicore__ inline void EngramFetchTrainRailAlignedArch35::PrepareRespFamily()
{
    BuildRespStrips(); // 非零源条带（world 切片）
    AscendC::SyncAll<true>();
    MergeSegmentsBySGroup(false); // S0 合并 → B2 任务表
    AscendC::SyncAll<true>();
    ClearRelayTables(); // 暂存三表重清（B2 复用；环必空——B1 全收齐）
    AscendC::SyncAll<true>();
}

// 核 0：Σ响应计数 == numTokens == Σsend_counts（断言 2）+ num_recv 落盘
__aicore__ inline void EngramFetchTrainRailAlignedArch35::WriteCrossCheckTotals()
{
    int64_t total = 0;
    for (uint32_t c = 0; c < totalBlocks_; ++c) {
        total += Rd32(segCountGM_ + c * RAIL_I32_BYTES);
    }
    int32_t tSum = Rd32(sendPrefixGM_ + static_cast<int64_t>(topo_.world) * RAIL_I32_BYTES);
    // 断言 2：请求方 Σ每源响应计数 == numTokens == Σsend_counts
    ascendc_assert(total == tSum && total == numTokens_,
                   "rail fwd cross-check failed: total=%lld T-sum=%d numTokens=%lld", total, tSum, numTokens_);
    // num_recv = Σ recv_counts（owner 侧实收总数 = 反向记账的期望接收总量）
    int32_t numRecv = Rd32(recvPrefixGM_ + static_cast<int64_t>(topo_.world) * RAIL_I32_BYTES);
    Wr32(numRecvOutGM_, numRecv);
}

// 收尾：Σ响应计数（分片求和）+ 核 0 交叉校验
__aicore__ inline void EngramFetchTrainRailAlignedArch35::RunFinalCrossCheck()
{
    SumRespCounts();
    AscendC::SyncAll<true>();
    if (aivId_ == 0) {
        WriteCrossCheckTotals();
    }
    AscendC::SyncAll<true>();
}

template <bool HasSf>
__aicore__ inline void EngramFetchTrainRailAlignedArch35::Process()
{
    if (g_coreType != AscendC::AIV) {
        return;
    }
    // numTokens_ 为 0 的空 rank 必须继续参与 ClearRecvAreas 与 barrier 通告协议（数据面走 0 行路径）
    if (numEntriesPerRank_ == 0) {
        return;
    }
    InitCoreGroups(totalBlocks_, sendCoreEnd_, fwdCoreEnd_);
    // 流式生产启用判定：池几何未被预算钳制 + 生产者集有效 + 运行时三组与 tiling 落表一致
    // （组数不一致时 ProducerCandidate 枚举与 tiling 侧 P/池宽错位——必须回退任务表路径）
    useStreamPool_ = poolUnclamped_ && producerCnt_ > 0U && catCnt_ > 0U && tiling_ != nullptr &&
                     totalBlocks_ == tiling_->aivNum && sendCoreEnd_ == tiling_->sendCoreCnt &&
                     fwdCoreEnd_ == sendCoreEnd_ + tiling_->fwdCoreCnt;
    collectCursor_ = 0;
    uint32_t epoch = static_cast<uint32_t>(
        Rd32(localWin_ + static_cast<uint64_t>(topo_.writerSlots) * STATE_OFFSET)); // = done(上轮) = 2c
    CheckWinHeadInvariant(epoch); // 窗头入参一致性（违例即 trap）
    WaitWriterSlots(topo_, me_, aivId_, totalBlocks_, localWin_, epoch,
                    1); // 轮①：等全部写者上轮收尾（首次调用 epoch=0 直通）
    ClearRecvAreas();   // 2W 收件区头 + srcArrive + relay 三表清零（分片）
    AscendC::SyncAll<true>();
    WriteWriterSlots(tpipe_, creditBuf_, hcomm_, topo_, me_, reinterpret_cast<GM_ADDR>(ctxHead_), aivId_, sendCoreEnd_,
                     counterScratchGM_,
                     epoch + EPOCH_CLR_BIAS); // 轮②：通告"已清可写"（clr(c)=2c+1），写者收到才许写我

    RunPhaseA(); // 排序 + 分类 + B1 任务表 + sdispls
    // 发送门：写者们本轮"已清可写"全部就位
    WaitWriterSlots(topo_, me_, aivId_, totalBlocks_, localWin_, epoch + EPOCH_CLR_BIAS, WRITER_ROUND_SEND_GATE);

    DispatchLoops<true, HasSf>(); // B1：三组（S/F/O）并发
    AscendC::SyncAll<true>();

    RunRecvFinalize();   // recv_counts / rdispls / 收集散射 / 交叉校验
    PrepareRespFamily(); // B2 条带 + 任务表 + 暂存三表重清

    DispatchLoops<false, HasSf>(); // B2：三组（S/F/O）并发
    AscendC::SyncAll<true>();

    RunFinalCrossCheck(); // Σ 响应计数交叉校验（断言 2）+ num_recv 落盘
    BarrierWriteCallDone(epoch + EPOCH_DONE_BIAS);
}

} // namespace Mc2Kernel

#endif // ENABLE_ENGRAM_FETCH_KERNEL

#endif // ENGRAM_FETCH_TRAIN_RAILALIGNED_ARCH35_H
