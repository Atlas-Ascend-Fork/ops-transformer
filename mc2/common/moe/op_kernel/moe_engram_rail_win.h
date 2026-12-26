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
 * \file engram_rail_win.h
 * \brief 分轨（rail-aligned）WIN 区布局、收件区寻址与行收发原语，自含不依赖老通信头。
 *        WIN = 窗头 | rail 区 | owner 区；收件区 M = 96B 三计数头 + N 个行格（步长 P，环形复用）。
 *        窗头 = (W+1)×32B（W 个 barrier 写者槽 + 1 个 epoch 槽）；零映射表，格号算术直出。
 *        文件末尾附分轨 kernel 正反向共用函数（GM 标量读写、槽位换算、barrier 两轮协议、条带/任务表、relay EOF），
 *        收敛 train/grad 逐字相同的实现，状态由调用方显式传入。
 */

#ifndef ENGRAM_RAIL_WIN_H
#define ENGRAM_RAIL_WIN_H

#include "./moe_engram_rail_route.h"
#if ASC_DEVKIT_MAJOR >= 9
#include "basic_api/kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "adv_api/hccl/hccl.h"

namespace Mc2Kernel {

constexpr uint64_t WIN_TIMEOUT_US = 60ULL * 1000ULL * 1000ULL;
// AI Core 系统计数器每微秒的周期数（GetSystemCycle 为周期计数；1 GHz → 1000 周期/µs）。
// 所有超时（WIN_TIMEOUT_US 等）都经由 WinNowUs 依赖该平台常数。
constexpr uint64_t CYCLES_PER_US = 1000ULL;
// 乒乓双缓冲个数（WinLocalCopy / WinFlushPendingTile / WinStridedRowsCopy 共用）
constexpr uint32_t PING_PONG_BUFS = 2U;
// RecvLoop 空转退避：连续无进展轮数超阈值后插入短暂让出，降低 F/O 多核忙轮询对 GM 带宽的挤占
// （写方 S 核的远程写落地因此更快）。以下退避/自旋参数为实测调参值，
// 改动需按 docs/engram_fetch_rail_phase_profile.md 重新 profile
constexpr uint32_t WIN_RECV_BACKOFF_ROUNDS = 64U;
constexpr uint32_t WIN_RECV_BACKOFF_SPIN = 32U;
// sflow 每目的 8 段（段长 myDests、段基址 = 段号 × myDests）+ 尾部每目的 ranksPerSupernode 个
// 「轨道子段已发行数」游标：
// 0=已发计数 1=已读计数 2=任务号(-1 表示无任务) 3=ownOff（train 侧用） 4=已发射行数 5=完结标记
// 6=relay 在途字节（惰性 fence 跨轮累计） 7=轨道子段轮转游标
constexpr uint32_t SFLOW_SEG_FLOW_W = 0U;
constexpr uint32_t SFLOW_SEG_FLOW_R = 1U;
constexpr uint32_t SFLOW_SEG_TASK_IDX = 2U;
constexpr uint32_t SFLOW_SEG_OWN_OFF = 3U; // 正向（train）发送流复用本段号表，反向不用
constexpr uint32_t SFLOW_SEG_OWN_SENT = 4U;
constexpr uint32_t SFLOW_SEG_FIN = 5U;
constexpr uint32_t SFLOW_SEG_PEND_BYTES = 6U; // 已发未 fence 的 relay 字节（惰性 Drain 跨轮累计）
constexpr uint32_t SFLOW_SEG_RR = 7U;         // 轨道目的子段轮转游标（下一个起始子段）

// 每核进度码（写入 segCountGM_[aivId]，超时断言据此定位卡在哪个阶段）
constexpr int32_t DFX_PROGRESS_S_BEGIN = 10;     // S 组发送循环开始
constexpr int32_t DFX_PROGRESS_S_IDLE = 20;      // S 组整圈无进展（idle 轮）
constexpr int32_t DFX_PROGRESS_S_DONE = 29;      // S 组全部完结
constexpr int32_t DFX_PROGRESS_F_BEGIN = 60;     // F 组 rail 相开始
constexpr int32_t DFX_PROGRESS_F_RAIL_DONE = 61; // F 组 rail 相完成
constexpr int32_t DFX_PROGRESS_O_BEGIN = 70;     // O 组 owner 收件区轮转开始

__aicore__ inline uint64_t WinNowUs()
{
    return static_cast<uint64_t>(GetSystemCycle()) / CYCLES_PER_US; // 周期 → µs
}

template <HardEvent event>
__aicore__ inline void EngramWinSyncFunc(TPipe& pipe)
{
    int32_t eventID = static_cast<int32_t>(pipe.FetchEventID(event));
    SetFlag<event>(eventID);
    WaitFlag<event>(eventID);
}

struct WinLayout {
    uint32_t rowStride; // P = align32(32 + hiddenBytes)，行 = 32B 行头 + 数据
    uint64_t areaSize;  // M = 96 + N×P（单个收件区，三计数头）
    uint32_t numRows;   // N：在途上限（行/来源，commBufferSize 分满反解，非 2 的幂）
    RailTopo topo;      // 运行期拓扑（ranksPerSupernode 感知 + 超节点数/轨道数推导）
    uint64_t winHead;   // = (W + 1) × 32（W 个 barrier 写者槽 + 1 个 epoch 槽）
    uint64_t railBase;  // rail 区基址 = winHead（轨道写者，按源超节点号 sn' 直排）
    uint64_t ownBase;   // owner 区基址
};

/// @brief 推导 WIN 布局：行距/收件区尺寸/窗头/rail|owner 两区基址
__aicore__ inline WinLayout DeriveWinLayout(const RailTopo& topo, int64_t hiddenBytes, uint32_t numRows)
{
    WinLayout winLayout;
    winLayout.topo = topo;
    const int64_t rowStrideI64 = (hiddenBytes + ROW_HEAD_BYTES + UB_ALIGN - 1) / UB_ALIGN * UB_ALIGN;
    winLayout.rowStride = static_cast<uint32_t>(rowStrideI64);
    ascendc_assert(static_cast<int64_t>(winLayout.rowStride) == rowStrideI64,
                   "rail win rowStride overflow: P=%lld (hiddenBytes=%lld)", rowStrideI64, hiddenBytes);
    winLayout.numRows = numRows;
    winLayout.areaSize = RECV_AREA_HEAD + static_cast<uint64_t>(numRows) * winLayout.rowStride;
    winLayout.winHead = static_cast<uint64_t>(topo.writerSlots + EPOCH_SLOT_TAIL) * STATE_OFFSET;
    winLayout.railBase = winLayout.winHead;
    winLayout.ownBase = winLayout.railBase + static_cast<uint64_t>(topo.supernodeCnt) * winLayout.areaSize;
    return winLayout;
}

/// @brief 取本卡 rail 收件区地址：按源超节点号 sn' 直排（本超节点一格空置）
__aicore__ inline GM_ADDR RailArea(GM_ADDR win, const WinLayout& winLayout, uint32_t srcSupernode)
{
    return win + winLayout.railBase + static_cast<uint64_t>(srcSupernode) * winLayout.areaSize;
}
/// @brief 取本卡 owner 收件区地址：按写者本地号 L 直排（自己一格空置）
__aicore__ inline GM_ADDR OwnArea(GM_ADDR win, const WinLayout& winLayout, uint32_t writerLocal)
{
    return win + winLayout.ownBase + static_cast<uint64_t>(writerLocal) * winLayout.areaSize;
}
/// @brief 取收件区内第 t 个行格地址（t = 计数 mod N，环形复用）
__aicore__ inline GM_ADDR RowSlot(GM_ADDR area, const WinLayout& winLayout, uint32_t t)
{
    return area + RECV_AREA_HEAD + static_cast<uint64_t>(t) * winLayout.rowStride;
}

// ══════════════════ 三计数读写 ══════════════════
__aicore__ inline int32_t ReadCnt(GM_ADDR area, uint32_t off)
{
    return ReadGmBypassDCache(reinterpret_cast<__gm__ int32_t*>(area + off));
}

/// @brief 判定收件区是否完结
__aicore__ inline bool AreaFinished(GM_ADDR area, int32_t received)
{
    int32_t done = ReadCnt(area, CNT_DONE_OFF);
    return done != 0 && received == done - 1;
}

/// @brief 回写本卡收件区 read 计数（发送方远程读它当信用）：UB 填值 → GM 直写 32B。
///        读池模式下组内多个消费核都会调用本函数写同一计数槽（无锁、无核间屏障），故以 AtomicMax 落盘：
///        计数只增不减，某核较旧的 min 快照后到也不会把已发布的更大信用拉低；普通写回退会让发送端信用
///        永久低于真实已消费前缀，窗满后卡死。对端远程读看到的是写入前或写入后的完整值，不会撕裂。
__aicore__ inline void WriteLocalReadCnt(GM_ADDR area, uint32_t value, TPipe& pipe, LocalTensor<int32_t> statusUb)
{
    statusUb.SetValue(0, static_cast<int32_t>(value));
    EngramWinSyncFunc<HardEvent::S_MTE3>(pipe);
    GlobalTensor<int32_t> cntGM;
    cntGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(area + CNT_READ_OFF));
    DataCopyParams params = {1U, static_cast<uint16_t>(UB_ALIGN), 0U, 0U};
    SetAtomicMax<int32_t>();
    DataCopyPad(cntGM, statusUb, params);
    SetAtomicNone();
    EngramWinSyncFunc<HardEvent::MTE3_S>(pipe);
}

// 行发送器：管理与单一目的的行流状态；信用窗口约束在途 = writeCnt − remoteReadCnt ≤ N
class RowSender {
public:
    __aicore__ inline RowSender() = default;

    // scratch：本核独占 32B 信用读落地格；initWriteCnt/initRemoteRead：流状态由调用方持久
    // 保存、每批装载/读回（每目的一条流，轮转装载复用）
    __aicore__ inline void Init(Hcomm<COMM_PROTOCOL_UBC_CTP>& comm, GM_ADDR scratch, TPipe* pipe,
                                LocalTensor<int32_t> statusUb, const WinLayout& winLayout, uint32_t aivId,
                                uint32_t rankId, uint32_t initWriteCnt = 0, int32_t initRemoteRead = 0)
    {
        comm_ = &comm;
        scratch_ = scratch;
        pipe_ = pipe;
        statusUb_ = statusUb;
        w_ = winLayout;
        aivId_ = aivId;
        rankId_ = rankId;
        writeCnt_ = initWriteCnt;
        remoteReadCnt_ = initRemoteRead;
        creditInFlight_ = false;
    }

    // 持久信用装载：scratch 为每目的独占格时，在途信用读可跨目的/跨轮存活——调用方持久保存
    // creditInFlight，轮转装载不再丢弃在途读（initInFlight=true 时上次 ReadNbi 落地格仍然有效）。
    __aicore__ inline void InitPersist(Hcomm<COMM_PROTOCOL_UBC_CTP>& comm, GM_ADDR scratch, TPipe* pipe,
                                       LocalTensor<int32_t> statusUb, const WinLayout& winLayout, uint32_t aivId,
                                       uint32_t rankId, uint32_t initWriteCnt, int32_t initRemoteRead,
                                       bool initInFlight)
    {
        Init(comm, scratch, pipe, statusUb, winLayout, aivId, rankId, initWriteCnt, initRemoteRead);
        creditInFlight_ = initInFlight;
    }

    // 多目的轮转的非阻塞信用 API：单一目的信用满不停摆
    // 信用是否够本批（在途 = writeCnt_ − remoteReadCnt_ 须 ≤ N）
    __aicore__ inline bool HasCredit(uint32_t rows) const
    {
        return writeCnt_ + rows - static_cast<uint32_t>(remoteReadCnt_) <= w_.numRows;
    }
    // 异步发起信用读（在途则跳过；非阻塞——S 核用它后继续轮转其它目的）
    __aicore__ inline void AskCredit(uint64_t handle, GM_ADDR remoteArea)
    {
        PrefetchCredit(handle, remoteArea);
    }
    // 自旋等信用读落地并刷新（仅在整圈无进展时调用——此时唯一推进手段就是对端 read）
    __aicore__ inline void WaitCredit(uint64_t handle, GM_ADDR remoteArea)
    {
        PrefetchCredit(handle, remoteArea);
        remoteReadCnt_ = CompleteCredit();
    }
    // 收编在途信用读（目的切换前必须调用，防两目的交错写同一 scratch 格致信用值错配）
    __aicore__ inline int32_t SyncCredit()
    {
        if (creditInFlight_) {
            remoteReadCnt_ = CompleteCredit();
        }
        return remoteReadCnt_;
    }
    // 非阻塞收编（持久信用）：在途读已落地则取走新值并返回 true；未落地返回
    // false（不等待）。配 InitPersist 使用——scratch 为每目的独占格，未落地的读可留到
    // 下一轮再收，调用方期间轮转其它目的（信用 RTT 与其它目的的处理重叠）。
    __aicore__ inline bool TrySyncCredit()
    {
        if (!creditInFlight_) {
            return true; // 无在途：remoteReadCnt_ 即最新
        }
        GlobalTensor<int32_t> scratchGM;
        scratchGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(scratch_));
        DataCopyExtParams cpParams{1U, UB_ALIGN, 0U, 0U, 0U};
        DataCopyPadExtParams<int32_t> cpPad{false, 0, 0, 0};
        DataCopyPad(statusUb_, scratchGM, cpParams, cpPad);
        EngramWinSyncFunc<HardEvent::MTE2_S>(*pipe_);
        int32_t value = statusUb_.GetValue(0);
        if (value == CREDIT_SENTINEL) {
            return false; // 仍在途——留给下一轮
        }
        if (value == CREDIT_CNT_GARBAGE) {
            TrapCreditStuck(true); // 落地但为垃圾值——与 CompleteCredit 同口径取证
        }
        creditInFlight_ = false;
        remoteReadCnt_ = value;
        return true;
    }
    // 在途标记（调用方持久化保存，配合 InitPersist 装载）
    __aicore__ inline bool CreditInFlight() const
    {
        return creditInFlight_;
    }
    // 等本通道全部在途写落地（WriteNbi 非阻塞，源 GM 被取走前不得复写）
    __aicore__ inline void DrainChannel(uint64_t handle)
    {
        Drain(handle);
    }

    // 写一批行（blockGM = 逐行 32B 头 + 数据）：环形行格跨尾拆两段，write 计数随末段
    // WriteWithNotifyNbi 更新；信用满则先远程读对端 read 计数等信用
    __aicore__ inline void SendBatch(uint64_t handle, GM_ADDR remoteArea, GM_ADDR blockGM, uint32_t rows)
    {
        while (writeCnt_ + rows - static_cast<uint32_t>(remoteReadCnt_) > w_.numRows) {
            PrefetchCredit(handle, remoteArea);
            remoteReadCnt_ = CompleteCredit(); // 自旋等 scratch 非 sentinel（60s 超时）
        }
        uint32_t t0 = writeCnt_ % w_.numRows;
        uint32_t fit = w_.numRows - t0;
        if (rows <= fit) {
            WriteWithNotify(handle, RowSlot(remoteArea, w_, t0), blockGM, static_cast<uint64_t>(rows) * w_.rowStride,
                            remoteArea + CNT_WRITE_OFF, writeCnt_ + rows);
        } else {
            WriteNbi(handle, RowSlot(remoteArea, w_, t0), blockGM, static_cast<uint64_t>(fit) * w_.rowStride);
            WriteWithNotify(handle, RowSlot(remoteArea, w_, 0), blockGM + static_cast<uint64_t>(fit) * w_.rowStride,
                            static_cast<uint64_t>(rows - fit) * w_.rowStride, remoteArea + CNT_WRITE_OFF,
                            writeCnt_ + rows);
        }
        writeCnt_ += rows;
    }

    __aicore__ inline void Finish(uint64_t handle, GM_ADDR remoteArea)
    {
        if (creditInFlight_) {
            (void)CompleteCredit();
        }
        Drain(handle);
        WriteCounter32(handle, remoteArea + CNT_DONE_OFF, static_cast<int32_t>(writeCnt_ + 1U));
        Drain(handle);
    }

    // 信用窗行数（收件环容量）：单批行数超过它则信用条件永假，调用方须按它钳制批大小
    __aicore__ inline uint32_t NumRows() const
    {
        return w_.numRows;
    }
    __aicore__ inline uint32_t WriteCnt() const
    {
        return writeCnt_;
    }
    __aicore__ inline int32_t RemoteReadCnt() const
    {
        return remoteReadCnt_;
    }

private:
    // 非阻塞信用读：sentinel 先落 scratch → ReadNbi 覆盖为对端 read 计数
    __aicore__ inline void PrefetchCredit(uint64_t handle, GM_ADDR remoteArea)
    {
        if (creditInFlight_) {
            return;
        }
        remoteArea_ = remoteArea; // 记录最近一次信用读目标（取证补读用）
        lastHandle_ = handle;
        statusUb_.SetValue(0, CREDIT_SENTINEL); // sentinel 先落 scratch
        EngramWinSyncFunc<HardEvent::S_MTE3>(*pipe_);
        GlobalTensor<int32_t> scratchGM;
        scratchGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(scratch_));
        DataCopyParams sentinelParams = {1U, static_cast<uint16_t>(UB_ALIGN), 0U, 0U};
        DataCopyPad(scratchGM, statusUb_, sentinelParams);
        EngramWinSyncFunc<HardEvent::MTE3_S>(*pipe_);

        GM_ADDR remoteCounterAddr = remoteArea + CNT_READ_OFF;
        int32_t ret = comm_->ReadNbi(handle, scratch_, remoteCounterAddr, sizeof(int32_t));
        ascendc_assert(ret == 0, "ReadNbi(credit) failed, ret=%d, rankId=%u, aivId=%u", ret, rankId_, aivId_);
        creditInFlight_ = true;
    }

    __aicore__ inline int32_t CompleteCredit()
    {
        GlobalTensor<int32_t> scratchGM;
        scratchGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(scratch_));
        int32_t value = CREDIT_SENTINEL;
        uint64_t t0 = WinNowUs();
        while (value == CREDIT_SENTINEL) {
            DataCopyExtParams cpParams{1U, UB_ALIGN, 0U, 0U, 0U};
            DataCopyPadExtParams<int32_t> cpPad{false, 0, 0, 0};
            DataCopyPad(statusUb_, scratchGM, cpParams, cpPad);
            EngramWinSyncFunc<HardEvent::MTE2_S>(*pipe_);
            value = statusUb_.GetValue(0);
            // 读已落地但值 == 0xFFFFFFFF：对端该收件区 read 计数是"从未清零/回写"的
            // 垃圾（对端挂死在两轮门未清区，或窗被集合 scratch 污染）
            if (value == CREDIT_CNT_GARBAGE) {
                TrapCreditStuck(true);
            }
            if (WinNowUs() - t0 > WIN_TIMEOUT_US) {
                TrapCreditStuck(false);
            }
        }
        creditInFlight_ = false;
        return value;
    }

    // 信用读卡死取证：补读对端 write/done 计数 + 各组进度码，一次 trap 打全
    __aicore__ inline void TrapCreditStuck(bool garbage)
    {
        int32_t peerWrite = ReadPeerCntForDump(CNT_WRITE_OFF);
        int32_t peerDone = ReadPeerCntForDump(CNT_DONE_OFF);
        if (garbage) {
            ascendc_assert(false,
                           "credit read GARBAGE: peer readCnt==-1 (stale area head): rankId=%u, aivId=%u, "
                           "writeCnt=%u, remoteRead=%d, peerWrite=%d, peerDone=%d",
                           rankId_, aivId_, writeCnt_, remoteReadCnt_, peerWrite, peerDone);
        }
        ascendc_assert(false,
                       "credit read TIMEOUT: read never landed (scratch==sentinel): rankId=%u, aivId=%u, "
                       "writeCnt=%u, remoteRead=%d, peerWrite=%d, peerDone=%d",
                       rankId_, aivId_, writeCnt_, remoteReadCnt_, peerWrite, peerDone);
    }

    // 补读对端另一计数（write/done）：sentinel 占位 → ReadNbi → 短自旋等值
    __aicore__ inline int32_t ReadPeerCntForDump(uint32_t off)
    {
        if (remoteArea_ == nullptr || lastHandle_ == 0U) {
            return CREDIT_SENTINEL;
        }
        statusUb_.SetValue(0, CREDIT_SENTINEL);
        EngramWinSyncFunc<HardEvent::S_MTE3>(*pipe_);
        GlobalTensor<int32_t> scratchGM;
        scratchGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(scratch_));
        DataCopyParams params = {1U, static_cast<uint16_t>(UB_ALIGN), 0U, 0U};
        DataCopyPad(scratchGM, statusUb_, params);
        EngramWinSyncFunc<HardEvent::MTE3_S>(*pipe_);
        int32_t ret = comm_->ReadNbi(lastHandle_, scratch_, remoteArea_ + off, sizeof(int32_t));
        if (ret != 0) {
            return CREDIT_SENTINEL; // 补读失败按"未落地"口径呈现
        }
        int32_t value = CREDIT_SENTINEL;
        uint64_t spin = 0;
        while (value == CREDIT_SENTINEL) {
            DataCopyExtParams cpParams{1U, UB_ALIGN, 0U, 0U, 0U};
            DataCopyPadExtParams<int32_t> cpPad{false, 0, 0, 0};
            DataCopyPad(statusUb_, scratchGM, cpParams, cpPad);
            EngramWinSyncFunc<HardEvent::MTE2_S>(*pipe_);
            value = statusUb_.GetValue(0);
            if (++spin > DUMP_TIMEOUT_SPIN) {
                break;
            }
        }
        return value;
    }

    __aicore__ inline void WriteNbi(uint64_t handle, GM_ADDR dst, GM_ADDR src, uint64_t len)
    {
        int32_t ret = comm_->WriteNbi(handle, dst, src, len);
        ascendc_assert(ret == 0, "WriteNbi failed, ret=%d, rankId=%u, aivId=%u", ret, rankId_, aivId_);
    }

    __aicore__ inline void Drain(uint64_t handle)
    {
        int32_t ret = comm_->Drain(handle);
        ascendc_assert(ret == 0, "Drain failed, ret=%d, rankId=%u, aivId=%u", ret, rankId_, aivId_);
    }

    // 数据 + 计数 notify（失败 3 次重试）
    __aicore__ inline void WriteWithNotify(uint64_t handle, GM_ADDR dst, GM_ADDR src, uint64_t len, GM_ADDR notifyAddr,
                                           uint64_t notifyVal)
    {
        int32_t ret = comm_->WriteWithNotifyNbi(handle, dst, src, len, notifyAddr, notifyVal);
        if (ret != 0) {
            for (uint32_t i = 0; i < WRITE_RETRY_COUNT; i++) {
                ret = comm_->WriteWithNotifyNbi(handle, dst, src, len, notifyAddr, notifyVal);
                if (ret == 0) {
                    break;
                }
            }
            ascendc_assert(ret == 0, "WriteWithNotifyNbi failed after %u retries, ret=%d, rankId=%u, aivId=%u",
                           WRITE_RETRY_COUNT, ret, rankId_, aivId_);
        }
    }

    // 32B 远程计数写（done 用）：值经 scratch 暂存 → WriteNbi
    __aicore__ inline void WriteCounter32(uint64_t handle, GM_ADDR dst, int32_t value)
    {
        statusUb_.SetValue(0, value);
        EngramWinSyncFunc<HardEvent::S_MTE3>(*pipe_);
        GlobalTensor<int32_t> scratchGM;
        scratchGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(scratch_));
        DataCopyParams params = {1U, static_cast<uint16_t>(UB_ALIGN), 0U, 0U};
        DataCopyPad(scratchGM, statusUb_, params);
        EngramWinSyncFunc<HardEvent::MTE3_S>(*pipe_);
        WriteNbi(handle, dst, scratch_, UB_ALIGN);
    }

    // 哨兵 0xDEADBEEF：与对端 read 计数垃圾值 0xFFFFFFFF 区分（合法计数恒为小正值）
    static constexpr int32_t CREDIT_SENTINEL = -559038737;   // 0xDEADBEEF
    static constexpr int32_t CREDIT_CNT_GARBAGE = -1;        // 对端计数器垃圾特征值（0xFFFFFFFF）
    static constexpr uint32_t WRITE_RETRY_COUNT = 3U;        // 写计数重试次数（调参值）
    static constexpr uint64_t DUMP_TIMEOUT_SPIN = 100000ULL; // 取证补读自旋上限（调参值）

    Hcomm<COMM_PROTOCOL_UBC_CTP>* comm_{nullptr};
    GM_ADDR scratch_{0};
    TPipe* pipe_{nullptr};
    LocalTensor<int32_t> statusUb_;
    WinLayout w_{};
    uint32_t aivId_{0};
    uint32_t rankId_{0};
    uint32_t writeCnt_{0};     // 本端已发行数（累计，环形取模定位）
    int32_t remoteReadCnt_{0}; // 对端已读行数（信用）
    bool creditInFlight_{false};
    GM_ADDR remoteArea_{nullptr}; // 最近一次信用读的对端收件区（卡死取证补读用）
    uint64_t lastHandle_{0};      // 最近一次信用读的通道句柄
};

// 超时现场取证：收件区三计数 + 进度码后断言
__aicore__ inline void WinDumpRecvTimeout(GM_ADDR area, GM_ADDR dfxSeg, int32_t writeRows, uint32_t readRows)
{
    int32_t done = ReadCnt(area, CNT_DONE_OFF);
    int32_t progress = (dfxSeg != nullptr) ? ReadCnt(dfxSeg, 0U) : -1;
    ascendc_assert(false, "recv timeout: area=%llu, write=%d, read=%u, done=%d, progress=%d",
                   static_cast<uint64_t>(reinterpret_cast<uintptr_t>(area)), writeRows, readRows, done, progress);
}

constexpr uint32_t WIN_SPIN_PAUSE_ITERS = 64U; // 消费侧空转每 N 圈短暂让出一次（调参值）

// 惰性 Drain 阈值：同一通道累计在途字节达到该值才排空一次。
// 太小回到"每批一个 fence"，太大则占满 SQ、拖长尾延迟；1MB 约等于 2~16 个满批。
constexpr uint64_t LAZY_DRAIN_BYTES = 1ULL << 20;

__aicore__ inline void WinSpinPause()
{
    for (volatile int32_t d = 0; d < static_cast<int32_t>(WIN_SPIN_PAUSE_ITERS); ++d) {
    }
}

// 空转退避：每 WIN_SPIN_PAUSE_ITERS 圈短暂让出一次，连续 WIN_RECV_BACKOFF_ROUNDS 圈无进展再长退避
__aicore__ inline void WinIdleBackoff(uint32_t& idleSpin, uint32_t& idleRounds)
{
    if (++idleSpin >= WIN_SPIN_PAUSE_ITERS) {
        idleSpin = 0;
        WinSpinPause();
    }
    if (++idleRounds >= WIN_RECV_BACKOFF_ROUNDS) {
        volatile uint32_t spin = WIN_RECV_BACKOFF_SPIN;
        while (spin--) {
        }
        idleRounds = 0;
    }
}

// 可读行数：write 计数随批异步发布，末批可见性可能滞后；done 在全部数据落地后一次性发布，
// done-1 ≥ write 时直接以 done-1 为准，免去等末批 write 可见的尾延迟
__aicore__ inline int32_t WinReadableRows(GM_ADDR area, int32_t writeRows)
{
    const int32_t doneRows = ReadCnt(area, CNT_DONE_OFF);
    return (doneRows > 0 && doneRows - 1 > writeRows) ? doneRows - 1 : writeRows;
}

// 从 startRow 起消费 n 行，跨环尾拆成连续段 + 回绕段
template <typename ConsumeFn>
__aicore__ inline void WinConsumeRing(GM_ADDR area, const WinLayout& winLayout, uint32_t startRow, uint32_t n,
                                      ConsumeFn&& consume)
{
    const uint32_t head = startRow % winLayout.numRows;
    const uint32_t fit = winLayout.numRows - head;
    if (n <= fit) {
        consume(RowSlot(area, winLayout, head), n);
        return;
    }
    consume(RowSlot(area, winLayout, head), fit);
    consume(RowSlot(area, winLayout, 0), n - fit);
}

// ConsumeFn: void(GM_ADDR blockGM, uint32_t rows)，块内行连续、含 32B 头；
// progressSlot：本核进度码槽（超时取证用，可为空）
template <typename ConsumeFn>
__aicore__ inline void RecvLoop(GM_ADDR area, const WinLayout& winLayout, TPipe& pipe, LocalTensor<int32_t> statusUb,
                                ConsumeFn&& consume, GM_ADDR progressSlot = nullptr)
{
    uint32_t readRows = 0;
    uint64_t t0 = WinNowUs();
    uint32_t idleSpin = 0;
    uint32_t idleRounds = 0;
    for (;;) {
        const int32_t writeRows = WinReadableRows(area, ReadCnt(area, CNT_WRITE_OFF));
        const bool progressed = writeRows > static_cast<int32_t>(readRows);
        if (progressed) {
            const uint32_t n = static_cast<uint32_t>(writeRows) - readRows;
            WinConsumeRing(area, winLayout, readRows, n, consume);
            readRows += n;
            WriteLocalReadCnt(area, readRows, pipe, statusUb); // 消费即推进 read，对端信用随之释放
        }
        if (AreaFinished(area, static_cast<int32_t>(readRows))) {
            break;
        }
        if (progressed) {
            idleSpin = 0;
            idleRounds = 0;
            t0 = WinNowUs(); // 只对空闲计时
        } else {
            WinIdleBackoff(idleSpin, idleRounds);
        }
        if (WinNowUs() - t0 > WIN_TIMEOUT_US) {
            WinDumpRecvTimeout(area, progressSlot, writeRows, readRows);
        }
    }
}

// ConsumeFn: void(GM_ADDR blockGM, uint32_t rows)，块内行连续、含 32B 头
//
// 多核读池：同一收件区由组内多核并行消费，控制块 poolCtl
struct RecvPoolGroup {
    uint32_t first{0};  // 组内首核 aivId
    uint32_t stride{0}; // 组内核号步长
    uint32_t count{0};  // 组内核数
};

// 区 areaIdx 的消费组：组内核号 c ≡ firstCore + areaIdx (mod min(cores, areas))。核数 ≥ 区数时每区多核
// 并行；核数 < 区数时每区一核，由 for (a = c % 区数; a < 区数; a += 核数) 轮转覆盖全部区。
// 进度槽按绝对核号索引，firstCore 即该组首核的绝对核号，二者必须同口径，否则信用取到别组的槽
__aicore__ inline RecvPoolGroup RecvPoolGroupOf(uint32_t areaIdx, uint32_t areas, uint32_t cores, uint32_t firstCore)
{
    const uint32_t stride = (cores < areas) ? cores : areas;
    const uint32_t offset = areaIdx % stride;
    RecvPoolGroup group;
    group.first = firstCore + offset;
    group.stride = stride;
    group.count = (cores - 1U - offset) / stride + 1U;
    return group;
}

__aicore__ inline uint32_t PublishPoolRead(GM_ADDR area, GM_ADDR progress, const RecvPoolGroup& group,
                                           uint32_t published, TPipe& pipe, const LocalTensor<int32_t>& statusUb)
{
    int32_t prefix = RECV_POOL_IDLE;
    for (uint32_t i = 0U; i < group.count; ++i) {
        const int32_t value = ReadCnt(progress, (group.first + i * group.stride) * RECV_POOL_SLOT_BYTES);
        if (value < prefix) {
            prefix = value;
        }
    }
    if (prefix != RECV_POOL_IDLE && static_cast<uint32_t>(prefix) > published) {
        published = static_cast<uint32_t>(prefix);
        WriteLocalReadCnt(area, published, pipe, statusUb);
    }
    return published;
}

template <typename ConsumeFn>
__aicore__ inline void RecvPoolLoop(GM_ADDR area, const WinLayout& winLayout, TPipe& pipe,
                                    LocalTensor<int32_t> statusUb, uint32_t extentRows, GM_ADDR poolCtl, uint32_t aivId,
                                    const RecvPoolGroup& group, ConsumeFn&& consume, GM_ADDR progressSlot)
{
    if (extentRows == 0U) {
        extentRows = 1U;
    }
    __gm__ int32_t* claim = reinterpret_cast<__gm__ int32_t*>(poolCtl + RECV_POOL_CLAIM_OFF);
    GM_ADDR progress = poolCtl + RECV_POOL_PROG_OFF; // 每核进度槽：该核已消费到的累计行位置
    __gm__ int32_t* own =
        reinterpret_cast<__gm__ int32_t*>(progress + static_cast<uint64_t>(aivId) * RECV_POOL_SLOT_BYTES);
    WriteGmBypassDCache(own, 0);
    uint32_t published = 0; // 本核已发布的 read（单调）
    uint64_t t0 = WinNowUs();
    uint32_t idleSpin = 0;
    uint32_t idleRounds = 0;
    for (;;) {
        const int32_t extent = static_cast<int32_t>(extentRows);
        const int32_t start = AtomicAdd(claim, extent);
        WriteGmBypassDCache(own, start);
        int32_t taken = 0;
        bool finished = false;
        while (taken < extent) {
            const int32_t doneRows = ReadCnt(area, CNT_DONE_OFF);
            const int32_t avail = WinReadableRows(area, ReadCnt(area, CNT_WRITE_OFF));
            const int32_t want = start + taken;
            if (avail > want) {
                const uint32_t room = static_cast<uint32_t>(avail - want);
                const uint32_t left = static_cast<uint32_t>(extent - taken);
                const uint32_t n = (room < left) ? room : left;
                WinConsumeRing(area, winLayout, static_cast<uint32_t>(want), n, consume);
                taken += static_cast<int32_t>(n);
                WriteGmBypassDCache(own, start + taken);
                published = PublishPoolRead(area, progress, group, published, pipe, statusUb);
                idleSpin = 0;
                idleRounds = 0;
                t0 = WinNowUs();
                continue;
            }
            if (doneRows > 0 && want >= doneRows - 1) {
                finished = true; // 全部行已被认领完
                break;
            }
            WinIdleBackoff(idleSpin, idleRounds);
            if (idleRounds == 0U) { // 长退避到点：无新行也刷新一次信用，覆盖同伴回写的旧快照
                published = PublishPoolRead(area, progress, group, published, pipe, statusUb);
            }
            if (WinNowUs() - t0 > WIN_TIMEOUT_US) {
                WinDumpRecvTimeout(area, progressSlot, avail, static_cast<uint32_t>(want));
            }
        }
        if (finished) {
            break;
        }
    }
}

// 延迟一拍写回：把上一块(pending)从 UB 写出到 GM，并交还该缓冲的 MTE3->MTE2 信用
__aicore__ inline void WinFlushPendingTile(GlobalTensor<uint8_t>& dstGm, uint64_t pendingOff, uint32_t pendingLen,
                                           uint32_t pendingBufIdx, LocalTensor<uint8_t>& ping,
                                           LocalTensor<uint8_t>& pong, int32_t* evtMte2ToMte3, int32_t* evtMte3ToMte2)
{
    WaitFlag<HardEvent::MTE2_MTE3>(evtMte2ToMte3[pendingBufIdx]);
    LocalTensor<uint8_t>& pendBuf = (pendingBufIdx == 0U) ? ping : pong;
    DataCopyExtParams mte3Params{1U, pendingLen, 0U, 0U, 0U};
    DataCopyPad(dstGm[pendingOff], pendBuf, mte3Params);
    SetFlag<HardEvent::MTE3_MTE2>(evtMte3ToMte2[pendingBufIdx]);
}

// 收尾相位：等最后两块的 MTE3->MTE2 信用全部归还后才返回（乒乓双缓冲排空）
__aicore__ inline void WinDrainCopyPipe(uint32_t tileIdx, int32_t* evtMte3ToMte2)
{
    uint32_t last = (tileIdx - 1U) % PING_PONG_BUFS;
    WaitFlag<HardEvent::MTE3_MTE2>(evtMte3ToMte2[last]);
    if (tileIdx >= PING_PONG_BUFS) {
        WaitFlag<HardEvent::MTE3_MTE2>(evtMte3ToMte2[last ^ 1U]);
    }
}

/// @brief GM->UB->GM 乒乓拷贝（64K 双缓冲、延迟一拍流水、块长 <= 65504）
__aicore__ inline void WinLocalCopy(GM_ADDR dst, GM_ADDR src, uint64_t len, TPipe* pipe, LocalTensor<uint8_t> ping,
                                    LocalTensor<uint8_t> pong, int32_t* evtMte2ToMte3, int32_t* evtMte3ToMte2)
{
    if (len == 0) {
        return;
    }
    GlobalTensor<uint8_t> srcGm;
    GlobalTensor<uint8_t> dstGm;
    srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(src));
    dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(dst));
    DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};

    uint64_t off = 0;
    uint32_t tileIdx = 0;
    uint64_t pendingOff = 0;
    uint32_t pendingLen = 0;
    uint32_t pendingBufIdx = 0;
    bool hasPendingMte3 = false;

    // 延迟一拍流水：本轮 MTE2 读新块，同时 MTE3 写出上一块(pending)
    while (off < len) {
        uint32_t thisLen = (len - off > MAX_BLOCK_LEN_BYTES) ? MAX_BLOCK_LEN_BYTES : static_cast<uint32_t>(len - off);
        uint32_t bufIdx = tileIdx % PING_PONG_BUFS;
        LocalTensor<uint8_t>& buf = (bufIdx == 0U) ? ping : pong;

        if (tileIdx >= PING_PONG_BUFS) {
            WaitFlag<HardEvent::MTE3_MTE2>(evtMte3ToMte2[bufIdx]);
        }
        DataCopyExtParams mte2Params{1U, thisLen, 0U, 0U, 0U};
        DataCopyPad(buf, srcGm[off], mte2Params, pad);
        SetFlag<HardEvent::MTE2_MTE3>(evtMte2ToMte3[bufIdx]);

        if (hasPendingMte3) {
            WinFlushPendingTile(dstGm, pendingOff, pendingLen, pendingBufIdx, ping, pong, evtMte2ToMte3, evtMte3ToMte2);
        }
        pendingOff = off;
        pendingLen = thisLen;
        pendingBufIdx = bufIdx;
        hasPendingMte3 = true;
        off += thisLen;
        tileIdx++;
    }
    if (hasPendingMte3) {
        WinFlushPendingTile(dstGm, pendingOff, pendingLen, pendingBufIdx, ping, pong, evtMte2ToMte3, evtMte3ToMte2);
    }
    WinDrainCopyPipe(tileIdx, evtMte3ToMte2);
    (void)pipe;
}

// ══════════════════ 行头切段（段级处理把逐行同步/拷贝开销除以段长） ══════════════════

/// @brief 按行头键字段切出「同值且流内序号连续（seq 逐行 +1）」的段，逐段回调：段内各行在
///        (src→dst) 流内的位置连续，收集侧据此一段一次落位。消费块可能跨多个发送批，段边界
///        必须逐行核对，不能只读首行。
/// @param blockGM 块首行（含 32B 行头）
/// @param wordByteOff 行头内键字段的字节偏移（dst=0，src=4）
/// @param seqByteOff 行头内流内序号字段偏移（RAIL_ROWHEAD_SEQ_OFF）
/// @param VisitRun void(GM_ADDR runGM, uint32_t key, uint32_t rows)
template <typename VisitRun>
__aicore__ inline void RailSplitRunsByHeader(GM_ADDR blockGM, uint32_t rows, uint32_t rowStride, uint32_t wordByteOff,
                                             uint32_t seqByteOff, VisitRun&& visitRun)
{
    uint32_t j = 0U;
    while (j < rows) {
        GM_ADDR rowGM = blockGM + static_cast<uint64_t>(j) * rowStride;
        uint32_t key = static_cast<uint32_t>(ReadCnt(rowGM, wordByteOff));
        int32_t seq = ReadCnt(rowGM, seqByteOff);
        uint32_t run = 1U;
        while (j + run < rows) {
            GM_ADDR nextGM = rowGM + static_cast<uint64_t>(run) * rowStride;
            uint32_t k = static_cast<uint32_t>(ReadCnt(nextGM, wordByteOff));
            if (k != key || ReadCnt(nextGM, seqByteOff) != seq + static_cast<int32_t>(run)) {
                break;
            }
            ++run;
        }
        visitRun(blockGM + static_cast<uint64_t>(j) * rowStride, key, run);
        j += run;
    }
}

/// @brief 段切分（UB 聚合版）：只把各行 32B 行头按源步长聚合进 UB（梯度数据不搬，由后续收集/转发
///        按段整块搬运），行头键/流内序号在 UB 内读出后再切段（同键且序号逐行 +1 才接续），
///        把 O(rows) 次 GM 标量读换成每批一次二维 DMA。
/// 缓冲约定：headBuf 须为调用方独占缓冲（容量 ≥ 行头聚合行数 × 32B），行头在其中按 32B 紧凑排列。
/// 同步：DataCopyPad 为 MTE2 异步搬运，标量读 UB 前必须 MTE2→S 同步。
///
/// @param VisitRun void(GM_ADDR runGM, uint32_t key, uint32_t rows)
template <typename VisitRun>
__aicore__ inline void RailSplitRunsByHeaderUb(GM_ADDR blockGM, uint32_t rows, uint32_t rowStride, uint32_t wordByteOff,
                                               uint32_t seqByteOff, TPipe* pipe, LocalTensor<int32_t> headBuf,
                                               uint32_t headBufRows, VisitRun&& visitRun)
{
    if (rows == 0U || rowStride == 0U || headBufRows == 0U) {
        return;
    }
    const uint32_t wordIdx = wordByteOff / RAIL_I32_BYTES;
    const uint32_t seqIdx = seqByteOff / RAIL_I32_BYTES;
    const uint32_t headWords = ROW_HEAD_BYTES / RAIL_I32_BYTES;
    const uint32_t srcStride = rowStride - ROW_HEAD_BYTES; // 块间间隔，字节
    DataCopyPadExtParams<uint8_t> pad{false, 0U, 0U, 0U};
    uint32_t base = 0U;
    uint32_t pendStart = 0U;
    uint32_t pendLen = 0U;
    uint32_t pendKey = 0U;
    int32_t pendSeq = 0;
    while (base < rows) {
        const uint32_t n = ((rows - base) > headBufRows) ? headBufRows : (rows - base);
        GlobalTensor<uint8_t> srcGm;
        srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(blockGM + static_cast<uint64_t>(base) * rowStride));
        DataCopyExtParams cp{static_cast<uint16_t>(n), ROW_HEAD_BYTES, srcStride, 0U, 0U};
        DataCopyPad(headBuf.ReinterpretCast<uint8_t>(), srcGm, cp, pad);
        EngramWinSyncFunc<HardEvent::MTE2_S>(*pipe); // MTE2 落地后才可标量读 UB
        for (uint32_t i = 0U; i < n; ++i) {
            uint32_t key = static_cast<uint32_t>(headBuf.GetValue(static_cast<int32_t>(i * headWords + wordIdx)));
            int32_t seq = headBuf.GetValue(static_cast<int32_t>(i * headWords + seqIdx));
            if (pendLen > 0U && key == pendKey && seq == pendSeq + static_cast<int32_t>(pendLen)) {
                ++pendLen;
                continue;
            }
            if (pendLen > 0U) {
                visitRun(blockGM + static_cast<uint64_t>(pendStart) * rowStride, pendKey, pendLen);
            }
            pendStart = base + i;
            pendKey = key;
            pendSeq = seq;
            pendLen = 1U;
        }
        base += n;
    }
    if (pendLen > 0U) {
        visitRun(blockGM + static_cast<uint64_t>(pendStart) * rowStride, pendKey, pendLen);
    }
}

/// @brief 环尾拆段：从 startRow 起写 run 行、环形容量 ringRows，拆成「连续段 + 回绕段」。
///        返回的 first+second 恒等于 run（second=0 表示不跨尾）。
__aicore__ inline void RailRingSplit(uint32_t startRow, uint32_t run, uint32_t ringRows, uint32_t& first,
                                     uint32_t& second)
{
    uint32_t t0 = (ringRows == 0U) ? 0U : (startRow % ringRows);
    uint32_t fit = (ringRows == 0U) ? run : (ringRows - t0);
    first = (run <= fit) ? run : fit;
    second = run - first;
}

/// @brief 跨步行拷贝：源行距 srcStride（含 32B 头）、目标行距 rowBytes（无头）。O 核把收件区行
///        落到收集数组用。ubBytes > 0 且 rowBytes 为 32B 倍数时走 2D 分块快路径：
///        一次 DataCopyPad 搬 chunk 行（blockCount=chunk、blockLen=rowBytes、
///        srcStride=源行距−rowBytes 字节 gap、dstStride=0），指令/同步数 ÷chunk；
///        否则回退逐行乒乓（兼容非 32B 整倍行宽）。
///        【对齐前提】源每行首 = srcBase + r*srcStride + headerBytes 必须 32B 对齐
///        （收件区基址已 align32、P 与 header 均为 32 倍数时成立）；目标 UB 连续且
///        rowBytes 32B 整除，块内偏移才对齐。
__aicore__ inline void WinStridedRowsCopy(GM_ADDR dstBase, GM_ADDR srcBase, uint32_t rows, uint32_t srcStride,
                                          uint32_t headerBytes, uint32_t rowBytes, TPipe* pipe,
                                          LocalTensor<uint8_t> ping, LocalTensor<uint8_t> pong, int32_t* evtMte2ToMte3,
                                          int32_t* evtMte3ToMte2, uint32_t ubBytes = 0U)
{
    if (rows == 0U || rowBytes == 0U) {
        return;
    }
    ascendc_assert(rowBytes <= MAX_BLOCK_LEN_BYTES, "rail strided rows copy: rowBytes=%u exceeds blockLen budget",
                   rowBytes);
    DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};

    // ── 2D 分块快路径：每 chunk 一次 2D 读 + 一次 1D 写 ──
    if (ubBytes != 0U && srcStride == rowBytes && (rowBytes % UB_ALIGN) == 0U) {
        // 源行连续无行头（本地桶）：整段按 64KB 乒乓 1D 搬运，避免逐行 DMA
        WinLocalCopy(dstBase, srcBase + headerBytes, static_cast<uint64_t>(rows) * rowBytes, pipe, ping, pong,
                     evtMte2ToMte3, evtMte3ToMte2);
        return;
    }
    if (ubBytes != 0U && (rowBytes % UB_ALIGN) == 0U && srcStride > rowBytes) {
        // 分块上限同时受 UB 容量与 blockLen(65504) 约束：回写是 1D、长度 chunk*rowBytes，
        // 超 65504 会被 uint16 blockLen 截断（hidden=32 时 2048 行=65536 即越界）
        const uint32_t capBytes = (ubBytes < MAX_BLOCK_LEN_BYTES) ? ubBytes : MAX_BLOCK_LEN_BYTES;
        const uint32_t chunkCap = (capBytes / rowBytes > 0U) ? (capBytes / rowBytes) : 1U;
        const uint32_t srcGap = srcStride - rowBytes; // 行间空隙（含 32B 行头）
        uint32_t done = 0U;
        uint32_t chunkCnt = 0U;
        while (done < rows) {
            const uint32_t chunk = ((rows - done) > chunkCap) ? chunkCap : (rows - done);
            const uint32_t bufIdx = chunkCnt & 1U;
            LocalTensor<uint8_t>& b = (bufIdx == 0U) ? ping : pong;
            if (chunkCnt >= PING_PONG_BUFS) { // 复写该 UB 前等上一轮 MTE3 归还
                WaitFlag<HardEvent::MTE3_MTE2>(evtMte3ToMte2[bufIdx]);
            }
            GlobalTensor<uint8_t> srcGm;
            srcGm.SetGlobalBuffer(
                reinterpret_cast<__gm__ uint8_t*>(srcBase + static_cast<uint64_t>(done) * srcStride + headerBytes));
            DataCopyExtParams rp{static_cast<uint16_t>(chunk), rowBytes, srcGap, 0U, 0U};
            DataCopyPad(b, srcGm, rp, pad);
            SetFlag<HardEvent::MTE2_MTE3>(evtMte2ToMte3[bufIdx]);
            WaitFlag<HardEvent::MTE2_MTE3>(evtMte2ToMte3[bufIdx]);
            GlobalTensor<uint8_t> dstGm;
            dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(dstBase + static_cast<uint64_t>(done) * rowBytes));
            DataCopyExtParams wp{1U, chunk * rowBytes, 0U, 0U, 0U};
            DataCopyPad(dstGm, b, wp);
            SetFlag<HardEvent::MTE3_MTE2>(evtMte3ToMte2[bufIdx]);
            done += chunk;
            ++chunkCnt;
        }
        // 收尾：等已用过的缓冲全部归还（最多两个）
        WaitFlag<HardEvent::MTE3_MTE2>(evtMte3ToMte2[0]);
        if (chunkCnt >= PING_PONG_BUFS) {
            WaitFlag<HardEvent::MTE3_MTE2>(evtMte3ToMte2[1]);
        }
        (void)pipe;
        return;
    }

    uint32_t pendingRow = 0U;
    uint32_t pendingBuf = 0U;
    bool hasPending = false;

    for (uint32_t r = 0; r < rows; ++r) {
        uint32_t buf = r % PING_PONG_BUFS;
        LocalTensor<uint8_t>& b = (buf == 0U) ? ping : pong;
        if (r >= PING_PONG_BUFS) {
            WaitFlag<HardEvent::MTE3_MTE2>(evtMte3ToMte2[buf]);
        }
        GlobalTensor<uint8_t> srcGm;
        srcGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint8_t*>(srcBase + static_cast<uint64_t>(r) * srcStride + headerBytes));
        DataCopyExtParams rp{1U, rowBytes, 0U, 0U, 0U};
        DataCopyPad(b, srcGm, rp, pad);
        SetFlag<HardEvent::MTE2_MTE3>(evtMte2ToMte3[buf]);

        if (hasPending) {
            WaitFlag<HardEvent::MTE2_MTE3>(evtMte2ToMte3[pendingBuf]);
            LocalTensor<uint8_t>& pb = (pendingBuf == 0U) ? ping : pong;
            GlobalTensor<uint8_t> dstGm;
            dstGm.SetGlobalBuffer(
                reinterpret_cast<__gm__ uint8_t*>(dstBase + static_cast<uint64_t>(pendingRow) * rowBytes));
            DataCopyExtParams wp{1U, rowBytes, 0U, 0U, 0U};
            DataCopyPad(dstGm, pb, wp);
            SetFlag<HardEvent::MTE3_MTE2>(evtMte3ToMte2[pendingBuf]);
        }
        pendingRow = r;
        pendingBuf = buf;
        hasPending = true;
    }
    if (hasPending) {
        WaitFlag<HardEvent::MTE2_MTE3>(evtMte2ToMte3[pendingBuf]);
        LocalTensor<uint8_t>& pb = (pendingBuf == 0U) ? ping : pong;
        GlobalTensor<uint8_t> dstGm;
        dstGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint8_t*>(dstBase + static_cast<uint64_t>(pendingRow) * rowBytes));
        DataCopyExtParams wp{1U, rowBytes, 0U, 0U, 0U};
        DataCopyPad(dstGm, pb, wp);
        SetFlag<HardEvent::MTE3_MTE2>(evtMte3ToMte2[pendingBuf]);
    }
    uint32_t last = (rows - 1U) % PING_PONG_BUFS;
    WaitFlag<HardEvent::MTE3_MTE2>(evtMte3ToMte2[last]);
    if (rows >= PING_PONG_BUFS) {
        WaitFlag<HardEvent::MTE3_MTE2>(evtMte3ToMte2[last ^ 1U]);
    }
    (void)pipe;
}

/// @brief 收集侧缓冲与布局（收件区行与本地桶行同为 rowStride、带 32B 行头）
struct RailCollectBufs {
    GM_ADDR recvPrefix{nullptr};     // [world] 每源收集前缀
    GM_ADDR recvCounts{nullptr};     // [world] 每源应到行数（紧排 int32）
    GM_ADDR recvLocalEntry{nullptr}; // [cap]
    GM_ADDR collectEntry{nullptr};   // [cap]
    GM_ADDR collectRows{nullptr};    // [cap][hiddenBytes]
    uint64_t hiddenBytes{0};
    uint32_t rowStride{0};   // 源行步长
    uint32_t headerBytes{0}; // 源行头长度
    uint32_t world{0};       // 源 rank 合法范围 [0, world)
};

/// @note 行头 src / 序号来自对端写者，属 release 下仍须有效的风险操作校验：ascendc_assert 仅调试构建生效，
///       不能作为唯一守卫，故此处用显式判断 + Trap（kernel 内不打印）
__aicore__ inline void RailCollectRun(const RailCollectBufs& bufs, GM_ADDR runGM, uint32_t rows, int32_t srcRank,
                                      TPipe* pipe, LocalTensor<uint8_t> ping, LocalTensor<uint8_t> pong,
                                      int32_t* evtMte2ToMte3, int32_t* evtMte3ToMte2, uint32_t& cursor)
{
    if (rows == 0U) {
        return;
    }
    // 行头 src 来自对端写者，损坏/陈旧行不得越界索引 recvCounts / recvPrefix
    if (srcRank < 0 || static_cast<uint32_t>(srcRank) >= bufs.world) {
        Trap();
    }
    const uint64_t srcOff = static_cast<uint64_t>(srcRank) * RAIL_I32_BYTES;
    const int32_t posBase = ReadCnt(runGM, RAIL_ROWHEAD_SEQ_OFF); // 首行行头序号 = 段在 (src→dst) 流内的位置
    int32_t cnt = ReadCnt(bufs.recvCounts, srcOff);
    // 段级越界防御：序号区间 [posBase, posBase+rows) 必须落在该源应收范围内
    if (posBase < 0 || static_cast<int64_t>(posBase) + static_cast<int64_t>(rows) > static_cast<int64_t>(cnt)) {
        Trap();
    }
    int64_t base = static_cast<int64_t>(ReadCnt(bufs.recvPrefix, srcOff)) + static_cast<int64_t>(posBase);
    // entry 连续块：recvLocalEntry[base..base+rows) → collectEntry 同区间（int32 连续，一次搬运）
    WinLocalCopy(bufs.collectEntry + static_cast<uint64_t>(base) * RAIL_I32_BYTES,
                 bufs.recvLocalEntry + static_cast<uint64_t>(base) * RAIL_I32_BYTES,
                 static_cast<uint64_t>(rows) * RAIL_I32_BYTES, pipe, ping, pong, evtMte2ToMte3, evtMte3ToMte2);
    // 行数据：源 P 步长（含 32B 头）→ 收集数组 hiddenBytes 连续；ubBytes > 0 走 2D 分块快路径，
    // rowBytes 非 32B 整倍时自动回退逐行
    WinStridedRowsCopy(bufs.collectRows + static_cast<uint64_t>(base) * bufs.hiddenBytes, runGM, rows, bufs.rowStride,
                       bufs.headerBytes, static_cast<uint32_t>(bufs.hiddenBytes), pipe, ping, pong, evtMte2ToMte3,
                       evtMte3ToMte2, (ENTRY_BUF_BYTES < GRAD_BUF_BYTES) ? ENTRY_BUF_BYTES : GRAD_BUF_BYTES);
    cursor += rows;
}

// ═══════════════ 分轨 kernel 正反向共用函数 ═══════════════
// 所需状态（tpipe/scratch/topo/me/...）由调用方显式传入；语义有差异的部分留在各自 kernel。
// kernel 类内保留绑定自身 tpipe_/scratch_ 的同名成员 SyncEv/Wr32，避免逐调用点显式传参。

template <HardEvent event>
__aicore__ inline void SyncEv(TPipe* tpipe)
{
    int32_t eventID = static_cast<int32_t>(tpipe->FetchEventID(event));
    SetFlag<event>(eventID);
    WaitFlag<event>(eventID);
}

__aicore__ inline int32_t Rd32(GM_ADDR addr)
{
    return ReadGmBypassDCache(reinterpret_cast<__gm__ int32_t*>(addr));
}

__aicore__ inline void Wr32(TPipe* tpipe, TBuf<>& scratch, GM_ADDR addr,
                            int32_t value) // 标量 GM 写：UB 暂存 + 4B DataCopy
{
    LocalTensor<int32_t> valueUb = scratch.Get<int32_t>();
    valueUb.SetValue(0, value);
    SyncEv<HardEvent::S_MTE3>(tpipe);
    GlobalTensor<int32_t> dstGm;
    dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(addr));
    DataCopyParams params = {1U, RAIL_I32_BYTES, 0U, 0U};
    DataCopyPad(dstGm, valueUb, params);
    SyncEv<HardEvent::MTE3_S>(tpipe);
}

__aicore__ inline int64_t AlignUpUb(int64_t bytes) // 32B 对齐（UB 侧目的地址前提）
{
    return (bytes + UB_ALIGN - 1) / UB_ALIGN * UB_ALIGN;
}

// 槽 → 写者全局 rank
__aicore__ inline uint32_t PeerOfWriterSlot(const RailTopo& topo, const RankCoord& me, uint32_t slot)
{
    const uint32_t ranksPerSupernode = topo.ranksPerSupernode;
    if (slot < ranksPerSupernode) {
        return me.supernode * ranksPerSupernode + slot; // 同伴
    }
    return (slot - ranksPerSupernode) * ranksPerSupernode + me.local; // 轨道对端：sn' 超节点的同 L 卡
}

__aicore__ inline bool IsSelfWriterSlot(const RailTopo& topo, const RankCoord& me, uint32_t slot)
{
    return slot == me.local || slot == topo.ranksPerSupernode + me.supernode;
}

__aicore__ inline int32_t AreaKeyOf(const RailTopo& topo, const RankCoord& me,
                                    int32_t dstRank) // 任务合并键（路由收件区编号）
{
    RankCoord c = DecodeRank(topo, static_cast<uint32_t>(dstRank));
    BucketKind k = ClassifyRow(topo, me, static_cast<uint32_t>(dstRank));
    int32_t sub = (k == BUCKET_DIRECT) ? static_cast<int32_t>(c.local) : static_cast<int32_t>(c.supernode);
    return static_cast<int32_t>(k) * RAIL_BUCKET_KEY_STRIDE + sub;
}

// 等本卡 W 槽全部 ≥ target（round 仅用于超时断言区分轮① / 发送门）
__aicore__ inline void WaitWriterSlots(const RailTopo& topo, const RankCoord& me, uint32_t aivId, uint32_t totalBlocks,
                                       GM_ADDR localWin, uint32_t target, int32_t round)
{
    const uint32_t writerSlots = topo.writerSlots;
    SyncAll<true>();
    uint64_t t0 = WinNowUs();
    for (uint32_t i = aivId; i < writerSlots; i += totalBlocks) {
        if (IsSelfWriterSlot(topo, me, i)) {
            continue;
        }
        while (static_cast<uint32_t>(Rd32(localWin + static_cast<uint64_t>(i) * STATE_OFFSET)) < target) {
            ascendc_assert(WinNowUs() - t0 < WIN_TIMEOUT_US, "rail barrier round%d timeout: slot=%u, target=%u", round,
                           i, target);
        }
    }
    SyncAll<true>();
}

// 向全部写者的"我"槽写 value：通告核 = 该槽通道的属主 S 核（与数据发送同核，维持每通道单生产者；
// hcomm 的 sqHead 等为普通 GM 标量写，通告与数据分属两核会按陈旧 sqHead 落 WQE 覆盖 SQ 槽）。
// Drain：通告后内核即退出时须等 WriteNbi 落盘
template <bool Drain = false>
__aicore__ inline void WriteWriterSlots(TPipe* tpipe, TBuf<>& scratch, Hcomm<COMM_PROTOCOL_UBC_CTP>& hcomm,
                                        const RailTopo& topo, const RankCoord& me, GM_ADDR ctxHead, uint32_t aivId,
                                        uint32_t sendCoreEnd, GM_ADDR counterScratchGM, uint32_t value)
{
    const uint32_t writerSlots = topo.writerSlots;
    GM_ADDR myScratch = counterScratchGM + static_cast<uint64_t>(aivId) * UB_ALIGN;
    if (aivId < sendCoreEnd) {
        Wr32(tpipe, scratch, myScratch, static_cast<int32_t>(value)); // 值恒定，UB→GM 暂存一次即可
        for (uint32_t i = aivId; i < writerSlots; i += sendCoreEnd) {
            if (IsSelfWriterSlot(topo, me, i)) {
                continue;
            }
            const uint32_t peer = PeerOfWriterSlot(topo, me, i);
            const uint32_t peerLocal = peer % topo.ranksPerSupernode;
            const uint32_t peerSn = peer / topo.ranksPerSupernode;
            GM_ADDR ctxBase = reinterpret_cast<GM_ADDR>(ctxHead);
            const uint32_t node = NodeIdxOf(me.supernode, peerSn, peerLocal, topo.ranksPerSupernode);
            const uint64_t handle = NodeChannelAt(ctxBase, node);
            GM_ADDR peerWin = reinterpret_cast<GM_ADDR>(NodeWinAt(ctxBase, node));
            const uint32_t mySlot = MySlotInPeer(topo, me, peer); // 我在 peer 写者枚举里的槽号（关系对称可算）
            int32_t ret =
                hcomm.WriteNbi(handle, peerWin + static_cast<uint64_t>(mySlot) * STATE_OFFSET, myScratch, STATE_OFFSET);
            ascendc_assert(ret == 0, "rail barrier announce WriteNbi failed, ret=%d, peer=%u", ret, peer);
            if constexpr (Drain) {
                ret = hcomm.Drain(handle);
                ascendc_assert(ret == 0, "rail barrier announce Drain failed, ret=%d, peer=%u", ret, peer);
            }
        }
    }
    SyncAll<true>();
}

// 条带落表（单段出表）：strip 表项 (dst, start, len)；必须走 Wr32：裸标量存 GM 只进本核
// L1 写回缓存，SyncAll 不刷，合并核读不到
__aicore__ inline void EmitStripRun(TPipe* tpipe, TBuf<>& scratch, GM_ADDR strip, uint32_t& runCnt, int32_t& curDst,
                                    int64_t& runStart, int64_t& runLen)
{
    Wr32(tpipe, scratch, strip + runCnt * RAIL_STRIP_ENT_BYTES + RAIL_STRIP_DST_OFF, curDst);
    Wr32(tpipe, scratch, strip + runCnt * RAIL_STRIP_ENT_BYTES + RAIL_STRIP_START_OFF, static_cast<int32_t>(runStart));
    Wr32(tpipe, scratch, strip + runCnt * RAIL_STRIP_ENT_BYTES + RAIL_STRIP_LEN_OFF, static_cast<int32_t>(runLen));
    runCnt++;
}

// 出合并任务：任务表项 (kind, dstRank, startRow, rowCount)；必须 Wr32（UB→MTE3 DataCopy）：
// 裸标量存只进本核 L1（写回），SyncAll 不刷数据缓存——S/O 组读到陈旧零 → cnt=0 秒完结 → 行全部静默丢失
__aicore__ inline void EmitMergedTask(TPipe* tpipe, TBuf<>& scratch, const RailTopo& topo, const RankCoord& me,
                                      GM_ADDR taskTableGM, int32_t& curDst, int64_t& runStart, int64_t& runLen,
                                      uint32_t& taskCnt)
{
    if (curDst < 0) {
        return;
    }
    const BucketKind kind = ClassifyRow(topo, me, static_cast<uint32_t>(curDst));
    Wr32(tpipe, scratch, taskTableGM + taskCnt * RAIL_TASK_ENT_BYTES + RAIL_TASK_KIND_OFF, static_cast<int32_t>(kind));
    Wr32(tpipe, scratch, taskTableGM + taskCnt * RAIL_TASK_ENT_BYTES + RAIL_TASK_DST_OFF, curDst);
    Wr32(tpipe, scratch, taskTableGM + taskCnt * RAIL_TASK_ENT_BYTES + RAIL_TASK_START_OFF,
         static_cast<int32_t>(runStart));
    Wr32(tpipe, scratch, taskTableGM + taskCnt * RAIL_TASK_ENT_BYTES + RAIL_TASK_LEN_OFF, static_cast<int32_t>(runLen));
    taskCnt++;
}

// S/F/O 三组边界：tiling 落表值优先，非法时按 S:F:O = 1:2:2 兜底（F ≥ 1：relay EOF 发布依赖）
__aicore__ inline void InitCoreGroups(uint32_t totalBlocks, uint32_t& sendCoreEnd, uint32_t& fwdCoreEnd)
{
    if (sendCoreEnd > 0U) {
        return;
    }
    const uint32_t aiv = totalBlocks;
    uint32_t sendCnt = (aiv >= CORE_PART_RATIO_DEN) ? aiv / CORE_PART_RATIO_DEN : 1U;
    uint32_t fwdCnt = (aiv >= CORE_PART_RATIO_DEN) ? FWD_RATIO_NUM * aiv / CORE_PART_RATIO_DEN : 1U;
    uint32_t ownerCnt = (aiv > sendCnt + fwdCnt) ? aiv - sendCnt - fwdCnt : 1U;
    if (sendCnt + fwdCnt + ownerCnt != aiv) {
        sendCnt = 1U;
        fwdCnt = 1U;
        ownerCnt = (aiv > 2U) ? aiv - 2U : 1U;
    }
    sendCoreEnd = sendCnt;
    fwdCoreEnd = sendCoreEnd + fwdCnt;
}

__aicore__ inline void PublishRelayEof(TPipe* tpipe, TBuf<>& scratch, GM_ADDR relayEofGM, uint32_t fromSlot,
                                       uint32_t toSlot, uint32_t fCoreIdx, uint32_t slots)
{
    for (uint32_t s = fromSlot; s < toSlot; ++s) {
        Wr32(tpipe, scratch, relayEofGM + (static_cast<uint64_t>(fCoreIdx) * slots + s) * RAIL_I32_BYTES, 1);
    }
}
} // namespace Mc2Kernel

#endif // ENGRAM_RAIL_WIN_H
