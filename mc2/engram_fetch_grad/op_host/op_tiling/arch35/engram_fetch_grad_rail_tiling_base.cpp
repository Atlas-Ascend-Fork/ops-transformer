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
 * \file engram_fetch_grad_rail_tiling_base.cpp
 * \brief EngramFetchGrad 分轨模式 tiling：tilingData 与 workspace
 */

#include <string>
#include <climits>
#include <cstdint>
#include <algorithm>
#include "mc2_log.h"
#include "graph/utils/type_utils.h"
#include "register/op_def_registry.h"
#include "../../../../common/moe/op_kernel/moe_engram_window.h"
#include "engram_fetch_grad_tiling.h"

using namespace AscendC;
using namespace ge;

namespace Mc2Tiling {

ge::graphStatus EngramFetchGradTiling::SetRailBaseLayout(const gert::TilingContext* context, const char* nodeName,
                                                         EngramFetchGradTilingData& tilingData, uint32_t worldSize,
                                                         int64_t& bytesPerElem)
{
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    auto numEntriesPerRankPtr = attrs->GetAttrPointer<int64_t>(ATTR_NUM_ENTRIES_PER_RANK);
    OP_CHECK_NULL_WITH_CONTEXT(context, numEntriesPerRankPtr);
    tilingData.numEntriesPerRank = static_cast<int32_t>(*numEntriesPerRankPtr);
    // entry id 须在 int32 范围内：按 rankSize（world）校验
    OP_TILING_CHECK(tilingData.numEntriesPerRank < 0 ||
                        (worldSize > 0U && static_cast<int64_t>(worldSize) * tilingData.numEntriesPerRank > INT32_MAX),
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "num_entries_per_rank",
                                              std::to_string(tilingData.numEntriesPerRank).c_str(),
                                              (std::string("[0, INT32_MAX/world (world=") + std::to_string(worldSize) +
                                               ", entry id space is world-scaled)")
                                                  .c_str()),
                    return ge::GRAPH_FAILED);

    auto gradFetchedDesc = context->GetInputDesc(IN_GRAD_FETCHED);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradFetchedDesc);
    ge::DataType inputDtype = gradFetchedDesc->GetDataType();
    bytesPerElem = ge::GetSizeByDataType(inputDtype);
    OP_TILING_CHECK(tilingData.hiddenDim > INT64_MAX / bytesPerElem,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        nodeName, "hidden_dim", std::to_string(tilingData.hiddenDim).c_str(),
                        (std::string("hiddenDim * bytesPerElem (") + std::to_string(bytesPerElem) +
                         ") overflows INT64_MAX (hiddenBytes overflow)")
                            .c_str()),
                    return ge::GRAPH_FAILED);
    tilingData.hiddenBytes = tilingData.hiddenDim * bytesPerElem;
    tilingData.inputDtype = static_cast<int32_t>(inputDtype);

    auto gradUniqueDesc = context->GetOutputDesc(OUT_GRAD_UNIQUE);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradUniqueDesc);
    tilingData.outputDtype = static_cast<int32_t>(gradUniqueDesc->GetDataType());

    auto commBufferSizePtr = attrs->GetAttrPointer<int64_t>(ATTR_COMM_BUFFER_SIZE);
    OP_CHECK_NULL_WITH_CONTEXT(context, commBufferSizePtr);
    tilingData.commBufferSize = *commBufferSizePtr;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchGradTiling::CalcRailWinRows(const char* nodeName, const RailTopology& topo,
                                                       EngramFetchGradTilingData& tilingData, uint32_t& rowStride,
                                                       uint32_t& batchRows)
{
    // 发送批行数：单次 WriteNbi 的 blockLen（uint16）不超过 MAX_BLOCK_LEN_BYTES，可容纳行数 = MAX_BLOCK_LEN_BYTES /
    // 行距； 每行行头（ROW_HEAD_BYTES）在 UB 中聚合，不计入 WIN 结构公式。 blockLen 为 uint16，65536 会截断为
    // 0，因此行距超过 MAX_BLOCK_LEN_BYTES 时在 tiling 阶段直接报错。
    const int64_t rowStrideI64 =
        AlignTo(tilingData.hiddenBytes + Mc2Kernel::ROW_HEAD_BYTES, Mc2Kernel::UB_ALIGN); // P 为行距
    constexpr uint32_t BATCH_BLOCK_BYTES = Mc2Kernel::MAX_BLOCK_LEN_BYTES;
    OP_TILING_CHECK(rowStrideI64 > static_cast<int64_t>(BATCH_BLOCK_BYTES),
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        nodeName, "hidden_dim",
                        (std::string("P=") + std::to_string(rowStrideI64) +
                         " (hiddenBytes=" + std::to_string(tilingData.hiddenBytes) + ")")
                            .c_str(),
                        "grad row stride exceeds the batch block budget (blockLen uint16, single row not movable)"),
                    return ge::GRAPH_FAILED);
    rowStride = static_cast<uint32_t>(rowStrideI64);
    batchRows = BATCH_BLOCK_BYTES / rowStride;
    if (batchRows < 1U) {
        batchRows = 1U;
    }

    // 接收窗口行数 N：commBufferSize 减 winHead 后按收件区数 areas 平分，再减每区头部
    // RECV_AREA_HEAD，剩余按行距向下取整； N 不是 2 的幂，kernel 中环形缓冲用条件减法回绕；余数小于 W×P 不再分配；要求
    // N ≥ MIN_WIN_BATCHES×批行数。
    int64_t nBudget =
        (tilingData.commBufferSize - static_cast<int64_t>(topo.winHead)) / static_cast<int64_t>(topo.areas) -
        Mc2Kernel::RECV_AREA_HEAD;
    OP_TILING_CHECK(nBudget <= 0,
                    OP_LOGE_FOR_INVALID_VALUE(
                        nodeName, "comm_buffer_size", std::to_string(tilingData.commBufferSize).c_str(),
                        (std::string("> winHead + areas*") + std::to_string(Mc2Kernel::RECV_AREA_HEAD) + " + " +
                         std::to_string(Mc2Kernel::MIN_WIN_BATCHES) + "*rows (winHead=" + std::to_string(topo.winHead) +
                         ", areas=" + std::to_string(topo.areas) + "; WIN budget too small)")
                            .c_str()),
                    return ge::GRAPH_FAILED);
    int64_t nFit = nBudget / rowStride;
    OP_TILING_CHECK(nFit < static_cast<int64_t>(Mc2Kernel::MIN_WIN_BATCHES) * static_cast<int64_t>(batchRows),
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        nodeName, "comm_buffer_size", std::to_string(tilingData.commBufferSize).c_str(),
                        (std::string("N=") + std::to_string(nFit) + " < " + std::to_string(Mc2Kernel::MIN_WIN_BATCHES) +
                         "*batchRows=" + std::to_string(batchRows) + " (P=" + std::to_string(rowStride) +
                         "; buffer too small or row too large)")
                            .c_str()),
                    return ge::GRAPH_FAILED);
    tilingData.numRows = static_cast<uint32_t>(nFit);
    tilingData.batchRows = batchRows;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchGradTiling::CheckRailCollectCap(const char* nodeName,
                                                           const EngramFetchGradTilingData& tilingData,
                                                           int64_t totalRecv, int64_t gradUniqueRows,
                                                           int64_t uniqueLocalEntryRows, int64_t& cap)
{
    // 收集数组容量 cap = recv_local_entry.dim0，由前向算子输出直接给出，不新增 attr。
    // grad_unique / unique_local_entry 行数上界可按本地表行数收紧（unique 行数不可能超过 numEntriesPerRank）
    cap = totalRecv;
    int64_t uniqueCap = (cap < tilingData.numEntriesPerRank) ? cap : tilingData.numEntriesPerRank;
    OP_TILING_CHECK(cap < 0 || cap > INT64_MAX / tilingData.hiddenBytes,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        nodeName, "recv_local_entry", std::to_string(cap).c_str(),
                        (std::string("collect cap overflow (cap > INT64_MAX/hiddenBytes, hiddenBytes=") +
                         std::to_string(tilingData.hiddenBytes) + ")")
                            .c_str()),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        gradUniqueRows < uniqueCap,
        OP_LOGE_FOR_INVALID_VALUE(nodeName, "grad_unique_out", std::to_string(gradUniqueRows).c_str(),
                                  (std::string(">= uniqueCap (") + std::to_string(uniqueCap) +
                                   " = min(recv_local_entry.dim0, numEntriesPerRank); rail output rows must cover "
                                   "expected unique reverse inflow)")
                                      .c_str()),
        return ge::GRAPH_FAILED);
    // unique_local_entry_out 按 numUnique 行写回(WriteBatchUnique)，与 grad_unique_out 同一上界
    OP_TILING_CHECK(
        uniqueLocalEntryRows < uniqueCap,
        OP_LOGE_FOR_INVALID_VALUE(nodeName, "unique_local_entry_out", std::to_string(uniqueLocalEntryRows).c_str(),
                                  (std::string(">= uniqueCap (") + std::to_string(uniqueCap) +
                                   " = min(recv_local_entry.dim0, numEntriesPerRank); rail output rows must cover "
                                   "expected unique reverse inflow)")
                                      .c_str()),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchGradTiling::CalcRailCorePartition(const char* nodeName,
                                                             EngramFetchGradTilingData& tilingData)
{
    const uint32_t aiv = tilingData.aivNum;
    constexpr uint32_t sendCapDivisor = 4U; // S 核数上限 = aiv/4：每个目的 rank 1 核，上限避免挤占读池核数
    constexpr uint32_t fwdRestDivisor = 3U; // F 核数 = 剩余核数/3，其余为 O 核，F:O 约为 1:2
    uint32_t sendCores = static_cast<uint32_t>(RailWriterSlots(tilingData));
    const uint32_t sendCap = aiv / sendCapDivisor;
    if (sendCores > sendCap) {
        sendCores = (sendCap > 0U) ? sendCap : 1U;
    }
    const uint32_t rest = aiv - sendCores;
    uint32_t fwdCores = rest / fwdRestDivisor;
    uint32_t ownerCores = 0U;
    if (fwdCores < 1U) {
        fwdCores = 1U;
        ownerCores = (rest > 1U) ? rest - 1U : 1U;
    } else {
        ownerCores = rest - fwdCores;
    }
    if (sendCores + fwdCores + ownerCores != aiv) {
        ownerCores = aiv - sendCores - fwdCores;
    }
    OP_TILING_CHECK(
        sendCores < 1U || fwdCores < 1U || ownerCores < 1U ||
            static_cast<uint64_t>(sendCores) + fwdCores + ownerCores != aiv,
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{nodeName, CreateErrorMsg("invalid core partition: S=%u, F=%u, O=%u, aiv=%u",
                                                               sendCores, fwdCores, ownerCores, aiv)
                                                    .data()})),
        return ge::GRAPH_FAILED);
    tilingData.sendCoreCnt = sendCores;
    tilingData.fwdCoreCnt = fwdCores;
    tilingData.ownerCoreCnt = ownerCores;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchGradTiling::CalcRailPermanentUb(const char* nodeName,
                                                           const EngramFetchGradTilingData& tilingData,
                                                           uint32_t rowStride, uint32_t batchRows,
                                                           uint32_t& statusBytes, uint64_t& permanentUb)
{
    const uint32_t rowHeadBytes = batchRows * Mc2Kernel::ROW_HEAD_BYTES;
    uint32_t tempBytes = 0;
    CalcRailStatusTempBytes(tilingData.aivNum, statusBytes, tempBytes);
    uint32_t indicesBytes = Mc2Kernel::IDX_BUF_BYTES;
    const uint64_t creditSpinBytes = Mc2Kernel::UB_ALIGN;
    const uint64_t cursorBytes = 2U * Mc2Kernel::UB_ALIGN;
    uint32_t unsortBatch = Mc2Kernel::TILE_BYTES / rowStride;
    if (unsortBatch < 1U) {
        unsortBatch = 1U;
    }
    const uint32_t unsortBatchCap = Mc2Kernel::IDX_BUF_BYTES / sizeof(int32_t);
    if (unsortBatch > unsortBatchCap) {
        unsortBatch = unsortBatchCap;
    }
    const int64_t dests = RailWriterSlots(tilingData);
    const int64_t sendCoreCnt = (tilingData.sendCoreCnt > 0U) ? tilingData.sendCoreCnt : 1U;
    const int64_t destsPerCore = (dests + sendCoreCnt - 1) / sendCoreCnt;
    const uint64_t flowBytes =
        AlignTo(static_cast<int64_t>(unsortBatch) * sizeof(int64_t), Mc2Kernel::UB_ALIGN) +
        AlignTo(static_cast<int64_t>(tilingData.ranksPerSupernode) * sizeof(int32_t), Mc2Kernel::UB_ALIGN) +
        AlignTo(destsPerCore * (Mc2Kernel::SFLOW_SEG_NUM + tilingData.ranksPerSupernode) * sizeof(int32_t),
                Mc2Kernel::UB_ALIGN) +
        AlignTo(destsPerCore * static_cast<int64_t>(tilingData.aivNum) * sizeof(int32_t), Mc2Kernel::UB_ALIGN);
    permanentUb = Mc2Kernel::HCOMM_INIT_SIZE + statusBytes + tempBytes + indicesBytes + creditSpinBytes +
                  Mc2Kernel::RECV_AREA_HEAD + static_cast<uint64_t>(rowHeadBytes) + cursorBytes + flowBytes;
    OP_TILING_CHECK(
        permanentUb >= tilingData.ubSize,
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{nodeName, CreateErrorMsg("permanent UB (%llu) exceeds availUbSize (%llu)",
                                                               permanentUb, tilingData.ubSize)
                                                    .data()})),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchGradTiling::SetRailTilingData(const gert::TilingContext* context,
                                                         EngramFetchGradTilingData& tilingData,
                                                         const RailTopology& topoArg, int64_t numTokens,
                                                         uint32_t worldSize, int64_t totalRecv, int64_t hiddenDim,
                                                         int64_t gradUniqueRows, int64_t uniqueLocalEntryRows)
{
    const char* nodeName = context->GetNodeName();
    tilingData.numTokens = numTokens;
    tilingData.rankSize = worldSize; // 分轨模式下 rankSize 为 world size
    tilingData.totalRecv = totalRecv;
    tilingData.hiddenDim = hiddenDim;
    int64_t bytesPerElem = 0;
    OP_TILING_CHECK(SetRailBaseLayout(context, nodeName, tilingData, worldSize, bytesPerElem) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "SetRailBaseLayout failed."), return ge::GRAPH_FAILED);
    // ═══ 赋值拓扑字段：ranksPerSupernode 下发给 kernel，超节点数、轨道数由 tiling 与 kernel 按同一公式推导 ═══
    RailTopology topo = topoArg;
    tilingData.ranksPerSupernode = topo.ranksPerSupernode;
    uint32_t rowStride = 0;
    uint32_t batchRows = 0;
    OP_TILING_CHECK(CalcRailWinRows(nodeName, topo, tilingData, rowStride, batchRows) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CalcRailWinRows failed."), return ge::GRAPH_FAILED);
    int64_t cap = 0;
    OP_TILING_CHECK(CheckRailCollectCap(nodeName, tilingData, totalRecv, gradUniqueRows, uniqueLocalEntryRows, cap) !=
                        ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckRailCollectCap failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CalcRailCorePartition(nodeName, tilingData) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CalcRailCorePartition failed."), return ge::GRAPH_FAILED);
    uint32_t statusBytes = 0;
    uint64_t permanentUb = 0;
    OP_TILING_CHECK(
        CalcRailPermanentUb(nodeName, tilingData, rowStride, batchRows, statusBytes, permanentUb) != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(nodeName, "CalcRailPermanentUb failed."), return ge::GRAPH_FAILED);
    // ═══ unique/sort 阶段（阶段 C）的缓冲预算，与 world 无关 ═══
    UniquePoolLayout pool = CalcUniquePoolLayout(tilingData, permanentUb);
    OP_TILING_CHECK(CalcGradSubBatch(nodeName, bytesPerElem, pool, tilingData) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CalcGradSubBatch failed."), return ge::GRAPH_FAILED);
    uint64_t sortTileCalibReserve = Mc2Kernel::HCOMM_INIT_SIZE + statusBytes +
                                    static_cast<uint64_t>(batchRows) * Mc2Kernel::ROW_HEAD_BYTES +
                                    A2A_COPY_BUFFER_NUM * Mc2Kernel::A2A_COPY_HALF_BYTES;
    OP_TILING_CHECK(
        CalcSortLibTiling(nodeName, cap, sortTileCalibReserve, RAIL_SORT_CORE_DIVISOR, tilingData) != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(nodeName, "CalcSortLibTiling failed."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

int64_t EngramFetchGradTiling::RailWriterSlots(const EngramFetchGradTilingData& tilingData)
{
    return static_cast<int64_t>(tilingData.ranksPerSupernode) + tilingData.rankSize / tilingData.ranksPerSupernode;
}

ge::graphStatus EngramFetchGradTiling::CalcRailRowStride(const char* nodeName, int64_t hiddenBytes, uint32_t& rowStride)
{
    const int64_t rowStrideI64 = AlignTo(hiddenBytes + Mc2Kernel::ROW_HEAD_BYTES, Mc2Kernel::UB_ALIGN);
    OP_TILING_CHECK(rowStrideI64 > static_cast<int64_t>(UINT32_MAX),
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(nodeName, "hidden_dim",
                                                          (std::string("P=") + std::to_string(rowStrideI64) +
                                                           " (hiddenBytes=" + std::to_string(hiddenBytes) + ")")
                                                              .c_str(),
                                                          "grad row stride overflows UINT32_MAX"),
                    return ge::GRAPH_FAILED);
    rowStride = static_cast<uint32_t>(rowStrideI64);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchGradTiling::CheckRailWorkSpaceOverflow(const char* nodeName, int64_t numTokens,
                                                                  int64_t hiddenBytes, int64_t cap, int64_t hiddenDim)
{
    OP_TILING_CHECK(numTokens > 0 && hiddenBytes > INT64_MAX / numTokens,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        nodeName, "num_tokens",
                        (std::string("numTokens=") + std::to_string(numTokens) +
                         ", hiddenBytes=" + std::to_string(hiddenBytes) + "; product overflows INT64_MAX)")
                            .c_str(),
                        "workspace overflow (wsGradSorted = numTokens * hiddenBytes)"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(cap > 0 && hiddenBytes > INT64_MAX / cap,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        nodeName, "recv_local_entry",
                        (std::string("cap=") + std::to_string(cap) + ", hiddenBytes=" + std::to_string(hiddenBytes) +
                         "; product overflows INT64_MAX)")
                            .c_str(),
                        "workspace overflow"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(cap > 0 && hiddenDim > INT64_MAX / cap,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(nodeName, "recv_local_entry",
                                                          (std::string("cap=") + std::to_string(cap) + ", hiddenDim=" +
                                                           std::to_string(hiddenDim) + "; product overflows INT64_MAX)")
                                                              .c_str(),
                                                          "workspace overflow"),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

void EngramFetchGradTiling::CalcRailTransferSegs(const EngramFetchGradTilingData& tilingData, const RailTopology& topo,
                                                 uint32_t rowStride, RailWorkSpaceSegs& segs)
{
    const int64_t numTokens = tilingData.numTokens;
    const int64_t cap = tilingData.totalRecv;
    const uint32_t aivNum = tilingData.aivNum;
    const int64_t world = static_cast<int64_t>(tilingData.rankSize);
    segs.gradSorted = numTokens * static_cast<int64_t>(rowStride);
    segs.ownerSorted = AlignTo(numTokens * static_cast<int64_t>(sizeof(int32_t)), Mc2Kernel::UB_ALIGN);
    int64_t stripCap = (numTokens + aivNum - 1) / aivNum + 2;
    segs.bucketSeg = AlignTo((1 + aivNum) * static_cast<int64_t>(sizeof(int32_t)), Mc2Kernel::UB_ALIGN) +
                     static_cast<int64_t>(aivNum) * stripCap * static_cast<int64_t>(Mc2Kernel::RAIL_STRIP_ENT_BYTES) +
                     (numTokens + aivNum) * static_cast<int64_t>(Mc2Kernel::RAIL_TASK_ENT_BYTES);
    segs.bucketSeg = AlignTo(segs.bucketSeg, Mc2Kernel::UB_ALIGN);
    segs.relay = static_cast<int64_t>(tilingData.fwdCoreCnt) * static_cast<int64_t>(topo.ranksPerSupernode) *
                 static_cast<int64_t>(Mc2Kernel::RELAY_RING_SLOTS) * tilingData.batchRows * rowStride;
    int64_t relayCtlBytes =
        AlignTo(static_cast<int64_t>(tilingData.fwdCoreCnt) * static_cast<int64_t>(topo.ranksPerSupernode) *
                    static_cast<int64_t>(sizeof(int32_t)),
                Mc2Kernel::UB_ALIGN);
    segs.relayCtl = static_cast<int64_t>(Mc2Kernel::RAIL_RELAY_CTL_TABLES) * relayCtlBytes;
    segs.collectEntry = AlignTo(cap * static_cast<int64_t>(sizeof(int32_t)), Mc2Kernel::UB_ALIGN);
    segs.collectRows = cap * tilingData.hiddenBytes;
    segs.counterScratch = static_cast<int64_t>(aivNum) * Mc2Kernel::UB_ALIGN;
    segs.recvPrefix = AlignTo(world * static_cast<int64_t>(sizeof(int32_t)), Mc2Kernel::UB_ALIGN);
    segs.sendPrefix = AlignTo((world + 1) * static_cast<int64_t>(sizeof(int32_t)), Mc2Kernel::UB_ALIGN);
    segs.flagScratch = static_cast<int64_t>(Mc2Kernel::RAIL_FLAG_AREA_BYTES);
}

ge::graphStatus EngramFetchGradTiling::CalcRailSortSegs(const char* nodeName,
                                                        const EngramFetchGradTilingData& tilingData, int64_t cap,
                                                        RailWorkSpaceSegs& segs)
{
    int64_t coreArrayAligned = AlignTo(static_cast<int64_t>(tilingData.aivNum) * sizeof(int32_t), Mc2Kernel::UB_ALIGN);
    segs.segCount = coreArrayAligned;
    segs.coreStart = coreArrayAligned;
    segs.poolCtl = RailWriterSlots(tilingData) * Mc2Kernel::RecvPoolCtlBytes(tilingData.aivNum);
    OP_TILING_CHECK(
        cap > INT64_MAX / static_cast<int64_t>(sizeof(int32_t)),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(nodeName, "recv_local_entry", std::to_string(cap).c_str(),
                                              "sort companion overflow (cap > INT32_MAX; wsSortCompanion = cap * 4)"),
        return ge::GRAPH_FAILED);
    segs.sortTotal = CalcSortWorkspaceBytes(tilingData, cap);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchGradTiling::SetRailWorkSpace(gert::TilingContext* context,
                                                        const EngramFetchGradTilingData& tilingData)
{
    const char* nodeName = context->GetNodeName();
    size_t* workSpaces = context->GetWorkspaceSizes(1);
    OP_TILING_CHECK(workSpaces == nullptr,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{nodeName, "workSpaces is nullptr."})),
                    return ge::GRAPH_FAILED);

    int64_t numTokens = tilingData.numTokens;
    int64_t hiddenBytes = tilingData.hiddenBytes;
    int64_t cap = tilingData.totalRecv; // cap = recv_local_entry.dim0
    RailTopology topo = DeriveRailTopology(tilingData.ranksPerSupernode, tilingData.rankSize);
    uint32_t rowStride = 0;
    OP_TILING_CHECK(CalcRailRowStride(nodeName, hiddenBytes, rowStride) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "calc rail row stride failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        CheckRailWorkSpaceOverflow(nodeName, numTokens, hiddenBytes, cap, tilingData.hiddenDim) != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(nodeName, "check rail workspace overflow failed."), return ge::GRAPH_FAILED);

    RailWorkSpaceSegs segs;
    CalcRailTransferSegs(tilingData, topo, rowStride, segs);
    OP_TILING_CHECK(CalcRailSortSegs(nodeName, tilingData, cap, segs) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "calc rail sort segs failed."), return ge::GRAPH_FAILED);

    int64_t wsTotal = segs.gradSorted + segs.ownerSorted + segs.bucketSeg + segs.relay + segs.relayCtl +
                      segs.collectEntry + segs.collectRows + segs.counterScratch + segs.recvPrefix + segs.sendPrefix +
                      segs.flagScratch + segs.segCount + segs.coreStart + segs.poolCtl + segs.sortTotal;
    wsTotal = AlignTo(wsTotal, BUFFER_ALIGNMENT);
    wsTotal += SYSTEM_NEED_WORKSPACE;

    workSpaces[0] = static_cast<size_t>(wsTotal);
    return ge::GRAPH_SUCCESS;
}
} // namespace Mc2Tiling
