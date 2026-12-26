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
 * \file engram_fetch_rail_tiling_base.cpp
 * \brief EngramFetch 分轨模式 tiling：tilingData 与 workspace
 */

#include <string>
#include <climits>
#include <cstdint>
#include <algorithm>
#include "mc2_log.h"
#include "graph/utils/type_utils.h"
#include "register/op_def_registry.h"
#include "../../../../common/moe/op_kernel/moe_engram_window.h"
#include "engram_fetch_tiling.h"

using namespace AscendC;
using namespace ge;

namespace Mc2Tiling {

ge::graphStatus EngramFetchTiling::SetRailBaseTilingData(const gert::TilingContext* context,
                                                         EngramFetchTilingData& tilingData, int64_t numTokens,
                                                         uint32_t worldSize, int64_t totalRecv, int64_t hiddenDim,
                                                         int64_t numSfPacks)
{
    const char* nodeName = context->GetNodeName();
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    tilingData.numTokens = numTokens;
    tilingData.rankSize = worldSize;
    tilingData.totalRecv = totalRecv;
    tilingData.hiddenDim = hiddenDim;
    // 单个 rank 收到的请求数上限（流式生产池 cat 分区容量），计算公式与 kernel 一致
    auto numMaxTokensPerRankPtr = attrs->GetAttrPointer<int64_t>(ATTR_NUM_MAX_TOKENS_PER_RANK);
    // 该值后续会与 ranksPerSupernode（不超过 MAX_QP_SIZE）相乘，先校验上界，保证乘积不超出 int64 范围
    OP_TILING_CHECK(numMaxTokensPerRankPtr != nullptr &&
                        *numMaxTokensPerRankPtr > INT64_MAX / static_cast<int64_t>(Mc2Kernel::MAX_QP_SIZE),
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        nodeName, "num_max_tokens_per_rank", std::to_string(*numMaxTokensPerRankPtr).c_str(),
                        (std::string("(0, INT64_MAX/") + std::to_string(Mc2Kernel::MAX_QP_SIZE) + ")").c_str()),
                    return ge::GRAPH_FAILED);
    tilingData.numMaxTokensPerRank =
        (numMaxTokensPerRankPtr != nullptr && *numMaxTokensPerRankPtr > 0) ? *numMaxTokensPerRankPtr : totalRecv;
    tilingData.sfTableRows = 0;
    tilingData.numSfPacks = numSfPacks;

    auto numEntriesPerRankPtr = attrs->GetAttrPointer<int64_t>(ATTR_NUM_ENTRIES_PER_RANK);
    OP_CHECK_NULL_WITH_CONTEXT(context, numEntriesPerRankPtr);
    tilingData.numEntriesPerRank = static_cast<int32_t>(*numEntriesPerRankPtr);
    // entry id 必须在 int32 范围内，按 rankSize 校验
    OP_TILING_CHECK(tilingData.numEntriesPerRank < 0 ||
                        (worldSize > 0U && static_cast<int64_t>(worldSize) * tilingData.numEntriesPerRank > INT32_MAX),
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "num_entries_per_rank",
                                              std::to_string(tilingData.numEntriesPerRank).c_str(),
                                              (std::string("[0, INT32_MAX/world (world=") + std::to_string(worldSize) +
                                               ", entry id space is world-scaled)")
                                                  .c_str()),
                    return ge::GRAPH_FAILED);

    auto fetchedDesc = context->GetOutputDesc(OUT_FETCHED);
    OP_CHECK_NULL_WITH_CONTEXT(context, fetchedDesc);
    ge::DataType fetchedDtype = fetchedDesc->GetDataType();
    int64_t bytesPerElem = ge::GetSizeByDataType(fetchedDtype);
    OP_TILING_CHECK(tilingData.hiddenDim > INT64_MAX / bytesPerElem,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        nodeName, "hidden_dim", std::to_string(tilingData.hiddenDim).c_str(),
                        (std::string("hiddenDim * bytesPerElem (") + std::to_string(bytesPerElem) +
                         ") overflows INT64_MAX (hiddenBytes overflow)")
                            .c_str()),
                    return ge::GRAPH_FAILED);
    tilingData.hiddenBytes = tilingData.hiddenDim * bytesPerElem;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::SetRailSfTilingData(const gert::TilingContext* context,
                                                       EngramFetchTilingData& tilingData, int64_t numSfPacks,
                                                       const RailTopology& topo)
{
    const char* nodeName = context->GetNodeName();
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    if (numSfPacks > 0) {
        auto fetchedSfDesc = context->GetOutputDesc(OUT_FETCHED_SF);
        OP_CHECK_NULL_WITH_CONTEXT(context, fetchedSfDesc);
        tilingData.sfElemSize = ge::GetSizeByDataType(fetchedSfDesc->GetDataType());
        OP_TILING_CHECK(tilingData.sfElemSize <= 0 || numSfPacks > INT64_MAX / tilingData.sfElemSize,
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                            nodeName, "fetched_sf",
                            (std::string("numSfPacks=") + std::to_string(numSfPacks) +
                             ", sfElemSize=" + std::to_string(tilingData.sfElemSize))
                                .c_str(),
                            "invalid sf row size (numSfPacks * sfElemSize overflows INT64_MAX or sfElemSize <= 0)"),
                        return ge::GRAPH_FAILED);
    } else {
        tilingData.sfElemSize = 0;
    }

    auto commBufferSizePtr = attrs->GetAttrPointer<int64_t>(ATTR_COMM_BUFFER_SIZE);
    tilingData.commBufferSize = *commBufferSizePtr;

    tilingData.ranksPerSupernode = topo.ranksPerSupernode;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CalcRailRowStride(const gert::TilingContext* context,
                                                     const EngramFetchTilingData& tilingData, int64_t numSfPacks,
                                                     RailTilingCtx& ctx)
{
    const char* nodeName = context->GetNodeName();

    // sfOff 对齐后，S 核拼块时 UB 侧数据保持 32B 对齐
    ctx.sfBytes = numSfPacks * tilingData.sfElemSize;
    const int64_t sfOff = AlignTo(tilingData.hiddenBytes, Mc2Kernel::UB_ALIGN);
    ctx.rowStrideReq = Mc2Kernel::UB_ALIGN; // 请求行行距固定 32B
    ctx.rowStrideResp = AlignTo(Mc2Kernel::ROW_HEAD_BYTES + sfOff + ctx.sfBytes, Mc2Kernel::UB_ALIGN);
    OP_TILING_CHECK(ctx.rowStrideResp > UINT32_MAX,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(nodeName, "hidden_dim",
                                                          (std::string("P_resp=") + std::to_string(ctx.rowStrideResp) +
                                                           " (hiddenBytes=" + std::to_string(tilingData.hiddenBytes) +
                                                           ", sfBytes=" + std::to_string(ctx.sfBytes) + ")")
                                                              .c_str(),
                                                          "resp row stride overflows UINT32_MAX"),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckRailWinBudget(const gert::TilingContext* context,
                                                      const EngramFetchTilingData& tilingData, RailTilingCtx& ctx)
{
    const char* nodeName = context->GetNodeName();

    ctx.headBudget = static_cast<int64_t>(ctx.topo.winHead) +
                     Mc2Kernel::RAIL_FAMILY_NUM * static_cast<int64_t>(ctx.topo.areas) * Mc2Kernel::RECV_AREA_HEAD;
    OP_TILING_CHECK(tilingData.commBufferSize <= ctx.headBudget,
                    OP_LOGE_FOR_INVALID_VALUE(
                        nodeName, "comm_buffer_size", std::to_string(tilingData.commBufferSize).c_str(),
                        (std::string("> winHead + ") + std::to_string(Mc2Kernel::RAIL_FAMILY_NUM) + "*areas*" +
                         std::to_string(Mc2Kernel::RECV_AREA_HEAD) + " (winHead=" + std::to_string(ctx.topo.winHead) +
                         ", areas=" + std::to_string(ctx.topo.areas) + "; WIN budget too small)")
                            .c_str()),
                    return ge::GRAPH_FAILED);
    ctx.perDestBytes = static_cast<int64_t>(ctx.topo.areas) * (ctx.rowStrideReq + ctx.rowStrideResp);
    ctx.nFit = (tilingData.commBufferSize - ctx.headBudget) / ctx.perDestBytes;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::SetRailBatchRows(const gert::TilingContext* context,
                                                    EngramFetchTilingData& tilingData, const RailTilingCtx& ctx)
{
    const char* nodeName = context->GetNodeName();

    // 每批行数 = min(MAX_BLOCK_LEN_BYTES / 行距, N / 2)，MAX_BLOCK_LEN_BYTES 与 kernel 共用
    constexpr int64_t BATCH_BLOCK_BYTES = static_cast<int64_t>(Mc2Kernel::MAX_BLOCK_LEN_BYTES);
    // 行距超过 MAX_BLOCK_LEN_BYTES 时单行无法搬运，直接报错
    OP_TILING_CHECK(ctx.rowStrideResp > BATCH_BLOCK_BYTES,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        nodeName, "hidden_dim",
                        (std::string("P_resp=") + std::to_string(ctx.rowStrideResp) + " (hiddenBytes=" +
                         std::to_string(tilingData.hiddenBytes) + ", sfBytes=" + std::to_string(ctx.sfBytes) +
                         ", budget=" + std::to_string(BATCH_BLOCK_BYTES) + ")")
                            .c_str(),
                        "resp row stride exceeds the batch block budget (blockLen uint16, single row not movable)"),
                    return ge::GRAPH_FAILED);
    int64_t batchRespCap = BATCH_BLOCK_BYTES / ctx.rowStrideResp;
    if (batchRespCap < 1LL) {
        batchRespCap = 1LL;
    }
    OP_TILING_CHECK(
        ctx.nFit < Mc2Kernel::RAIL_FAMILY_NUM * batchRespCap,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            nodeName, "comm_buffer_size", std::to_string(tilingData.commBufferSize).c_str(),
            (std::string("N=") + std::to_string(ctx.nFit) + " < " + std::to_string(Mc2Kernel::RAIL_FAMILY_NUM) +
             "*batchRowsResp=" + std::to_string(batchRespCap) + " (P_req=" + std::to_string(ctx.rowStrideReq) +
             ", P_resp=" + std::to_string(ctx.rowStrideResp) + "; buffer too small or row too large)")
                .c_str()),
        return ge::GRAPH_FAILED);
    uint32_t numRows = static_cast<uint32_t>(ctx.nFit);
    const int64_t rowsPerFamily = static_cast<int64_t>(numRows) / Mc2Kernel::RAIL_FAMILY_NUM;
    uint32_t batchRowsResp = static_cast<uint32_t>((batchRespCap < rowsPerFamily) ? batchRespCap : rowsPerFamily);
    int64_t batchReqCap = BATCH_BLOCK_BYTES / ctx.rowStrideReq;
    uint32_t batchRowsReq = static_cast<uint32_t>((batchReqCap < rowsPerFamily) ? batchReqCap : rowsPerFamily);
    if (batchRowsReq < 1U) {
        batchRowsReq = 1U;
    }
    if (batchRowsResp < 1U) {
        batchRowsResp = 1U;
    }
    tilingData.numRows = numRows;
    tilingData.batchRowsReq = batchRowsReq;
    tilingData.batchRowsResp = batchRowsResp;

    return ge::GRAPH_SUCCESS;
}

void EngramFetchTiling::CalcRailUbSegments(const EngramFetchTilingData& tilingData, RailTilingCtx& ctx)
{
    ctx.rowBlockBytes =
        static_cast<uint32_t>(std::max<uint64_t>(static_cast<uint64_t>(tilingData.batchRowsReq) * ctx.rowStrideReq,
                                                 static_cast<uint64_t>(tilingData.batchRowsResp) * ctx.rowStrideResp));
    uint32_t tempBytes = 0;
    CalcRailStatusTempBytes(tilingData.aivNum, ctx.statusBytes, tempBytes);
    ctx.tempBytes = tempBytes;
    ctx.indicesBytes = Mc2Kernel::IDX_BUF_BYTES;
    ctx.flowBytes = static_cast<uint32_t>(
        AlignTo(2LL * static_cast<int64_t>(ctx.topo.ranksPerSupernode) * sizeof(int32_t), Mc2Kernel::UB_ALIGN));
}

ge::graphStatus EngramFetchTiling::CheckRailUbBudget(const gert::TilingContext* context,
                                                     const EngramFetchTilingData& tilingData, const RailTilingCtx& ctx)
{
    const char* nodeName = context->GetNodeName();

    uint32_t sDests = ctx.topo.ranksPerSupernode + ctx.topo.supernodeCnt;
    uint32_t sCnt = (tilingData.sendCoreCnt > 0U) ? tilingData.sendCoreCnt : 1U;
    uint32_t fCnt = (tilingData.fwdCoreCnt > 0U) ? tilingData.fwdCoreCnt : 1U;
    uint32_t myDests = (sDests + sCnt - 1U) / sCnt;
    uint64_t sFlowInts = (SFLOW_SEG_LOCAL_CNT + 1ULL) * myDests + SFLOW_SEG_DOUBLED_BLOCKS * myDests * fCnt;
    uint32_t sFlowBytes =
        static_cast<uint32_t>(AlignTo(static_cast<int64_t>(sFlowInts) * sizeof(int32_t), Mc2Kernel::UB_ALIGN));
    const uint64_t creditSpinBytes = Mc2Kernel::UB_ALIGN;  // 信用读自旋缓冲
    const uint64_t cursorBytes = 2U * Mc2Kernel::UB_ALIGN; // 读池游标
    constexpr uint64_t producerBufBytes = 8U * 1024U;      // 流式生产者缓冲（对应 kernel 的 producerBuf_）
    uint64_t permanentUb = Mc2Kernel::HCOMM_INIT_SIZE + ctx.statusBytes + ctx.tempBytes + ctx.indicesBytes +
                           creditSpinBytes + Mc2Kernel::RECV_AREA_HEAD + static_cast<uint64_t>(ctx.rowBlockBytes) +
                           static_cast<uint64_t>(ctx.flowBytes) + static_cast<uint64_t>(sFlowBytes) + cursorBytes +
                           producerBufBytes;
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

ge::graphStatus EngramFetchTiling::SetRailTilingData(const gert::TilingContext* context,
                                                     EngramFetchTilingData& tilingData, const RailTopology& topoArg,
                                                     int64_t numTokens, uint32_t worldSize, int64_t totalRecv,
                                                     int64_t hiddenDim, int64_t numSfPacks)
{
    const char* nodeName = context->GetNodeName();
    RailTilingCtx ctx;
    ctx.topo = topoArg;

    OP_TILING_CHECK(SetRailBaseTilingData(context, tilingData, numTokens, worldSize, totalRecv, hiddenDim,
                                          numSfPacks) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "SetRailBaseTilingData failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(SetRailSfTilingData(context, tilingData, numSfPacks, ctx.topo) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "SetRailSfTilingData failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CalcRailRowStride(context, tilingData, numSfPacks, ctx) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CalcRailRowStride failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRailWinBudget(context, tilingData, ctx) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckRailWinBudget failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(SetRailBatchRows(context, tilingData, ctx) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "SetRailBatchRows failed."), return ge::GRAPH_FAILED);

    int64_t cap = totalRecv;
    OP_TILING_CHECK(cap < 0 || cap > INT64_MAX / 8,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(nodeName, "recv_local_entry", std::to_string(cap).c_str(),
                                                          "collect cap overflow (cap < 0 or cap > INT64_MAX/8)"),
                    return ge::GRAPH_FAILED);

    SetRailRelayRingMult(tilingData, ctx);
    CalcRailUbSegments(tilingData, ctx);
    OP_TILING_CHECK(CheckRailUbBudget(context, tilingData, ctx) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckRailUbBudget failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(SetSortLibTilingData(context, tilingData) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "SetSortLibTilingData failed."), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

void EngramFetchTiling::SetRailRelayRingMult(EngramFetchTilingData& tilingData, const RailTilingCtx& ctx)
{
    constexpr uint32_t kRelayMultMax = Mc2Kernel::RELAY_RING_MULT_MAX;
    constexpr uint32_t kRelayMultMin = Mc2Kernel::RELAY_RING_MULT_MIN;
    constexpr int64_t kRelayTotalBudgetBytes = 512LL * 1024LL * 1024LL;
    const int64_t ringStride =
        std::max<int64_t>(tilingData.batchRowsReq * ctx.rowStrideReq, tilingData.batchRowsResp * ctx.rowStrideResp);
    const int64_t streams =
        static_cast<int64_t>(tilingData.fwdCoreCnt) * static_cast<int64_t>(ctx.topo.ranksPerSupernode);
    uint32_t mult = kRelayMultMax;
    while (mult > kRelayMultMin && streams * static_cast<int64_t>(mult) * ringStride > kRelayTotalBudgetBytes) {
        --mult;
    }
    tilingData.relayRingMult = mult;
}

ge::graphStatus EngramFetchTiling::PrepareRailWorkspace(const gert::TilingContext* context,
                                                        const EngramFetchTilingData& tilingData, RailWorkspaceCtx& ws)
{
    const char* nodeName = context->GetNodeName();
    ws.world = static_cast<int64_t>(tilingData.rankSize);
    ws.numTokens = tilingData.numTokens;
    ws.aivNum = (tilingData.aivNum > 0U) ? tilingData.aivNum : 1U;
    ws.cap = tilingData.totalRecv; // cap = recv_local_entry.dim0
    RailTopology topo = DeriveRailTopology(tilingData.ranksPerSupernode, tilingData.rankSize);
    const int64_t sfBytes = tilingData.numSfPacks * tilingData.sfElemSize;
    const int64_t sfOff = AlignTo(tilingData.hiddenBytes, Mc2Kernel::UB_ALIGN);
    const int64_t rowStrideReq = Mc2Kernel::UB_ALIGN;
    const int64_t rowStrideResp = AlignTo(Mc2Kernel::ROW_HEAD_BYTES + sfOff + sfBytes, Mc2Kernel::UB_ALIGN);
    ws.ringStride = std::max(tilingData.batchRowsReq * rowStrideReq, tilingData.batchRowsResp * rowStrideResp);
    ws.slots = static_cast<int64_t>(topo.ranksPerSupernode); // F 暂存环只按 owner 槽数分配
    ws.ranksPerSupernode = static_cast<int64_t>(topo.ranksPerSupernode);
    ws.supernodeCnt = static_cast<int64_t>(topo.supernodeCnt);

    OP_TILING_CHECK(ws.numTokens > 0 && ws.numTokens > INT64_MAX / 4,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(nodeName, "num_tokens", std::to_string(ws.numTokens).c_str(),
                                                          "workspace overflow (numTokens > INT64_MAX/4)"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(ws.cap > 0 && ws.cap > INT64_MAX / 8,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(nodeName, "recv_local_entry", std::to_string(ws.cap).c_str(),
                                                          "workspace overflow (cap > INT64_MAX/8)"),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

int64_t EngramFetchTiling::CalcRailWorkspaceSegs(const EngramFetchTilingData& tilingData, const RailWorkspaceCtx& ws)
{
    const int64_t world = ws.world;
    const int64_t numTokens = ws.numTokens;
    const uint32_t aivNum = ws.aivNum;
    const int64_t cap = ws.cap;
    const int64_t slots = ws.slots;
    const int64_t ringStride = ws.ringStride;
    const int64_t ranksPerSupernode = ws.ranksPerSupernode;
    const int64_t supernodeCnt = ws.supernodeCnt;
    int64_t wsSortedIndices = AlignTo(numTokens * Mc2Kernel::RAIL_I32_BYTES, Mc2Kernel::UB_ALIGN);
    int64_t wsSrcSorted = AlignTo(cap * Mc2Kernel::RAIL_I32_BYTES, Mc2Kernel::UB_ALIGN);
    int64_t wsRecvToken = AlignTo(cap * Mc2Kernel::RAIL_I32_BYTES, Mc2Kernel::UB_ALIGN);
    int64_t stripCap = (numTokens > world ? numTokens : world) / aivNum + 2;
    int64_t wsBucketSeg = AlignTo((1 + aivNum) * Mc2Kernel::RAIL_I32_BYTES, Mc2Kernel::UB_ALIGN) +
                          static_cast<int64_t>(aivNum) * stripCap * Mc2Kernel::RAIL_STRIP_ENT_BYTES +
                          (numTokens + aivNum) * Mc2Kernel::RAIL_TASK_ENT_BYTES;
    wsBucketSeg = AlignTo(wsBucketSeg, Mc2Kernel::UB_ALIGN);
    const uint32_t relayRingMult = (tilingData.relayRingMult >= Mc2Kernel::RELAY_RING_MULT_MIN) ?
                                       tilingData.relayRingMult :
                                       Mc2Kernel::RELAY_RING_MULT_MIN;
    int64_t wsRelay = static_cast<int64_t>(tilingData.fwdCoreCnt) * slots * relayRingMult * ringStride;
    int64_t relayCtlBytes =
        AlignTo(static_cast<int64_t>(tilingData.fwdCoreCnt) * slots * sizeof(int32_t), Mc2Kernel::UB_ALIGN);
    int64_t wsRelayCtl = Mc2Kernel::RAIL_RELAY_CTL_TABLES * relayCtlBytes;
    int64_t wsParallelRead =
        AlignTo(static_cast<int64_t>(tilingData.fwdCoreCnt) * sizeof(int32_t), Mc2Kernel::UB_ALIGN);
    wsParallelRead += AlignTo(static_cast<int64_t>(aivNum) * sizeof(int32_t), Mc2Kernel::UB_ALIGN);
    int64_t wsSStage = static_cast<int64_t>(tilingData.sendCoreCnt) * Mc2Kernel::S_STAGE_SLOTS * ringStride;
    {
        int64_t railPool = (numTokens + static_cast<int64_t>(tilingData.batchRowsResp) - 1) /
                               static_cast<int64_t>(tilingData.batchRowsResp) +
                           supernodeCnt;
        const int64_t stride = (ringStride > 0) ? ringStride : 1;
        const int64_t capBlocks = RAIL_POOL_BUDGET / stride;
        if (railPool > capBlocks) {
            railPool = capBlocks;
        }
        if (railPool < 1) {
            railPool = 1;
        }
        wsSStage += railPool * ringStride + AlignTo(railPool * sizeof(int32_t), Mc2Kernel::UB_ALIGN);
    }
    const int64_t collectCap = (cap > 0) ? cap : 1;
    int64_t wsCollect = AlignTo(static_cast<int64_t>(aivNum) * collectCap * Mc2Kernel::UB_ALIGN, Mc2Kernel::UB_ALIGN);
    int64_t wsHistBase = AlignTo(static_cast<int64_t>(aivNum) * world * sizeof(int32_t), Mc2Kernel::UB_ALIGN);
    int64_t wsSrcArrive = AlignTo(world * sizeof(int32_t), Mc2Kernel::UB_ALIGN);
    int64_t wsRecvPrefix = AlignTo((world + 1) * sizeof(int32_t), Mc2Kernel::UB_ALIGN);
    int64_t wsSendPrefix = AlignTo((world + 1) * sizeof(int32_t), Mc2Kernel::UB_ALIGN);
    uint32_t sCoreCnt = (tilingData.sendCoreCnt > 0U) ? tilingData.sendCoreCnt : 1U;
    uint32_t railDests = static_cast<uint32_t>(supernodeCnt + ranksPerSupernode);
    uint32_t maxSDests = (railDests + sCoreCnt - 1U) / sCoreCnt;
    int64_t wsCounterScratch = static_cast<int64_t>(aivNum) * Mc2Kernel::UB_ALIGN +
                               static_cast<int64_t>(sCoreCnt) * static_cast<int64_t>(maxSDests) * Mc2Kernel::UB_ALIGN;
    const int64_t coreArrayAligned = AlignTo(static_cast<int64_t>(aivNum) * sizeof(int32_t), Mc2Kernel::UB_ALIGN);
    const int64_t wsSegCount = coreArrayAligned;
    const int64_t wsCoreStart = coreArrayAligned;
    int64_t wsStreamPool = 0;
    {
        const int64_t tilingAivNum = static_cast<int64_t>(aivNum);
        const int64_t tilingSendCoreCnt =
            (tilingData.sendCoreCnt > 0U) ? static_cast<int64_t>(tilingData.sendCoreCnt) : 1;
        const int64_t tilingFwdCoreCnt = (tilingData.fwdCoreCnt > 0U) ? static_cast<int64_t>(tilingData.fwdCoreCnt) : 1;
        const int64_t ownerCoreCnt = tilingAivNum - tilingSendCoreCnt - tilingFwdCoreCnt;
        int64_t cats = (ranksPerSupernode - 1) + (supernodeCnt - 1);
        if (cats < 0) {
            cats = 0;
        }
        int64_t senders = (tilingSendCoreCnt < ranksPerSupernode + supernodeCnt) ? tilingSendCoreCnt :
                                                                                   ranksPerSupernode + supernodeCnt;
        int64_t relayExcl = (supernodeCnt < tilingFwdCoreCnt) ? supernodeCnt : tilingFwdCoreCnt;
        int64_t oColl = (ranksPerSupernode < ownerCoreCnt) ? ranksPerSupernode : ownerCoreCnt;
        if (oColl < 0) {
            oColl = 0;
        }
        int64_t producerCandidateCnt = tilingAivNum - senders - relayExcl - oColl;
        if (producerCandidateCnt < 0) {
            producerCandidateCnt = 0;
        }
        constexpr int64_t producerCap = Mc2Kernel::PRODUCER_CAP;
        constexpr int64_t producerBufInts = Mc2Kernel::PRODUCER_BUF_INTS;
        constexpr int64_t producerBufMargin = Mc2Kernel::PRODUCER_BUF_MARGIN;
        int64_t producerCnt = (producerCandidateCnt > producerCap) ? producerCap : producerCandidateCnt;
        const int64_t batch = (tilingData.batchRowsResp > 0U) ? static_cast<int64_t>(tilingData.batchRowsResp) : 1;
        constexpr int64_t waveChunkRows = Mc2Kernel::WAVE_CHUNK_ROWS;
        int64_t boundBlocks = 0;
        if (producerCnt > 0 && cats > 0) {
            int64_t flushRows = (producerBufInts - Mc2Kernel::PRODUCER_CTL_ARRAYS * cats - aivNum - producerBufMargin) /
                                (Mc2Kernel::PRODUCER_BANK_ARRAYS * cats);
            if (flushRows > batch) {
                flushRows = batch;
            }
            if (flushRows < 1) {
                flushRows = 1;
            }
            const int64_t maxTokensPerRank =
                (tilingData.numMaxTokensPerRank > 0) ? tilingData.numMaxTokensPerRank : cap;
            for (int64_t c = 0; c < cats; ++c) {
                const int64_t catCap =
                    (c < ranksPerSupernode - 1) ? maxTokensPerRank : ranksPerSupernode * maxTokensPerRank;
                const int64_t rowsBound = ((catCap < cap) ? catCap : cap) + batch;
                const int64_t segSlack = waveChunkRows * ((c < ranksPerSupernode - 1) ? 1 : ranksPerSupernode);
                const int64_t rowsPerProducer = rowsBound / producerCnt + segSlack;
                const int64_t maxK = (rowsPerProducer + flushRows - 1) / flushRows + 1;
                boundBlocks += maxK * producerCnt + CAT_REGION_MARGIN_BLOCKS;
            }
        }
        const int64_t stride = (ws.ringStride > 0) ? ws.ringStride : 1;
        int64_t pool = boundBlocks;
        if (pool > STREAM_POOL_BUDGET / stride) {
            pool = STREAM_POOL_BUDGET / stride;
        }
        if (pool < 1) {
            pool = 1;
        }
        int64_t ctlInts = Mc2Kernel::STREAM_CTL_PER_CORE_ARRAYS * static_cast<int64_t>(aivNum) +
                          producerCnt * (cats + Mc2Kernel::STREAM_CTL_PER_PRODUCER_TAILS);
        wsStreamPool = static_cast<int64_t>(pool) * ws.ringStride +
                       AlignTo(pool * sizeof(int32_t), Mc2Kernel::UB_ALIGN) +
                       AlignTo(ctlInts * sizeof(int32_t), Mc2Kernel::UB_ALIGN);
    }
    return wsSortedIndices + wsSrcSorted + wsRecvToken + wsBucketSeg + wsRelay + wsRelayCtl + wsParallelRead +
           wsSStage + wsCollect + wsHistBase + wsSrcArrive + wsRecvPrefix + wsSendPrefix + wsCounterScratch +
           wsSegCount + wsCoreStart + wsStreamPool;
}

int64_t EngramFetchTiling::CalcRailSortWorkspace(const EngramFetchTilingData& tilingData, int64_t numTokens)
{
    return CalcRadixSortSegsBytes(tilingData.sortTileCount, tilingData.sortNumTileData, numTokens);
}

ge::graphStatus EngramFetchTiling::SetRailWorkSpace(gert::TilingContext* context,
                                                    const EngramFetchTilingData& tilingData)
{
    const char* nodeName = context->GetNodeName();
    size_t* workSpaces = context->GetWorkspaceSizes(1);
    OP_TILING_CHECK(workSpaces == nullptr,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{nodeName, "workSpaces is nullptr."})),
                    return ge::GRAPH_FAILED);

    RailWorkspaceCtx ws;
    OP_TILING_CHECK(PrepareRailWorkspace(context, tilingData, ws) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "PrepareRailWorkspace failed."), return ge::GRAPH_FAILED);
    int64_t wsTotal = CalcRailWorkspaceSegs(tilingData, ws) + CalcRailSortWorkspace(tilingData, ws.numTokens);
    wsTotal = AlignTo(wsTotal, BUFFER_ALIGNMENT);
    wsTotal += SYSTEM_NEED_WORKSPACE;

    workSpaces[0] = static_cast<size_t>(wsTotal);
    return ge::GRAPH_SUCCESS;
}
} // namespace Mc2Tiling
