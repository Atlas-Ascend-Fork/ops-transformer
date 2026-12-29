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
 * \file engram_fetch_tiling_base.cpp
 * \brief EngramFetch tiling：平台信息、tilingData、workspace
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

constexpr int64_t UB_ALIGN = 32;

constexpr int64_t TILE_BYTES_INFER_MAX = 24 * 1024;

void EngramFetchTiling::PrintEngramFetchTilingData(const EngramFetchTilingData* tilingData, const char* nodeName)
{
    OP_TILING_CHECK(tilingData == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "tilingData"), return);

    OP_LOGD(nodeName, "========== EngramFetchTilingData ==========");
    OP_LOGD(nodeName, "numTokens is %ld", tilingData->numTokens);
    OP_LOGD(nodeName, "numEntriesPerRank is %d", tilingData->numEntriesPerRank);
    OP_LOGD(nodeName, "hiddenDim is %ld", tilingData->hiddenDim);
    OP_LOGD(nodeName, "hiddenBytes is %ld", tilingData->hiddenBytes);
    OP_LOGD(nodeName, "aivNum is %u", tilingData->aivNum);
    OP_LOGD(nodeName, "rankSize is %u", tilingData->rankSize);
    OP_LOGD(nodeName, "numMaxTokensPerRank is %ld", tilingData->numMaxTokensPerRank);
    OP_LOGD(nodeName, "totalRecv is %ld", tilingData->totalRecv);
    OP_LOGD(nodeName, "commBufferSize is %ld", tilingData->commBufferSize);
    OP_LOGD(nodeName, "sortNumTileData is %u", tilingData->sortNumTileData);
    OP_LOGD(nodeName, "sortTileCount is %u", tilingData->sortTileCount);
    OP_LOGD(nodeName, "sortTmpUbSize is %u", tilingData->sortTmpUbSize);
}

ge::graphStatus EngramFetchTiling::SetPlatformInfo(gert::TilingContext* context, EngramFetchTilingData& tilingData,
                                                   bool isTraining)
{
    const char* nodeName = context->GetNodeName();

    auto platformInfo = context->GetPlatformInfo();
    OPS_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    uint32_t aicNum = ascendcPlatform.GetCoreNumAic();
    OP_TILING_CHECK(
        aivNum == 0,
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{nodeName, CreateErrorMsg("aivNum must be > 0, got %u", aivNum).data()})),
        return ge::GRAPH_FAILED);
    uint32_t numBlocks = ascendcPlatform.CalcTschBlockDim(aivNum, 0, aivNum);
    constexpr uint32_t minTrainingCores = Mc2Kernel::EngramWindow::FETCH_MIN_AIV_CORES;
    OP_TILING_CHECK(isTraining && (aivNum < minTrainingCores || numBlocks < minTrainingCores),
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        nodeName, "AIV core count",
                        ("aivNum=" + std::to_string(aivNum) + ", blockDim=" + std::to_string(numBlocks)).c_str(),
                        ("EngramFetch training requires at least " + std::to_string(minTrainingCores) +
                         " AIV cores for concurrent sending and receiving")
                            .c_str()),
                    return ge::GRAPH_FAILED);
    context->SetBlockDim(numBlocks);
    tilingData.aivNum = aivNum;
    OP_LOGD(nodeName, "aicNum=%u, aivNum=%u, numBlocks=%u", aicNum, aivNum, numBlocks);

    if (isTraining) {
        // 训练模式 kernel 内借用 SortLib（SIMT）做收端全局排序，须预留 SIMT dcache
        uint64_t ubSize = 0;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
        int64_t availUbSize = static_cast<int64_t>(ubSize) - SIMT_DCACHE_SIZE;
        OP_TILING_CHECK(availUbSize <= 0,
                        REPORT_PREDEFINED_ERR_MSG(
                            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
                            (std::vector<const char*>{
                                nodeName, CreateErrorMsg("availUbSize(%lld) <= 0, ubSize=%llu, SIMT_DCACHE_SIZE=%lld",
                                                         availUbSize, ubSize, SIMT_DCACHE_SIZE)
                                              .data()})),
                        return ge::GRAPH_FAILED);
        auto ret = context->SetLocalMemorySize(static_cast<size_t>(availUbSize));
        OP_TILING_CHECK(
            ret != ge::GRAPH_SUCCESS,
            REPORT_PREDEFINED_ERR_MSG(
                "EZ1008", (std::vector<const char*>{"opName", "reason"}),
                (std::vector<const char*>{
                    nodeName, CreateErrorMsg("SetLocalMemorySize failed, availUbSize=%lld", availUbSize).data()})),
            return ge::GRAPH_FAILED);
        OP_LOGD(nodeName, "SetLocalMemorySize: ubSize=%llu, availUbSize=%lld", ubSize, availUbSize);
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::SetCommonTilingData(const gert::TilingContext* context,
                                                       EngramFetchTilingData& tilingData, int64_t numTokens)
{
    const char* nodeName = context->GetNodeName();
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    tilingData.numTokens = numTokens;
    tilingData.rankSize = 0;
    tilingData.numMaxTokensPerRank = 0;
    tilingData.totalRecv = 0;
    tilingData.commBufferSize = 0;
    tilingData.sfTableRows = 0;
    tilingData.numSfPacks = 0;
    tilingData.sfElemSize = 0;
    tilingData.sortNumTileData = 0;
    tilingData.sortTileCount = 0;
    tilingData.sortTmpUbSize = 0;

    auto hiddenSizePtr = attrs->GetAttrPointer<int64_t>(ATTR_HIDDEN_SIZE);
    OP_CHECK_NULL_WITH_CONTEXT(context, hiddenSizePtr);
    tilingData.hiddenDim = *hiddenSizePtr;

    auto numEntriesPerRankPtr = attrs->GetAttrPointer<int64_t>(ATTR_NUM_ENTRIES_PER_RANK);
    OP_CHECK_NULL_WITH_CONTEXT(context, numEntriesPerRankPtr);
    tilingData.numEntriesPerRank = static_cast<int32_t>(*numEntriesPerRankPtr);

    auto fetchedDesc = context->GetOutputDesc(OUT_FETCHED);
    OP_CHECK_NULL_WITH_CONTEXT(context, fetchedDesc);
    ge::DataType fetchedDtype = fetchedDesc->GetDataType();
    int64_t hiddenDim = tilingData.hiddenDim;
    int64_t bytesPerElem = ge::GetSizeByDataType(fetchedDtype);
    OP_TILING_CHECK(hiddenDim > INT64_MAX / bytesPerElem,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        nodeName, "hiddenBytes", "invalid",
                        CreateErrorMsg("hiddenBytes overflow: hiddenDim=%ld * bytesPerElem=%ld exceeds INT64_MAX",
                                       hiddenDim, bytesPerElem)
                            .data()),
                    return ge::GRAPH_FAILED);
    tilingData.hiddenBytes = hiddenDim * bytesPerElem;
    OP_TILING_CHECK(tilingData.hiddenBytes > UINT32_MAX,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "hiddenBytes=%ld exceeds UINT32_MAX", tilingData.hiddenBytes),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::SetSfPacksTilingData(const gert::TilingContext* context,
                                                        EngramFetchTilingData& tilingData)
{
    auto fetchedSfDesc = context->GetOutputDesc(OUT_FETCHED_SF);
    if (fetchedSfDesc != nullptr) {
        const gert::StorageShape* fetchedSfShape = context->GetOutputShape(OUT_FETCHED_SF);
        if (fetchedSfShape != nullptr && fetchedSfShape->GetStorageShape().GetDimNum() == DIM_TWO) {
            tilingData.numSfPacks = fetchedSfShape->GetStorageShape().GetDim(1);
        }
        ge::DataType sfDtype = fetchedSfDesc->GetDataType();
        tilingData.sfElemSize = ge::GetSizeByDataType(sfDtype);
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckSfRowSize(const gert::TilingContext* context,
                                                  const EngramFetchTilingData& tilingData, bool isTraining)
{
    const char* nodeName = context->GetNodeName();

    if (tilingData.numSfPacks != 0) {
        OP_TILING_CHECK(tilingData.numSfPacks < 0 || tilingData.sfElemSize <= 0 ||
                            tilingData.numSfPacks > INT64_MAX / tilingData.sfElemSize,
                        REPORT_PREDEFINED_ERR_MSG(
                            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
                            (std::vector<const char*>{
                                nodeName, CreateErrorMsg("invalid sf row size: numSfPacks=%ld, sfElemSize=%ld",
                                                         tilingData.numSfPacks, tilingData.sfElemSize)
                                              .data()})),
                        return ge::GRAPH_FAILED);
        if (!isTraining) {
            const int64_t sfBytes = tilingData.numSfPacks * tilingData.sfElemSize;
            int64_t relayTileBytes = AlignTo(tilingData.hiddenBytes, UB_ALIGN);
            if (relayTileBytes > TILE_BYTES_INFER_MAX) {
                relayTileBytes = TILE_BYTES_INFER_MAX;
            }
            OP_TILING_CHECK(
                sfBytes > relayTileBytes,
                REPORT_PREDEFINED_ERR_MSG(
                    "EZ1008", (std::vector<const char*>{"opName", "reason"}),
                    (std::vector<const char*>{
                        nodeName,
                        CreateErrorMsg("inference sf row size %ld exceeds relay tile bytes %ld; numSfPacks=%ld, "
                                       "sfElemSize=%ld, hiddenBytes=%ld",
                                       sfBytes, relayTileBytes, tilingData.numSfPacks, tilingData.sfElemSize,
                                       tilingData.hiddenBytes)
                            .data()})),
                return ge::GRAPH_FAILED);
        } else {
            // 训练模式下行宽按 uint32 计算并对齐，超过 UINT32_MAX 会在 kernel 中回绕，这里提前报错
            const int64_t sfBytes = tilingData.numSfPacks * tilingData.sfElemSize;
            OP_TILING_CHECK(AlignTo(tilingData.hiddenBytes, UB_ALIGN) + AlignTo(sfBytes, UB_ALIGN) >
                                static_cast<int64_t>(UINT32_MAX),
                            REPORT_PREDEFINED_ERR_MSG(
                                "EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                (std::vector<const char*>{
                                    nodeName, CreateErrorMsg("training row size hiddenBytes=%ld + sfBytes=%ld exceeds "
                                                             "UINT32_MAX after align; "
                                                             "numSfPacks=%ld, sfElemSize=%ld",
                                                             tilingData.hiddenBytes, sfBytes, tilingData.numSfPacks,
                                                             tilingData.sfElemSize)
                                                  .data()})),
                            return ge::GRAPH_FAILED);
        }
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::SetUbSizeTilingData(const gert::TilingContext* context,
                                                       EngramFetchTilingData& tilingData, bool isTraining)
{
    const char* nodeName = context->GetNodeName();
    auto platformInfo = context->GetPlatformInfo();
    OPS_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_TILING_CHECK(ubSize == 0,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{nodeName, "ubSize must be > 0"})),
                    return ge::GRAPH_FAILED);
    if (isTraining) {
        OP_TILING_CHECK(
            static_cast<int64_t>(ubSize) <= SIMT_DCACHE_SIZE,
            REPORT_PREDEFINED_ERR_MSG(
                "EZ1008", (std::vector<const char*>{"opName", "reason"}),
                (std::vector<const char*>{
                    nodeName,
                    CreateErrorMsg("ubSize(%llu) <= SIMT_DCACHE_SIZE(%lld)", ubSize, SIMT_DCACHE_SIZE).data()})),
            return ge::GRAPH_FAILED);
        ubSize -= SIMT_DCACHE_SIZE;
    }
    tilingData.ubSize = ubSize;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::SetTrainingTilingData(const gert::TilingContext* context,
                                                         EngramFetchTilingData& tilingData)
{
    const char* nodeName = context->GetNodeName();
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    const auto* recvCountsShape = context->GetOutputShape(OUT_RECV_COUNTS);
    OP_CHECK_NULL_WITH_CONTEXT(context, recvCountsShape);
    tilingData.rankSize = static_cast<uint32_t>(recvCountsShape->GetStorageShape().GetDim(0));
    // Tiling无法读取设备通信上下文中的共享标志，多rank按共享路径预留批缓冲，Kernel按实际标志分配。
    const auto plan = Mc2Kernel::EngramWindow::PlanFetchUb(tilingData.ubSize, tilingData.rankSize, tilingData.aivNum,
                                                           static_cast<uint32_t>(tilingData.numTokens),
                                                           tilingData.rankSize > 1U, ENGRAM_SEND_CHUNK_ROWS);
    OP_TILING_CHECK(
        plan.requiredBytes > tilingData.ubSize,
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{
                nodeName,
                CreateErrorMsg("EngramFetch training UB insufficient: required=%llu, available=%llu, ranks=%u, "
                               "aivNum=%u. Reduce rank count or AIV count.",
                               static_cast<unsigned long long>(plan.requiredBytes),
                               static_cast<unsigned long long>(tilingData.ubSize), tilingData.rankSize,
                               tilingData.aivNum)
                    .data()})),
        return ge::GRAPH_FAILED);
    auto recvLocalEntryOutShape = context->GetOutputShape(OUT_RECV_LOCAL_ENTRY);
    if (recvLocalEntryOutShape != nullptr) {
        tilingData.totalRecv = recvLocalEntryOutShape->GetStorageShape().GetDim(0);
    }
    auto numMaxTokensPerRankPtr = attrs->GetAttrPointer<int64_t>(ATTR_NUM_MAX_TOKENS_PER_RANK);
    if (numMaxTokensPerRankPtr != nullptr) {
        tilingData.numMaxTokensPerRank = *numMaxTokensPerRankPtr;
    }
    auto commBufferSizePtr = attrs->GetAttrPointer<int64_t>(ATTR_COMM_BUFFER_SIZE);
    if (commBufferSizePtr != nullptr) {
        tilingData.commBufferSize = *commBufferSizePtr;
    }

    const uint64_t rowBytes = tilingData.hiddenBytes + tilingData.numSfPacks * tilingData.sfElemSize;
    const uint32_t sendCores = Mc2Kernel::EngramWindow::FetchSendCores(tilingData.aivNum);
    const uint32_t maxGroups = Mc2Kernel::EngramWindow::FetchGroups(sendCores, tilingData.rankSize);
    // 通道数不同时分组数不同，每种分组数都要按对应布局计算索引区大小并向上取整
    for (uint32_t groups = 1; groups <= maxGroups; ++groups) {
        const auto layout =
            Mc2Kernel::EngramWindow::FetchLayout(tilingData.commBufferSize, tilingData.rankSize, groups, rowBytes);
        OP_TILING_CHECK(
            layout.indicesPerSlot == 0U || layout.rowsPerSlot == 0U,
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                nodeName, "comm_buffer_size", std::to_string(tilingData.commBufferSize).c_str(),
                ("each slot must fit an index or payload row for ranks=" + std::to_string(tilingData.rankSize) +
                 ", groups=" + std::to_string(groups) + ", rowBytes=" + std::to_string(rowBytes))
                    .c_str()),
            return ge::GRAPH_FAILED);
    }
    const auto stagingLayout =
        Mc2Kernel::EngramWindow::FetchLayout(tilingData.commBufferSize, tilingData.rankSize, maxGroups, rowBytes);
    int64_t rowsPerSlotCap = tilingData.numMaxTokensPerRank;
    if (rowsPerSlotCap <= 0 || rowsPerSlotCap > static_cast<int64_t>(stagingLayout.rowsPerSlot)) {
        rowsPerSlotCap = static_cast<int64_t>(stagingLayout.rowsPerSlot);
    }
    tilingData.stagingRingSlots =
        static_cast<uint32_t>((rowsPerSlotCap + ENGRAM_SEND_CHUNK_ROWS - 1) / ENGRAM_SEND_CHUNK_ROWS);
    if (tilingData.stagingRingSlots == 0U) {
        tilingData.stagingRingSlots = 1U;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::SetSortLibTilingData(const gert::TilingContext* context,
                                                        EngramFetchTilingData& tilingData)
{
    const char* nodeName = context->GetNodeName();
    // sortlib 内部 histUb/histCumsumUb 队列按 256 bin × uint16 = 512B 使用
    // 而 outValueQueue_ 仅按 numTileData 字节分配，故 numTileData 下界为 512
    constexpr uint64_t kMinTileElems = SORT_MIN_TILE_ELEMS;
    uint64_t budget = tilingData.ubSize;
    OP_TILING_CHECK(budget < SortLibMinBudget(kMinTileElems),
                    REPORT_PREDEFINED_ERR_MSG(
                        "EZ1008", (std::vector<const char*>{"opName", "reason"}),
                        (std::vector<const char*>{
                            nodeName, CreateErrorMsg("SortLib UB budget too small: ubSize=%llu, need>=%llu",
                                                     static_cast<unsigned long long>(budget),
                                                     static_cast<unsigned long long>(SortLibMinBudget(kMinTileElems)))
                                          .data()})),
                    return ge::GRAPH_FAILED);
    int64_t numTokensI64 = tilingData.numTokens;
    int64_t aivNumI64 = static_cast<int64_t>(tilingData.aivNum);
    CalcSortLibTileParams(budget, numTokensI64, CeilDiv(numTokensI64, aivNumI64), kMinTileElems,
                          tilingData.sortNumTileData, tilingData.sortTileCount, tilingData.sortTmpUbSize);
    OP_LOGD(nodeName, "SortLib params: numTile=%u tileCount=%u tmpUb=%u budget=%llu", tilingData.sortNumTileData,
            tilingData.sortTileCount, tilingData.sortTmpUbSize, static_cast<unsigned long long>(budget));

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::SetTilingData(const gert::TilingContext* context, EngramFetchTilingData& tilingData,
                                                 int64_t numTokens, bool isTraining)
{
    const char* nodeName = context->GetNodeName();

    OP_TILING_CHECK(SetCommonTilingData(context, tilingData, numTokens) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "SetCommonTilingData failed."), return ge::GRAPH_FAILED);

    OP_TILING_CHECK(SetSfPacksTilingData(context, tilingData) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "SetSfPacksTilingData failed."), return ge::GRAPH_FAILED);
    if (!isTraining && tilingData.numSfPacks > 0) {
        const auto* sfTableShape = context->GetInputShape(IN_SF_TABLE);
        OP_CHECK_NULL_WITH_CONTEXT(context, sfTableShape);
        tilingData.sfTableRows = sfTableShape->GetStorageShape().GetDim(0);
    }
    OP_TILING_CHECK(CheckSfRowSize(context, tilingData, isTraining) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckSfRowSize failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(SetUbSizeTilingData(context, tilingData, isTraining) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "SetUbSizeTilingData failed."), return ge::GRAPH_FAILED);

    if (isTraining) {
        OP_TILING_CHECK(SetTrainingTilingData(context, tilingData) != ge::GRAPH_SUCCESS,
                        OP_LOGE_WITHOUT_REPORT(nodeName, "SetTrainingTilingData failed."), return ge::GRAPH_FAILED);
        OP_TILING_CHECK(SetSortLibTilingData(context, tilingData) != ge::GRAPH_SUCCESS,
                        OP_LOGE_WITHOUT_REPORT(nodeName, "SetSortLibTilingData failed."), return ge::GRAPH_FAILED);
    }

    OP_LOGD(nodeName,
            "SetTilingData: numTokens=%ld, hiddenDim=%ld, numEntriesPerRank=%d, hiddenBytes=%ld, ubSize=%lu, "
            "rankSize=%u, numMaxTokensPerRank=%ld, totalRecv=%ld, commBufferSize=%ld, isTraining=%d",
            tilingData.numTokens, tilingData.hiddenDim, tilingData.numEntriesPerRank, tilingData.hiddenBytes,
            tilingData.ubSize, tilingData.rankSize, tilingData.numMaxTokensPerRank, tilingData.totalRecv,
            tilingData.commBufferSize, isTraining);
    return ge::GRAPH_SUCCESS;
}

void EngramFetchTiling::SetTilingKey(gert::TilingContext* context, bool isTraining, int64_t hybridMode)
{
    const char* nodeName = context->GetNodeName();
    bool hasSf = false;
    auto sfTableDesc = context->GetInputDesc(IN_SF_TABLE);
    auto sfTableShape = context->GetInputShape(IN_SF_TABLE);
    auto fetchedSfDesc = context->GetOutputDesc(OUT_FETCHED_SF);
    auto fetchedSfShape = context->GetOutputShape(OUT_FETCHED_SF);
    // hasSf：sf_table 与 fetched_sf 同时提供时为 true
    // 两者都是空占位（1 维）或 fetched_sf 不是 2 维时为 false
    // 训练模式 sf_table 是本卡 SF 表地址（1 个 int64 的张量），推理模式是全量 SF 表
    hasSf = sfTableDesc != nullptr && sfTableShape != nullptr && fetchedSfDesc != nullptr &&
            fetchedSfShape != nullptr && fetchedSfShape->GetStorageShape().GetDimNum() == DIM_TWO &&
            fetchedSfShape->GetStorageShape().GetDim(1) > 0;
    const uint64_t tilingKey =
        isTraining ? GET_TPL_TILING_KEY(ENGRAM_FETCH_TRAIN_MODE, hasSf) :
                     (hybridMode == RAIL_MODE_ALIGNED ? GET_TPL_TILING_KEY(ENGRAM_FETCH_RAIL_MODE, hasSf) :
                                                        GET_TPL_TILING_KEY(ENGRAM_FETCH_DEFAULT_MODE, hasSf));
    context->SetTilingKey(tilingKey);
    OP_LOGD(nodeName, "tilingKey is [%lu] in engram_fetch (isTraining=%d, hybridMode=%ld, hasSf=%d).", tilingKey,
            isTraining, hybridMode, static_cast<int32_t>(hasSf));
}

ge::graphStatus EngramFetchTiling::CalcTrainingStagingWorkSpace(const gert::TilingContext* context,
                                                                const EngramFetchTilingData& tilingData,
                                                                int64_t& wsBeforeSort)
{
    const char* nodeName = context->GetNodeName();
    int64_t numRanks = static_cast<int64_t>(tilingData.rankSize);
    int64_t numTokens = tilingData.numTokens;
    int64_t aivNum = static_cast<int64_t>(tilingData.aivNum);
    OP_TILING_CHECK(aivNum <= 0,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(nodeName, "aivNum", std::to_string(aivNum).c_str(),
                                                          "The value of aivNum must be positive"),
                    return ge::GRAPH_FAILED);

    int64_t wsSdispls = AlignTo(numRanks * static_cast<int64_t>(sizeof(int64_t)), UB_ALIGN);
    int64_t wsRdispls = AlignTo(numRanks * static_cast<int64_t>(sizeof(int64_t)), UB_ALIGN);
    int64_t wsSortedIndices = AlignTo(numTokens * static_cast<int64_t>(sizeof(int32_t)), UB_ALIGN);
    int64_t wsCounterScratch = aivNum * UB_ALIGN;
    int64_t wsPartialCounts = aivNum * numRanks * static_cast<int64_t>(sizeof(int32_t));
    int64_t wsIndicesReadyFlag = AlignTo(numRanks * static_cast<int64_t>(sizeof(int32_t)), UB_ALIGN);
    // 校验 sf 分量非负且乘法不溢出；numSfPacks 为 0 表示无 SF，合法
    OP_TILING_CHECK(
        tilingData.numSfPacks < 0 || tilingData.sfElemSize < 0 ||
            (tilingData.sfElemSize > 0 && tilingData.numSfPacks > INT64_MAX / tilingData.sfElemSize),
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{nodeName, CreateErrorMsg("invalid sf dims: numSfPacks=%ld, sfElemSize=%ld",
                                                               tilingData.numSfPacks, tilingData.sfElemSize)
                                                    .data()})),
        return ge::GRAPH_FAILED);
    int64_t sfBytes = static_cast<int64_t>(tilingData.numSfPacks) * static_cast<int64_t>(tilingData.sfElemSize);
    int64_t rowStride = tilingData.hiddenBytes + sfBytes;
    int64_t sendCores = static_cast<int64_t>(Mc2Kernel::EngramWindow::FetchSendCores(tilingData.aivNum));
    if (sendCores >= numRanks) {
        sendCores = (sendCores / numRanks) * numRanks;
    }
    int64_t destPerCore = 1;
    if (numRanks > sendCores) {
        destPerCore = (numRanks + sendCores - 1) / sendCores;
    }
    int64_t ringSlots = static_cast<int64_t>(tilingData.stagingRingSlots);
    OP_TILING_CHECK(
        tilingData.totalRecv < 0 || rowStride <= 0 || ringSlots <= 0 ||
            sendCores >
                INT64_MAX / (destPerCore * ringSlots * static_cast<int64_t>(ENGRAM_SEND_CHUNK_ROWS) * rowStride),
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{
                nodeName, CreateErrorMsg("token staging size overflow: sendCores=%ld, destPerCore=%ld, ringSlots=%ld, "
                                         "chunkRows=%u, rowStride=%ld",
                                         sendCores, destPerCore, ringSlots, ENGRAM_SEND_CHUNK_ROWS, rowStride)
                              .data()})),
        return ge::GRAPH_FAILED);
    int64_t wsTokenStaging =
        sendCores * destPerCore * ringSlots * static_cast<int64_t>(ENGRAM_SEND_CHUNK_ROWS) * rowStride;
    OP_LOGD(nodeName,
            "token staging bytes = %ld, sendCores=%ld, destPerCore=%ld, ringSlots=%ld, chunkRows=%u, totalRecv=%ld, "
            "rowStride=%ld",
            wsTokenStaging, sendCores, destPerCore, ringSlots, ENGRAM_SEND_CHUNK_ROWS, tilingData.totalRecv, rowStride);

    wsBeforeSort = wsSdispls + wsRdispls + wsSortedIndices + wsCounterScratch + wsPartialCounts + wsIndicesReadyFlag +
                   wsTokenStaging;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CalcTrainingSortWorkSpace(const gert::TilingContext* context,
                                                             const EngramFetchTilingData& tilingData,
                                                             int64_t wsBeforeSort, int64_t& wsSortTotal)
{
    const char* nodeName = context->GetNodeName();
    int64_t wsSortPad = AlignTo(wsBeforeSort, UB_ALIGN) - wsBeforeSort;
    int64_t numTokensI64 = tilingData.numTokens;
    OP_TILING_CHECK(numTokensI64 > INT64_MAX / static_cast<int64_t>(sizeof(int32_t)),
                    REPORT_PREDEFINED_ERR_MSG(
                        "EZ1008", (std::vector<const char*>{"opName", "reason"}),
                        (std::vector<const char*>{
                            nodeName, CreateErrorMsg("sort array overflow: numTokens=%lld", numTokensI64).data()})),
                    return ge::GRAPH_FAILED);
    wsSortTotal =
        wsSortPad + CalcRadixSortSegsBytes(tilingData.sortTileCount, tilingData.sortNumTileData, numTokensI64);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::SetWorkSpace(gert::TilingContext* context, const EngramFetchTilingData& tilingData,
                                                bool isTraining)
{
    const char* nodeName = context->GetNodeName();
    size_t* workSpaces = context->GetWorkspaceSizes(1);
    OP_TILING_CHECK(workSpaces == nullptr,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{nodeName, "workSpaces is nullptr."})),
                    return ge::GRAPH_FAILED);

    if (isTraining) {
        int64_t wsBeforeSort = 0;
        int64_t wsSortTotal = 0;
        OP_TILING_CHECK(CalcTrainingStagingWorkSpace(context, tilingData, wsBeforeSort) != ge::GRAPH_SUCCESS,
                        OP_LOGE_WITHOUT_REPORT(nodeName, "CalcTrainingStagingWorkSpace failed."),
                        return ge::GRAPH_FAILED);
        OP_TILING_CHECK(CalcTrainingSortWorkSpace(context, tilingData, wsBeforeSort, wsSortTotal) != ge::GRAPH_SUCCESS,
                        OP_LOGE_WITHOUT_REPORT(nodeName, "CalcTrainingSortWorkSpace failed."), return ge::GRAPH_FAILED);

        int64_t wsTotal = wsBeforeSort + wsSortTotal;
        wsTotal = ((wsTotal + BUFFER_ALIGNMENT - 1) / BUFFER_ALIGNMENT) * BUFFER_ALIGNMENT;
        wsTotal += SYSTEM_NEED_WORKSPACE;
        workSpaces[0] = static_cast<size_t>(wsTotal);
    } else {
        workSpaces[0] = SYSTEM_NEED_WORKSPACE;
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace Mc2Tiling
