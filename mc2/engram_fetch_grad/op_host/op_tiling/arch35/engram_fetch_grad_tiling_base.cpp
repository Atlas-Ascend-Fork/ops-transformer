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
 * \file engram_fetch_grad_tiling_base.cpp
 * \brief EngramFetchGrad tiling：平台信息、tilingData、workspace
 */

#include <string>
#include <climits>
#include <cstdint>
#include <algorithm>
#include <numeric>
#include "mc2_log.h"
#include "graph/utils/type_utils.h"
#include "register/op_def_registry.h"
#include "../../../../common/moe/op_kernel/engram_window.h"
#include "engram_fetch_grad_tiling.h"

using namespace AscendC;
using namespace ge;

namespace {
constexpr int64_t ENGRAM_GRAD_STAGE_BUDGET_BYTES = 2LL << 30;
constexpr int64_t ENGRAM_GRAD_MULTI_STAGE_THRESHOLD_BYTES = 4LL << 30;
constexpr int64_t ENGRAM_GRAD_STAGE_SYNC_BYTES = 1024;
constexpr uint32_t ENGRAM_GRAD_SERIAL_AIV_NUM = 2U; // 纯串(无 sort 核)不支持分块落地，退回整段落地
} // namespace

namespace Mc2Tiling {

void EngramFetchGradTiling::PrintEngramFetchGradTilingData(const EngramFetchGradTilingData* tilingData,
                                                           const char* nodeName)
{
    OP_TILING_CHECK(tilingData == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "tilingData"), return);

    OP_LOGD(nodeName, "========== EngramFetchGradTilingData ==========");
    OP_LOGD(nodeName, "numTokens is %lld", tilingData->numTokens);
    OP_LOGD(nodeName, "numEntriesPerRank is %d", tilingData->numEntriesPerRank);
    OP_LOGD(nodeName, "hiddenDim is %lld", tilingData->hiddenDim);
    OP_LOGD(nodeName, "hiddenBytes is %lld", tilingData->hiddenBytes);
    OP_LOGD(nodeName, "aivNum is %u", tilingData->aivNum);
    OP_LOGD(nodeName, "rankSize is %u", tilingData->rankSize);
    OP_LOGD(nodeName, "totalRecv is %lld", tilingData->totalRecv);
    OP_LOGD(nodeName, "commBufferSize is %lld", tilingData->commBufferSize);
    OP_LOGD(nodeName, "inputDtype is %d", tilingData->inputDtype);
    OP_LOGD(nodeName, "outputDtype is %d", tilingData->outputDtype);
}

ge::graphStatus EngramFetchGradTiling::SetPlatformInfo(gert::TilingContext* context,
                                                       EngramFetchGradTilingData& tilingData, uint32_t minAivNum)
{
    const char* nodeName = context->GetNodeName();

    auto platformInfo = context->GetPlatformInfo();
    OPS_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    uint32_t aicNum = ascendcPlatform.GetCoreNumAic();
    // 平台信息异常时在 tiling 阶段报错
    OP_TILING_CHECK(aivNum < minAivNum,
                    REPORT_PREDEFINED_ERR_MSG(
                        "EZ1008", (std::vector<const char*>{"opName", "reason"}),
                        (std::vector<const char*>{
                            nodeName, CreateErrorMsg("EngramFetchGrad requires at least %u AIV cores, got aivNum=%u",
                                                     minAivNum, aivNum)
                                          .data()})),
                    return ge::GRAPH_FAILED);
    uint32_t numBlocks = ascendcPlatform.CalcTschNumBlocks(aivNum, 0, aivNum);
    OP_TILING_CHECK(
        numBlocks > aivNum,
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{
                nodeName, CreateErrorMsg("blockNum(%u) exceeds AIV core capacity(%u)", numBlocks, aivNum).data()})),
        return ge::GRAPH_FAILED);
    context->SetBlockDim(numBlocks);
    tilingData.aivNum = aivNum;
    OP_LOGD(nodeName, "aicNum=%u, aivNum=%u, numBlocks=%u", aicNum, aivNum, numBlocks);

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
    tilingData.ubSize = static_cast<uint64_t>(availUbSize);
    OP_LOGD(nodeName, "SetLocalMemorySize: ubSize=%llu, availUbSize=%lld, SIMT_DCACHE_SIZE=%lld", ubSize, availUbSize,
            SIMT_DCACHE_SIZE);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchGradTiling::CalcHiddenBytesLayout(const gert::TilingContext* context, const char* nodeName,
                                                             EngramFetchGradTilingData& tilingData,
                                                             int64_t& bytesPerElem)
{
    // hiddenBytes 按输入 gradFetched 的 dtype 计算，作为 a2a 交换的行距
    auto gradFetchedDesc = context->GetInputDesc(IN_GRAD_FETCHED);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradFetchedDesc);
    ge::DataType inputDtype = gradFetchedDesc->GetDataType();
    bytesPerElem = ge::GetSizeByDataType(inputDtype);
    OP_TILING_CHECK(
        tilingData.hiddenDim > INT64_MAX / bytesPerElem,
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{
                nodeName, CreateErrorMsg("hiddenBytes overflow: hiddenDim=%lld * bytesPerElem=%lld exceeds INT64_MAX",
                                         tilingData.hiddenDim, bytesPerElem)
                              .data()})),
        return ge::GRAPH_FAILED);
    tilingData.hiddenBytes = tilingData.hiddenDim * bytesPerElem;
    tilingData.inputDtype = static_cast<int32_t>(inputDtype);

    auto gradUniqueDesc = context->GetOutputDesc(OUT_GRAD_UNIQUE);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradUniqueDesc);
    tilingData.outputDtype = static_cast<int32_t>(gradUniqueDesc->GetDataType());

    return ge::GRAPH_SUCCESS;
}

EngramFetchGradTiling::UniquePoolLayout EngramFetchGradTiling::CalcUniquePoolLayout(
    const EngramFetchGradTilingData& tilingData, uint64_t permanentUb)
{
    UniquePoolLayout pool;
    pool.fullRowFits = tilingData.hiddenBytes <= static_cast<int64_t>(Mc2Kernel::GRAD_BUF_BYTES);
    // UB 侧按 32B 对齐行 stride 排布 gradRaw/cast 行，容量计算必须与 kernel 侧一致（含非对齐 hiddenBytes）
    uint32_t inRowStride = static_cast<uint32_t>(
        AlignTo(static_cast<int64_t>(tilingData.hiddenBytes), static_cast<int64_t>(Mc2Kernel::UB_ALIGN)));
    pool.maxByPong = Mc2Kernel::GRAD_PING_BYTES / inRowStride;
    if (pool.maxByPong < 1U) {
        pool.maxByPong = 1U;
    }
    pool.accumNeed = Mc2Kernel::ACCUM_BUF_COPIES *
                     static_cast<uint32_t>(AlignTo(static_cast<int64_t>(tilingData.hiddenDim) * sizeof(float),
                                                   static_cast<int64_t>(Mc2Kernel::UB_ALIGN)));
    pool.needCast = (tilingData.inputDtype != static_cast<int32_t>(ge::DT_FLOAT));
    pool.availableForPool = tilingData.ubSize - permanentUb;
    pool.uniqueEntryBytes = Mc2Kernel::FLUSH_CAST_HEAD_BYTES;
    if (tilingData.outputDtype != static_cast<int32_t>(ge::DT_FLOAT)) {
        pool.uniqueEntryBytes += DOUBLE_BUFFER_NUM * static_cast<uint32_t>(AlignTo(
                                                         tilingData.hiddenDim * HALF_DTYPE_BYTES, Mc2Kernel::UB_ALIGN));
        if (pool.uniqueEntryBytes > Mc2Kernel::ENTRY_BUF_BYTES) {
            pool.fullRowFits = false;
        }
    }
    // cast 缓冲的行距同样按 32B 对齐（fp32 行）
    pool.fp32RowStride = static_cast<uint32_t>(
        AlignTo(static_cast<int64_t>(tilingData.hiddenDim) * sizeof(float), static_cast<int64_t>(Mc2Kernel::UB_ALIGN)));
    uint32_t minUniqueNeed = Mc2Kernel::GRAD_BUF_BYTES + pool.uniqueEntryBytes + pool.accumNeed +
                             (pool.needCast ? DOUBLE_BUFFER_NUM * pool.fp32RowStride : 0U);
    if (minUniqueNeed > pool.availableForPool) {
        pool.fullRowFits = false;
    }
    return pool;
}

void EngramFetchGradTiling::ReportPlatformTilingFailure(const char* nodeName, const std::string& reason)
{
    OP_LOGE_WITHOUT_REPORT(nodeName, "%s", reason.c_str());
    const std::vector<const char*> msgKey = {"opName", "reason"};
    const std::vector<const char*> msgValue = {nodeName, reason.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1008", msgKey, msgValue);
}

constexpr uint32_t CHUNK_ELEMS_FLOOR = 128U; // chunk 元素数下限：对应 fp32 行距 512B，再小则 chunk 数量过多

constexpr uint32_t CHUNK_ELEMS_HALVING = 2U; // 逐级减半，保持 2 的幂

ge::graphStatus EngramFetchGradTiling::SolveChunkElems(const char* nodeName, int64_t bytesPerElem, int64_t hiddenDim,
                                                       uint64_t availableForPool, uint32_t& chunkElems,
                                                       uint32_t& gradSubBatch)
{
    // UB 对齐上取整在 uint32 内计算即可：chunkElems ≤ HIDDEN_CHUNK_ELEMS、dtype 字节数 ≤ 8，乘积不会溢出 uint32；
    // 对齐操作本身不会消除溢出，先转 int64 再截回 uint32 只是把截断推后
    auto alignUb = [](uint32_t bytes) {
        return (bytes + Mc2Kernel::UB_ALIGN - 1U) / Mc2Kernel::UB_ALIGN * Mc2Kernel::UB_ALIGN;
    };
    chunkElems = Mc2Kernel::HIDDEN_CHUNK_ELEMS;
    auto chunkNeed = [&alignUb](uint32_t elems) {
        const uint32_t fp32Stride = alignUb(elems * sizeof(float));
        // flush cast 暂存区按 fp32 行距上界预留（与 kernel 侧 LoadTilingData 一致），份数为 DOUBLE_BUFFER_NUM；
        // 最后一项是 accum 双缓冲，份数取 Mc2Kernel::ACCUM_BUF_COPIES（与 kernel 侧 accumBufBytes_ 一致）

        const uint32_t chunkEntryBytes = Mc2Kernel::FLUSH_CAST_HEAD_BYTES + DOUBLE_BUFFER_NUM * fp32Stride;
        return Mc2Kernel::GRAD_BUF_BYTES + chunkEntryBytes + fp32Stride + Mc2Kernel::ACCUM_BUF_COPIES * fp32Stride;
    };
    uint32_t chunkMinNeed = chunkNeed(chunkElems);
    while (chunkMinNeed > availableForPool && chunkElems > CHUNK_ELEMS_FLOOR) {
        chunkElems /= CHUNK_ELEMS_HALVING;
        chunkMinNeed = chunkNeed(chunkElems);
    }
    if (chunkMinNeed > availableForPool) {
        ReportPlatformTilingFailure(
            nodeName, "chunk-mode UB pool overflow: need " + std::to_string(chunkMinNeed) + ", availableForPool " +
                          std::to_string(availableForPool) + ", chunkElems=" + std::to_string(chunkElems) + " (floor=" +
                          std::to_string(CHUNK_ELEMS_FLOOR) + ", hiddenDim=" + std::to_string(hiddenDim) + ")");
        return ge::GRAPH_FAILED;
    }
    const uint32_t chunkInStride = alignUb(chunkElems * static_cast<uint32_t>(bytesPerElem));
    gradSubBatch = Mc2Kernel::GRAD_BUF_BYTES / chunkInStride;
    if (gradSubBatch < 1U) {
        gradSubBatch = 1U;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchGradTiling::CalcGradSubBatch(const char* nodeName, int64_t bytesPerElem,
                                                        const UniquePoolLayout& pool,
                                                        EngramFetchGradTilingData& tilingData)
{
    if (pool.fullRowFits) {
        // 整行模式：取 cast 行容量与 ping 缓冲行容量的较小值作为 grad 子批行数
        // 布局常量统一在 tiling_data.h（Mc2Kernel）定义，此处直接引用；gradSubBatchCap 为 host 侧子批行数上限
        tilingData.chunkElems = 0U;
        uint64_t availableForCast =
            pool.availableForPool - Mc2Kernel::GRAD_BUF_BYTES - pool.uniqueEntryBytes - pool.accumNeed;
        uint32_t maxByCast =
            pool.needCast ?
                static_cast<uint32_t>(availableForCast / (pool.fp32RowStride * Mc2Kernel::ACCUM_BUF_COPIES)) :
                pool.maxByPong;
        uint32_t gradSubBatch = pool.maxByPong;
        if (maxByCast < gradSubBatch) {
            gradSubBatch = maxByCast;
        }
        if (gradSubBatch < 1U) {
            gradSubBatch = 1U;
        }
        if (gradSubBatch > gradSubBatchCap) {
            gradSubBatch = gradSubBatchCap;
        }
        tilingData.gradSubBatch = gradSubBatch;
        return ge::GRAPH_SUCCESS;
    }

    // 分块模式：按 UB 池预算求解 chunk 元素数档位和子批行数
    OP_TILING_CHECK(SolveChunkElems(nodeName, bytesPerElem, tilingData.hiddenDim, pool.availableForPool,
                                    tilingData.chunkElems, tilingData.gradSubBatch) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "SolveChunkElems failed."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchGradTiling::CalcSortLibTiling(const char* nodeName, int64_t totalRecv,
                                                         uint64_t sortTileCalibReserve, uint32_t sortCoreDivisor,
                                                         EngramFetchGradTilingData& tilingData)
{
    uint32_t sortCoreCnt = tilingData.aivNum / sortCoreDivisor;
    if (sortCoreCnt < 1U) {
        sortCoreCnt = 1U;
    }
    tilingData.sortCoreCnt = sortCoreCnt;

    constexpr uint64_t kSortLibFixedBytes = Mc2Kernel::SORT_LIB_FIXED_BYTES;
    constexpr uint64_t kMinTileElems = SORT_MIN_TILE_ELEMS;
    constexpr uint64_t kBytesPerElem = Mc2Kernel::SORT_BYTES_PER_ELEM;
    constexpr uint32_t kSortTmpHeadBytes = Mc2Kernel::SORT_TMP_HEAD_BYTES;
    constexpr uint32_t kSortTmpTailBytes = Mc2Kernel::SORT_TMP_TAIL_BYTES;
    constexpr uint32_t kSortTmpBytesPerGroup = Mc2Kernel::SORT_TMP_BYTES_PER_GROUP;
    constexpr uint32_t kSortTmpGroupTiles = Mc2Kernel::SORT_TMP_GROUP_TILES;
    const uint64_t sortNeed = kSortLibFixedBytes + kMinTileElems * kBytesPerElem;
    if (tilingData.ubSize <= sortTileCalibReserve || (tilingData.ubSize - sortTileCalibReserve) < sortNeed) {
        ReportPlatformTilingFailure(
            nodeName, "SortLib UB budget too small: ubSize=" + std::to_string(tilingData.ubSize) + ", calibReserve=" +
                          std::to_string(sortTileCalibReserve) + ", need>=" + std::to_string(sortNeed));
        return ge::GRAPH_FAILED;
    }
    const uint64_t budget = static_cast<uint64_t>(tilingData.ubSize) - sortTileCalibReserve;

    constexpr uint32_t tilesPerSortCore = TILES_PER_SORT_CORE;
    uint32_t numTile =
        static_cast<uint32_t>((totalRecv + sortCoreCnt * tilesPerSortCore - 1) / (sortCoreCnt * tilesPerSortCore));
    uint32_t ubCap = static_cast<uint32_t>((budget - kSortLibFixedBytes) / kBytesPerElem);
    if (numTile < kMinTileElems) {
        numTile = kMinTileElems;
    }
    if (numTile > ubCap) {
        numTile = ubCap;
    }
    tilingData.sortNumTileData = numTile;
    tilingData.sortTileCount = static_cast<uint32_t>((totalRecv + numTile - 1) / numTile);
    uint32_t roundTile = (numTile + kSortTmpGroupTiles - 1U) / kSortTmpGroupTiles * kSortTmpGroupTiles;
    tilingData.sortTmpUbSize = kSortTmpHeadBytes + kSortTmpBytesPerGroup * roundTile + kSortTmpTailBytes;
    OP_LOGD(nodeName, "SortLib params: numTile=%u tileCount=%u tmpUb=%u budget=%llu", tilingData.sortNumTileData,
            tilingData.sortTileCount, tilingData.sortTmpUbSize, static_cast<uint64_t>(budget));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchGradTiling::SetTilingData(const gert::TilingContext* context,
                                                     EngramFetchGradTilingData& tilingData, int64_t numTokens,
                                                     uint32_t rankSize, int64_t totalRecv, int64_t hiddenDim)
{
    const char* nodeName = context->GetNodeName();
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    tilingData.numTokens = numTokens;
    tilingData.rankSize = rankSize;
    tilingData.totalRecv = totalRecv;
    tilingData.hiddenDim = hiddenDim;

    auto numEntriesPerRankPtr = attrs->GetAttrPointer<int64_t>(ATTR_NUM_ENTRIES_PER_RANK);
    OP_CHECK_NULL_WITH_CONTEXT(context, numEntriesPerRankPtr);
    tilingData.numEntriesPerRank = static_cast<int32_t>(*numEntriesPerRankPtr);
    // entry id 使用 int32（rankId*numEntriesPerRank + rank 内序号），乘积不得溢出
    OP_TILING_CHECK(
        tilingData.numEntriesPerRank < 0 ||
            (rankSize > 0 && static_cast<int64_t>(rankSize) * tilingData.numEntriesPerRank > INT32_MAX),
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{nodeName, CreateErrorMsg("numEntriesPerRank(%d) * rankSize(%u) exceeds INT32_MAX",
                                                               tilingData.numEntriesPerRank, rankSize)
                                                    .data()})),
        return ge::GRAPH_FAILED);

    int64_t bytesPerElem = 0;
    OP_TILING_CHECK(CalcHiddenBytesLayout(context, nodeName, tilingData, bytesPerElem) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CalcHiddenBytesLayout failed."), return ge::GRAPH_FAILED);

    const auto* perm = context->GetInputShape(IN_PERM);
    OP_CHECK_NULL_WITH_CONTEXT(context, perm);
    // A private context retains the raw permutation and counts for the
    // unaligned/oversize fallback. Local reduction needs two FP32 rows in UB.
    const bool hasRuns = perm->GetStorageShape().GetDim(0) != numTokens;
    const int64_t maxWidth = Mc2Kernel::TILE_BYTES / (2 * sizeof(float));
    tilingData.dedupMode = hasRuns && tilingData.inputDtype == tilingData.outputDtype &&
                                   tilingData.hiddenBytes % Mc2Kernel::UB_ALIGN == 0 && hiddenDim <= maxWidth ?
                               1U :
                               0U;
    auto commBufferSizePtr = attrs->GetAttrPointer<int64_t>(ATTR_COMM_BUFFER_SIZE);
    OP_CHECK_NULL_WITH_CONTEXT(context, commBufferSizePtr);
    tilingData.commBufferSize = *commBufferSizePtr;
    using namespace Mc2Kernel::EngramWindow;
    const uint64_t reserve = ReservedBytes(rankSize);
    const uint32_t maxPipelines = GradPipelines(tilingData.aivNum, rankSize, GRAD_SLOTS);
    // A window sized for half precision might not fit a promoted row.
    for (uint32_t i = 1; tilingData.dedupMode != 0U && i <= maxPipelines; ++i) {
        if (GradLayout(tilingData.commBufferSize, rankSize, i, reserve, GRAD_SLOTS, hiddenDim * sizeof(float))
                .rowsPerSlot == 0U) {
            tilingData.dedupMode = 0U;
        }
    }
    if (tilingData.dedupMode != 0U) {
        // Keep partial sums in FP32 through the owner reduction. The source
        // dtype equals outputDtype. Size all exchange buffers by the wire type.
        bytesPerElem = sizeof(float);
        tilingData.inputDtype = static_cast<int32_t>(ge::DT_FLOAT);
        tilingData.hiddenBytes = hiddenDim * bytesPerElem;
    }

    for (uint32_t pipelines = 1; pipelines <= maxPipelines; ++pipelines) {
        const auto layout =
            GradLayout(tilingData.commBufferSize, rankSize, pipelines, reserve, GRAD_SLOTS, tilingData.hiddenBytes);
        OP_TILING_CHECK(
            layout.rowsPerSlot == 0U,
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                nodeName, "comm_buffer_size", std::to_string(tilingData.commBufferSize).c_str(),
                ("each gradient slot must fit one row for ranks=" + std::to_string(rankSize) +
                 ", pipelines=" + std::to_string(pipelines) + ", rowBytes=" + std::to_string(tilingData.hiddenBytes))
                    .c_str()),
            return ge::GRAPH_FAILED);
    }

    // Tiling读不到设备上下文的共享标志，按多rank共享和平台AIV上限校验交换阶段峰值。
    const auto plan = Mc2Kernel::PlanGradExchangeUb(rankSize, tilingData.aivNum, tilingData.hiddenBytes, rankSize > 1U,
                                                    tilingData.dedupMode != 0U);
    OP_TILING_CHECK(
        plan.requiredBytes > tilingData.ubSize,
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{
                nodeName,
                CreateErrorMsg("EngramFetchGrad exchange UB insufficient: required=%llu, available=%llu, ranks=%u, "
                               "aivNum=%u, rowBytes=%lld. Reduce rank count or AIV count.",
                               static_cast<unsigned long long>(plan.requiredBytes),
                               static_cast<unsigned long long>(tilingData.ubSize), rankSize, tilingData.aivNum,
                               static_cast<long long>(tilingData.hiddenBytes))
                    .data()})),
        return ge::GRAPH_FAILED);

    // Scatter 各阶段复用同一临时区，按状态、清零批次、收发偏移和核数组的最大需求预留。
    constexpr uint32_t entryBatchBytes = Mc2Kernel::ENTRY_BATCH_CAP * sizeof(int32_t);
    const uint32_t displsBatchBytes = DUAL_SEG_NUM * rankSize * Mc2Kernel::STATE_OFFSET;
    const uint32_t coreArrayBytes = static_cast<uint32_t>(
        AlignTo(static_cast<int64_t>(tilingData.aivNum) * sizeof(int32_t) * DUAL_SEG_NUM, Mc2Kernel::UB_ALIGN));
    const uint32_t tempBytes = std::max({plan.statusBytes, entryBatchBytes, displsBatchBytes, coreArrayBytes});
    const uint64_t permanentUb =
        static_cast<uint64_t>(Mc2Kernel::HCOMM_INIT_SIZE) + plan.statusBytes + tempBytes + plan.indicesBytes;
    OP_TILING_CHECK(
        permanentUb >= static_cast<uint64_t>(tilingData.ubSize),
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{nodeName, CreateErrorMsg("permanent UB (%llu) exceeds availUbSize (%llu)",
                                                               permanentUb, tilingData.ubSize)
                                                    .data()})),
        return ge::GRAPH_FAILED);

    UniquePoolLayout pool = CalcUniquePoolLayout(tilingData, permanentUb);
    OP_TILING_CHECK(CalcGradSubBatch(nodeName, bytesPerElem, pool, tilingData) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CalcGradSubBatch failed."), return ge::GRAPH_FAILED);

    // 落地预算的乘法(totalRecv × hiddenBytes、× hiddenDim × 4)须在溢出校验之后：CheckWorkSpaceOverflow 原只在
    // SetWorkSpace 执行，晚于此处的乘法
    OP_TILING_CHECK(CheckWorkSpaceOverflow(nodeName, numTokens, tilingData.hiddenBytes, tilingData.totalRecv,
                                           tilingData.hiddenDim) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check workspace overflow failed."), return ge::GRAPH_FAILED);
    // grad_unique_out / unique_local_entry_out 的 dim0 均须覆盖 unique 行数上界 min(totalRecv, numEntriesPerRank)
    OP_TILING_CHECK(
        CheckOutputCapacity(context, nodeName, tilingData.totalRecv, tilingData.numEntriesPerRank) != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(nodeName, "check output capacity failed."), return ge::GRAPH_FAILED);

    // 不再按 maxR 最坏情况预留：实际 numRecv 通常 ≈ numTokens。落地缓冲 = stageRows 行。
    tilingData.stageRows = tilingData.totalRecv;
    tilingData.chunkRows = 0;
    tilingData.stageAccumRows = 0;
    const int64_t hiddenBytes = std::max<int64_t>(tilingData.hiddenBytes, 1);
    const int64_t fullLandingBytes = tilingData.totalRecv * hiddenBytes;
    const bool multiStageCapable = fullLandingBytes > ENGRAM_GRAD_MULTI_STAGE_THRESHOLD_BYTES;
    const int64_t stageBudgetRows = std::max<int64_t>(ENGRAM_GRAD_STAGE_BUDGET_BYTES / hiddenBytes, 1);
    int64_t stageRows = std::max<int64_t>(std::min(stageBudgetRows, (tilingData.totalRecv + 1) / 2), 1);
    int64_t alignRows =
        static_cast<int64_t>(Mc2Kernel::UB_ALIGN) / std::gcd(hiddenBytes, static_cast<int64_t>(Mc2Kernel::UB_ALIGN));
    stageRows = ((stageRows + alignRows - 1) / alignRows) * alignRows;
    if (tilingData.aivNum <= ENGRAM_GRAD_SERIAL_AIV_NUM || !multiStageCapable || stageRows >= tilingData.totalRecv) {
        stageRows = tilingData.totalRecv;
    }
    if (stageRows < tilingData.totalRecv) {
        tilingData.stageRows = stageRows;
        tilingData.chunkRows = stageRows;
    }
    if (tilingData.chunkRows > 0 && tilingData.outputDtype != static_cast<int32_t>(ge::DT_FLOAT)) {
        const int64_t tableRows = std::min<int64_t>(tilingData.numEntriesPerRank, tilingData.totalRecv);
        const int64_t tableBytes = tableRows * tilingData.hiddenDim * static_cast<int64_t>(sizeof(float));
        const int64_t ringBytes = Mc2Kernel::STAGE_BUF_NUM * tilingData.chunkRows * hiddenBytes;
        // chunkRows>0 时 ringBytes(<= 2GiB) < fullLandingBytes(> 4GiB)，减法不溢出；避免 ring+table 求和溢出
        if (tableBytes < fullLandingBytes - ringBytes) {
            tilingData.stageAccumRows = tableRows;
        } else {
            tilingData.stageRows = tilingData.totalRecv;
            tilingData.chunkRows = 0;
        }
    }

    const int64_t predictChunkRows = std::min(stageBudgetRows, (tilingData.totalRecv + 1) / 2);
    const int64_t predictedRecv =
        (tilingData.rankSize > 0U) ? tilingData.totalRecv / static_cast<int64_t>(tilingData.rankSize) : 0;
    uint32_t sortCoreDivisor = SORT_CORE_DIVISOR;
    if (multiStageCapable && predictedRecv > Mc2Kernel::STAGE_BUF_NUM * predictChunkRows) {
        sortCoreDivisor = SORT_CORE_DIVISOR_MULTI_STAGE;
    }
    OP_LOGD(nodeName,
            "grad landing: totalRecv=%lld, numTokens=%lld, predictedRecv=%lld, fullLanding=%lld, "
            "capable=%d -> stageRows=%lld, "
            "chunkRows=%lld, multiStage=%d, stageAccumRows=%lld, sortCoreDivisor=%u",
            tilingData.totalRecv, tilingData.numTokens, predictedRecv, fullLandingBytes,
            static_cast<int32_t>(multiStageCapable), tilingData.stageRows, tilingData.chunkRows,
            static_cast<int32_t>(tilingData.chunkRows > 0), tilingData.stageAccumRows, sortCoreDivisor);

    uint64_t sortTileCalibReserve =
        Mc2Kernel::HCOMM_INIT_SIZE +
        static_cast<uint64_t>(AlignTo(static_cast<int64_t>(rankSize) * Mc2Kernel::STATE_OFFSET, Mc2Kernel::UB_ALIGN)) +
        A2A_COPY_BUFFER_NUM * Mc2Kernel::A2A_COPY_HALF_BYTES +
        SORT_CALIB_ENTRY_BATCH_NUM * Mc2Kernel::ENTRY_BATCH_CAP * sizeof(int32_t);
    OP_TILING_CHECK(
        CalcSortLibTiling(nodeName, totalRecv, sortTileCalibReserve, sortCoreDivisor, tilingData) != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(nodeName, "CalcSortLibTiling failed."), return ge::GRAPH_FAILED);

    OP_LOGD(nodeName, "gradSubBatch=%u chunkElems=%u (hiddenBytes=%lld, hiddenDim=%lld, maxByPong=%u)",
            tilingData.gradSubBatch, tilingData.chunkElems, tilingData.hiddenBytes, tilingData.hiddenDim,
            pool.maxByPong);
    OP_LOGD(nodeName, "permanentUb=%llu (status=%u, temp=%u, indices=%u)", permanentUb, plan.statusBytes, tempBytes,
            plan.indicesBytes);

    OP_LOGD(nodeName,
            "SetTilingData: numTokens=%lld, hiddenDim=%lld, numEntriesPerRank=%d, hiddenBytes=%lld, "
            "ubSize=%llu, rankSize=%u, totalRecv=%lld, commBufferSize=%lld",
            tilingData.numTokens, tilingData.hiddenDim, tilingData.numEntriesPerRank, tilingData.hiddenBytes,
            tilingData.ubSize, tilingData.rankSize, tilingData.totalRecv, tilingData.commBufferSize);
    return ge::GRAPH_SUCCESS;
}

void EngramFetchGradTiling::SetTilingKey(gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();
    const uint64_t tilingKey = GET_TPL_TILING_KEY(ENGRAM_FETCH_GRAD_DEFAULT_MODE);
    context->SetTilingKey(tilingKey);
    OP_LOGD(nodeName, "tilingKey is [%llu] in engram_fetch_grad.", tilingKey);
}

ge::graphStatus EngramFetchGradTiling::CheckWorkSpaceOverflow(const char* nodeName, int64_t numTokens,
                                                              int64_t hiddenBytes, int64_t totalRecv, int64_t hiddenDim)
{
    OP_TILING_CHECK(
        numTokens > 0 && hiddenBytes > INT64_MAX / numTokens,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            nodeName, "workspace", "invalid",
            CreateErrorMsg("workspace overflow: numTokens=%lld, hiddenBytes=%lld", numTokens, hiddenBytes).data()),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        totalRecv > 0 && hiddenBytes > INT64_MAX / totalRecv,
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{
                nodeName, CreateErrorMsg("workspace overflow: totalRecv=%lld, hiddenBytes=%lld", totalRecv, hiddenBytes)
                              .data()})),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        totalRecv > 0 && hiddenDim > INT64_MAX / totalRecv,
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{
                nodeName,
                CreateErrorMsg("workspace overflow: totalRecv=%lld, hiddenDim=%lld", totalRecv, hiddenDim).data()})),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        totalRecv > 0 && hiddenDim > (INT64_MAX / static_cast<int64_t>(sizeof(float))) / totalRecv,
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{
                nodeName,
                CreateErrorMsg("workspace overflow: totalRecv=%lld, hiddenDim=%lld", totalRecv, hiddenDim).data()})),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

int64_t EngramFetchGradTiling::CalcSortWorkspaceBytes(const EngramFetchGradTilingData& tilingData, int64_t count)
{
    int64_t wsSortCompanion = AlignTo(count * static_cast<int64_t>(sizeof(int32_t)), Mc2Kernel::UB_ALIGN);
    constexpr int64_t SOFT_BARRIER_MAX_GENS = static_cast<int64_t>(Mc2Kernel::SOFT_BARRIER_MAX_GENS);
    int64_t wsSortBarrier =
        SOFT_BARRIER_MAX_GENS *
        AlignTo(static_cast<int64_t>(tilingData.aivNum) * Mc2Kernel::STATE_OFFSET, Mc2Kernel::UB_ALIGN);
    return wsSortCompanion + CalcRadixSortSegsBytes(tilingData.sortTileCount, tilingData.sortNumTileData, count) +
           wsSortBarrier;
}

ge::graphStatus EngramFetchGradTiling::CalcSortWorkspaceTotal(const char* nodeName,
                                                              const EngramFetchGradTilingData& tilingData,
                                                              int64_t totalRecv, int64_t& sortTotal)
{
    OP_TILING_CHECK(totalRecv > INT64_MAX / static_cast<int64_t>(sizeof(int32_t)),
                    OP_LOGE_WITHOUT_REPORT(nodeName, "sort companion overflow: totalRecv=%lld", totalRecv),
                    return ge::GRAPH_FAILED);
    sortTotal = CalcSortWorkspaceBytes(tilingData, totalRecv);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchGradTiling::SetWorkSpace(gert::TilingContext* context,
                                                    const EngramFetchGradTilingData& tilingData)
{
    const char* nodeName = context->GetNodeName();
    size_t* workSpaces = context->GetWorkspaceSizes(1);
    OP_TILING_CHECK(workSpaces == nullptr,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{nodeName, "workSpaces is nullptr."})),
                    return ge::GRAPH_FAILED);

    int64_t numRanks = static_cast<int64_t>(tilingData.rankSize);
    int64_t numTokens = tilingData.numTokens;
    int64_t hiddenBytes = tilingData.hiddenBytes;
    int64_t totalRecv = tilingData.totalRecv;
    int64_t stageRows = tilingData.stageRows; // 落地缓冲行数(多阶段复用同一缓冲)
    int64_t chunkRows = tilingData.chunkRows;

    OP_TILING_CHECK(
        CheckWorkSpaceOverflow(nodeName, numTokens, hiddenBytes, totalRecv, tilingData.hiddenDim) != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(nodeName, "check workspace overflow failed."), return ge::GRAPH_FAILED);

    int64_t wsGradSorted = AlignTo(numTokens * hiddenBytes, Mc2Kernel::UB_ALIGN);
    int64_t wsRecvGrad =
        AlignTo(stageRows * ((chunkRows > 0) ? Mc2Kernel::STAGE_BUF_NUM : 1) * hiddenBytes, Mc2Kernel::UB_ALIGN);
    int64_t wsStageSync = (chunkRows > 0) ? ENGRAM_GRAD_STAGE_SYNC_BYTES : 0;
    // 非 fp32 输出的跨块 fp32 部分和表：stageAccumRows 行(= unique 数上界) × hiddenDim fp32
    int64_t wsStageAccum =
        (chunkRows > 0) ?
            AlignTo(tilingData.stageAccumRows * tilingData.hiddenDim * static_cast<int64_t>(sizeof(float)),
                    Mc2Kernel::UB_ALIGN) :
            0;
    int64_t wsSdispls = numRanks * Mc2Kernel::UB_ALIGN;
    int64_t wsRdispls = numRanks * Mc2Kernel::UB_ALIGN;
    int64_t wsCounterScratch = static_cast<int64_t>(tilingData.aivNum) * Mc2Kernel::UB_ALIGN;
    constexpr int64_t kFlagScratchBytes = 32;
    int64_t wsFlagScratch = kFlagScratchBytes;
    int64_t coreArrayAligned = AlignTo(static_cast<int64_t>(tilingData.aivNum) * sizeof(int32_t), Mc2Kernel::UB_ALIGN);
    int64_t wsSegCount = coreArrayAligned;
    int64_t wsCoreStart = coreArrayAligned;

    int64_t wsSortTotal = 0;
    OP_TILING_CHECK(CalcSortWorkspaceTotal(nodeName, tilingData, totalRecv, wsSortTotal) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "calc sort workspace total failed."), return ge::GRAPH_FAILED);

    // 排序结果单独保存，避免覆盖下次反向仍需使用的分组索引。
    const int64_t wsKeys = tilingData.dedupMode != 0U ?
                               AlignTo(totalRecv * static_cast<int64_t>(sizeof(int32_t)), Mc2Kernel::UB_ALIGN) :
                               0;
    int64_t wsTotal = wsKeys + wsGradSorted + wsRecvGrad + wsStageSync + wsStageAccum + wsSdispls + wsRdispls +
                      wsCounterScratch + wsFlagScratch + wsSegCount + wsCoreStart + wsSortTotal;
    wsTotal = AlignTo(wsTotal, BUFFER_ALIGNMENT);
    wsTotal += SYSTEM_NEED_WORKSPACE;

    workSpaces[0] = static_cast<size_t>(wsTotal);
    OP_LOGD(nodeName,
            "backward workspace: gradSorted=%lld, recvGrad(stageRows=%lld, bufs=%d)=%lld, "
            "stageSync/Accum=%lld/%lld, sdispls=%lld, rdispls=%lld, counterScratch=%lld, flagScratch=%lld, total=%zu",
            wsGradSorted, stageRows, (chunkRows > 0) ? Mc2Kernel::STAGE_BUF_NUM : 1, wsRecvGrad, wsStageSync,
            wsStageAccum, wsSdispls, wsRdispls, wsCounterScratch, wsFlagScratch, workSpaces[0]);
    return ge::GRAPH_SUCCESS;
}
} // namespace Mc2Tiling
