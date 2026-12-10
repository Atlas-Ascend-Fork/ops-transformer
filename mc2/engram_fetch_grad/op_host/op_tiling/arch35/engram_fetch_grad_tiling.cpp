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
 * \file engram_fetch_grad_tiling.cpp
 * \brief host侧tiling实现 — EngramFetchGrad
 *        校验 7 input + 3 output（dtype/shape/format）
 *        hiddenBytes 按 fp32 计算（反向 FP32 聚合）
 *        rankSize 从 sendCounts dim0 获取
 *        totalRecv 从 recvLocalEntry dim0 获取
 *        workspace: gradSorted + recvGrad + sdispls + rdispls
 *                 + counterScratch + flagScratch + 16MB
 */

#include <string>
#include <climits>
#include <cstdint>
#include <algorithm>
#include "mc2_log.h"
#include "../../../../common/op_kernel/engram_window.h"
#include "graph/utils/type_utils.h"
#include "register/op_def_registry.h"
#include "../../../op_kernel/engram_fetch_grad_tiling_data.h"
#include "../../../op_kernel/engram_fetch_grad_tiling_key.h"

using namespace AscendC;
using namespace ge;

namespace Mc2Tiling {
constexpr uint32_t IN_COMM_CONTEXT = 0U;
constexpr uint32_t IN_GRAD_FETCHED = 1U;
constexpr uint32_t IN_PERM = 2U;
constexpr uint32_t IN_SEND_COUNTS = 3U;
constexpr uint32_t IN_RECV_COUNTS = 4U;
constexpr uint32_t IN_RECV_LOCAL_ENTRY = 5U;
constexpr uint32_t IN_NUM_RECV = 6U;
constexpr uint32_t OUT_GRAD_UNIQUE = 0U;
constexpr uint32_t OUT_UNIQUE_LOCAL_ENTRY = 1U;
constexpr uint32_t OUT_NUM_UNIQUE = 2U;

constexpr uint32_t ATTR_NUM_ENTRIES_PER_RANK = 0U;
constexpr uint32_t ATTR_COMM_BUFFER_SIZE = 1U;

constexpr uint32_t DIM_ONE = 1U;
constexpr uint32_t DIM_TWO = 2U;
constexpr uint32_t SYSTEM_NEED_WORKSPACE = 16U * 1024 * 1024;
constexpr int64_t SIMT_DCACHE_SIZE = 64 * 1024LL;
// grad 子批行数 Host 侧预算上界（整行模式 / 去重池模式共用；Kernel 旧 tiling 兼容回落值 8 与此相互独立）
constexpr uint32_t gradSubBatchCap = 64U;
// SortLib numTileData 下界（grad 侧）；train 侧为 512（见 engram_fetch_tiling.cpp SORT_MIN_TILE_ELEMS）
constexpr uint64_t SORT_MIN_TILE_ELEMS = 64U;
// 每排序核的 tile 份数（numTile = ceil(totalRecv / (sortCoreCnt × 该值))）
constexpr uint32_t TILES_PER_SORT_CORE = 2U;
// 分轨排序核数 = aivNum / 该值（rail 版 F/O 分组后仅一半 v 核参与排序；chunk 版为 kSortCoreDivisor）
constexpr uint32_t RAIL_SORT_CORE_DIVISOR = 2U;

constexpr int64_t BUFFER_ALIGNMENT = 2 * 1024 * 1024;
constexpr uint32_t DOUBLE_BUFFER_NUM = 2U;
constexpr uint32_t HALF_DTYPE_BYTES = 2U;
constexpr uint32_t DUAL_SEG_NUM = 2U;
constexpr uint32_t SCHEDULE_MODE_BATCH = 1U;
constexpr uint32_t A2A_COPY_BUFFER_NUM = 2U;
constexpr uint32_t SORT_CALIB_ENTRY_BATCH_NUM = 2U;

static const std::vector<ge::DataType> GRAD_DTYPE_LIST = {ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT};

static bool IsContains(const std::vector<ge::DataType>& list, ge::DataType value)
{
    return std::find(list.begin(), list.end(), value) != list.end();
}

static int64_t CeilDiv(int64_t x, int64_t y)
{
    return (x + y - 1) / y;
}

static int64_t AlignTo(int64_t x, int64_t y)
{
    return CeilDiv(x, y) * y;
}

static void PrintEngramFetchGradTilingData(const EngramFetchGradTilingData* tilingData, const char* nodeName)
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

static ge::graphStatus CheckTensorPtrNullptr(const gert::TilingContext* context)
{
    auto commContextDesc = context->GetInputDesc(IN_COMM_CONTEXT);
    auto gradDesc = context->GetInputDesc(IN_GRAD_FETCHED);
    auto permDesc = context->GetInputDesc(IN_PERM);
    auto sendCountsDesc = context->GetInputDesc(IN_SEND_COUNTS);
    auto recvCountsDesc = context->GetInputDesc(IN_RECV_COUNTS);
    auto recvLocalEntryDesc = context->GetInputDesc(IN_RECV_LOCAL_ENTRY);
    auto numRecvDesc = context->GetInputDesc(IN_NUM_RECV);
    auto gradUniqueDesc = context->GetOutputDesc(OUT_GRAD_UNIQUE);
    auto uniqueLocalEntryDesc = context->GetOutputDesc(OUT_UNIQUE_LOCAL_ENTRY);
    auto numUniqueDesc = context->GetOutputDesc(OUT_NUM_UNIQUE);

    OP_CHECK_NULL_WITH_CONTEXT(context, commContextDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, permDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, sendCountsDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, recvCountsDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, recvLocalEntryDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, numRecvDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradUniqueDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, uniqueLocalEntryDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, numUniqueDesc);

    return ge::GRAPH_SUCCESS;
}

// commContext dtype 校验（int32）
static ge::graphStatus CheckCommContextDtype(const gert::TilingContext* context, const char* nodeName)
{
    auto commContextDesc = context->GetInputDesc(IN_COMM_CONTEXT);
    OP_CHECK_NULL_WITH_CONTEXT(context, commContextDesc);
    OP_TILING_CHECK(commContextDesc->GetDataType() != ge::DT_INT32,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(nodeName, "commContext",
                                                          Ops::Base::ToString(commContextDesc->GetDataType()).c_str(),
                                                          "The dtype of commContext must be DT_INT32."),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// gradFetched dtype 校验（bf16/fp16/fp32）
static ge::graphStatus CheckGradFetchedDtype(const gert::TilingContext* context, const char* nodeName)
{
    auto gradDesc = context->GetInputDesc(IN_GRAD_FETCHED);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradDesc);
    OP_TILING_CHECK(!IsContains(GRAD_DTYPE_LIST, gradDesc->GetDataType()),
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        nodeName, "gradFetched", Ops::Base::ToString(gradDesc->GetDataType()).c_str(),
                        "The dtype of gradFetched must be DT_BF16, DT_FLOAT16 or DT_FLOAT."),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// perm/sendCounts/recvCounts dtype 校验（int32）
static ge::graphStatus CheckCountsDtype(const gert::TilingContext* context, const char* nodeName)
{
    auto permDesc = context->GetInputDesc(IN_PERM);
    OP_CHECK_NULL_WITH_CONTEXT(context, permDesc);
    OP_TILING_CHECK(
        permDesc->GetDataType() != ge::DT_INT32,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(nodeName, "perm", Ops::Base::ToString(permDesc->GetDataType()).c_str(),
                                              "The dtype of perm must be DT_INT32."),
        return ge::GRAPH_FAILED);

    auto sendCountsDesc = context->GetInputDesc(IN_SEND_COUNTS);
    OP_CHECK_NULL_WITH_CONTEXT(context, sendCountsDesc);
    OP_TILING_CHECK(sendCountsDesc->GetDataType() != ge::DT_INT32,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(nodeName, "sendCounts",
                                                          Ops::Base::ToString(sendCountsDesc->GetDataType()).c_str(),
                                                          "The dtype of sendCounts must be DT_INT32."),
                    return ge::GRAPH_FAILED);

    auto recvCountsDesc = context->GetInputDesc(IN_RECV_COUNTS);
    OP_CHECK_NULL_WITH_CONTEXT(context, recvCountsDesc);
    OP_TILING_CHECK(recvCountsDesc->GetDataType() != ge::DT_INT32,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(nodeName, "recvCounts",
                                                          Ops::Base::ToString(recvCountsDesc->GetDataType()).c_str(),
                                                          "The dtype of recvCounts must be DT_INT32."),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// recvLocalEntry/numRecv dtype 校验（int32）
static ge::graphStatus CheckEntryDtype(const gert::TilingContext* context, const char* nodeName)
{
    auto recvLocalEntryDesc = context->GetInputDesc(IN_RECV_LOCAL_ENTRY);
    OP_CHECK_NULL_WITH_CONTEXT(context, recvLocalEntryDesc);
    OP_TILING_CHECK(recvLocalEntryDesc->GetDataType() != ge::DT_INT32,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        nodeName, "recvLocalEntry", Ops::Base::ToString(recvLocalEntryDesc->GetDataType()).c_str(),
                        "The dtype of recvLocalEntry must be DT_INT32."),
                    return ge::GRAPH_FAILED);
    auto numRecvDesc = context->GetInputDesc(IN_NUM_RECV);
    OP_CHECK_NULL_WITH_CONTEXT(context, numRecvDesc);
    OP_TILING_CHECK(numRecvDesc->GetDataType() != ge::DT_INT32,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(nodeName, "numRecv",
                                                          Ops::Base::ToString(numRecvDesc->GetDataType()).c_str(),
                                                          "The dtype of numRecv must be DT_INT32."),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// gradUniqueOut dtype 校验（bf16/fp16/fp32）
static ge::graphStatus CheckGradUniqueDtype(const gert::TilingContext* context, const char* nodeName)
{
    auto gradUniqueDesc = context->GetOutputDesc(OUT_GRAD_UNIQUE);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradUniqueDesc);
    OP_TILING_CHECK(!IsContains(GRAD_DTYPE_LIST, gradUniqueDesc->GetDataType()),
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        nodeName, "gradUniqueOut", Ops::Base::ToString(gradUniqueDesc->GetDataType()).c_str(),
                        "The dtype of gradUniqueOut must be DT_BF16, DT_FLOAT16 or DT_FLOAT."),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// uniqueLocalEntryOut/numUniqueOut dtype 校验（int32）
static ge::graphStatus CheckUniqueOutputsDtype(const gert::TilingContext* context, const char* nodeName)
{
    auto uniqueLocalEntryDesc = context->GetOutputDesc(OUT_UNIQUE_LOCAL_ENTRY);
    OP_CHECK_NULL_WITH_CONTEXT(context, uniqueLocalEntryDesc);
    OP_TILING_CHECK(
        uniqueLocalEntryDesc->GetDataType() != ge::DT_INT32,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(nodeName, "uniqueLocalEntryOut",
                                              Ops::Base::ToString(uniqueLocalEntryDesc->GetDataType()).c_str(),
                                              "The dtype of uniqueLocalEntryOut must be DT_INT32."),
        return ge::GRAPH_FAILED);

    auto numUniqueDesc = context->GetOutputDesc(OUT_NUM_UNIQUE);
    OP_CHECK_NULL_WITH_CONTEXT(context, numUniqueDesc);
    OP_TILING_CHECK(numUniqueDesc->GetDataType() != ge::DT_INT32,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(nodeName, "numUniqueOut",
                                                          Ops::Base::ToString(numUniqueDesc->GetDataType()).c_str(),
                                                          "The dtype of numUniqueOut must be DT_INT32."),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 7 input + 3 output dtype 校验：按张量分组串行校验
static ge::graphStatus CheckTensorDataType(const gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();

    OP_TILING_CHECK(CheckCommContextDtype(context, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check commContext dtype failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckGradFetchedDtype(context, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check gradFetched dtype failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckCountsDtype(context, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check perm/sendCounts/recvCounts dtype failed."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckEntryDtype(context, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check recvLocalEntry/numRecv dtype failed."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckGradUniqueDtype(context, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check gradUniqueOut dtype failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckUniqueOutputsDtype(context, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check uniqueLocalEntryOut/numUniqueOut dtype failed."),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// commContext: 1D, dim0 > 0
static ge::graphStatus CheckCommContextShape(const gert::TilingContext* context, const char* nodeName)
{
    const gert::StorageShape* commContextShape = context->GetInputShape(IN_COMM_CONTEXT);
    OP_TILING_CHECK(commContextShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "commContext"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        commContextShape->GetStorageShape().GetDimNum() != DIM_ONE,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            nodeName, "commContext", (std::to_string(commContextShape->GetStorageShape().GetDimNum()) + "D").c_str(),
            "The shape dim of commContext must be 1D."),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        commContextShape->GetStorageShape().GetDim(0) <= 0,
        OP_LOGE_FOR_INVALID_VALUE(
            nodeName, "commContext",
            (std::string("dim0=") + std::to_string(commContextShape->GetStorageShape().GetDim(0))).c_str(), "> 0"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// gradFetched: 2D (T, H)，取 numTokens/hiddenDim
static ge::graphStatus CheckGradShape(const gert::TilingContext* context, const char* nodeName, int64_t& numTokens,
                                      int64_t& hiddenDim)
{
    const gert::StorageShape* gradShape = context->GetInputShape(IN_GRAD_FETCHED);
    OP_TILING_CHECK(gradShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "gradFetched"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        gradShape->GetStorageShape().GetDimNum() != DIM_TWO,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            nodeName, "gradFetched", (std::to_string(gradShape->GetStorageShape().GetDimNum()) + "D").c_str(),
            "The shape dim of gradFetched must be 2D."),
        return ge::GRAPH_FAILED);
    numTokens = gradShape->GetStorageShape().GetDim(0);
    OP_TILING_CHECK(numTokens < 0,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "gradFetched",
                                              (std::string("dim0=") + std::to_string(numTokens)).c_str(), ">= 0"),
                    return ge::GRAPH_FAILED);
    hiddenDim = gradShape->GetStorageShape().GetDim(1);
    OP_TILING_CHECK(hiddenDim <= 0,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "gradFetched",
                                              (std::string("dim1=") + std::to_string(hiddenDim)).c_str(), "> 0"),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// perm: 1D (T,), dim0 == numTokens
static ge::graphStatus CheckPermShape(const gert::TilingContext* context, const char* nodeName, int64_t numTokens)
{
    const gert::StorageShape* permShape = context->GetInputShape(IN_PERM);
    OP_TILING_CHECK(permShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "perm"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(permShape->GetStorageShape().GetDimNum() != DIM_ONE,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        nodeName, "perm", (std::to_string(permShape->GetStorageShape().GetDimNum()) + "D").c_str(),
                        "The shape dim of perm must be 1D."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        permShape->GetStorageShape().GetDim(0) != numTokens,
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            nodeName, "perm", (std::string("dim0=") + std::to_string(permShape->GetStorageShape().GetDim(0))).c_str(),
            (std::string("dim0 must equal gradFetched dim0=") + std::to_string(numTokens)).c_str()),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

constexpr uint32_t SEND_COUNTS_ALIGN_FACTOR = 8U;

// sendCounts: 1D (W,)，W = dim0/8，取 rankSize
static ge::graphStatus CheckSendCountsShape(const gert::TilingContext* context, const char* nodeName,
                                            uint32_t& rankSize)
{
    const gert::StorageShape* sendCountsShape = context->GetInputShape(IN_SEND_COUNTS);
    OP_TILING_CHECK(sendCountsShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "sendCounts"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        sendCountsShape->GetStorageShape().GetDimNum() != DIM_ONE,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            nodeName, "sendCounts", (std::to_string(sendCountsShape->GetStorageShape().GetDimNum()) + "D").c_str(),
            "The shape dim of sendCounts must be 1D."),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        sendCountsShape->GetStorageShape().GetDim(0) <= 0,
        OP_LOGE_FOR_INVALID_VALUE(
            nodeName, "sendCounts",
            (std::string("dim0=") + std::to_string(sendCountsShape->GetStorageShape().GetDim(0))).c_str(), "> 0"),
        return ge::GRAPH_FAILED);
    int64_t sendCountsDim0 = sendCountsShape->GetStorageShape().GetDim(0);
    OP_TILING_CHECK(sendCountsDim0 % SEND_COUNTS_ALIGN_FACTOR != 0,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "sendCounts.dim0", std::to_string(sendCountsDim0).c_str(),
                                              (std::string("must be multiple of SEND_COUNTS_ALIGN_FACTOR(") +
                                               std::to_string(SEND_COUNTS_ALIGN_FACTOR) + ")")
                                                  .c_str()),
                    return ge::GRAPH_FAILED);
    // 上界校验：与 Mc2Kernel::MAX_QP_SIZE（tiling_data.h）同源，同时保证 Kernel 侧 displs 批量写
    // blockLen(numRanks*32) 不超过 uint16 上限 65535、UB 常驻区可控
    const int64_t ranks = sendCountsDim0 / SEND_COUNTS_ALIGN_FACTOR;
    OP_TILING_CHECK(ranks > Mc2Kernel::MAX_QP_SIZE,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "rankSize", std::to_string(ranks).c_str(),
                                              (std::string("<= ") + std::to_string(Mc2Kernel::MAX_QP_SIZE)).c_str()),
                    return ge::GRAPH_FAILED);
    rankSize = static_cast<uint32_t>(ranks);
    return ge::GRAPH_SUCCESS;
}

// recvCounts: 1D (W,), dim0 > 0
static ge::graphStatus CheckRecvCountsShape(const gert::TilingContext* context, const char* nodeName, uint32_t rankSize)
{
    const gert::StorageShape* recvCountsShape = context->GetInputShape(IN_RECV_COUNTS);
    OP_TILING_CHECK(recvCountsShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "recvCounts"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        recvCountsShape->GetStorageShape().GetDimNum() != DIM_ONE,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            nodeName, "recvCounts", (std::to_string(recvCountsShape->GetStorageShape().GetDimNum()) + "D").c_str(),
            "The shape dim of recvCounts must be 1D."),
        return ge::GRAPH_FAILED);
    const int64_t recvCountsDim0 = recvCountsShape->GetStorageShape().GetDim(0);
    OP_TILING_CHECK(recvCountsDim0 <= 0,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "recvCounts",
                                              (std::string("dim0=") + std::to_string(recvCountsDim0)).c_str(), "> 0"),
                    return ge::GRAPH_FAILED);
    // recvCounts 紧排，每个 rank 对应一项。
    OP_TILING_CHECK(
        recvCountsDim0 != static_cast<int64_t>(rankSize),
        OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON(
            nodeName, "recvCounts and sendCounts",
            ("dim0=" + std::to_string(recvCountsDim0) +
             " and dim0=" + std::to_string(rankSize * SEND_COUNTS_ALIGN_FACTOR))
                .c_str(),
            ("recvCounts.dim0 must equal sendCounts.dim0 / " + std::to_string(SEND_COUNTS_ALIGN_FACTOR)).c_str()),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// recvLocalEntry: 1D (R,)，取 totalRecv
static ge::graphStatus CheckRecvLocalEntryShape(const gert::TilingContext* context, const char* nodeName,
                                                int64_t& totalRecv)
{
    const gert::StorageShape* recvLocalEntryShape = context->GetInputShape(IN_RECV_LOCAL_ENTRY);
    OP_TILING_CHECK(recvLocalEntryShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "recvLocalEntry"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(recvLocalEntryShape->GetStorageShape().GetDimNum() != DIM_ONE,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        nodeName, "recvLocalEntry",
                        (std::to_string(recvLocalEntryShape->GetStorageShape().GetDimNum()) + "D").c_str(),
                        "The shape dim of recvLocalEntry must be 1D."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        recvLocalEntryShape->GetStorageShape().GetDim(0) < 0,
        OP_LOGE_FOR_INVALID_VALUE(
            nodeName, "recvLocalEntry",
            (std::string("dim0=") + std::to_string(recvLocalEntryShape->GetStorageShape().GetDim(0))).c_str(), ">= 0"),
        return ge::GRAPH_FAILED);
    totalRecv = recvLocalEntryShape->GetStorageShape().GetDim(0);
    return ge::GRAPH_SUCCESS;
}

// numRecv: 1D, dim0 == 1
static ge::graphStatus CheckNumRecvShape(const gert::TilingContext* context, const char* nodeName)
{
    const gert::StorageShape* numRecvShape = context->GetInputShape(IN_NUM_RECV);
    OP_TILING_CHECK(numRecvShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "numRecv"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        numRecvShape->GetStorageShape().GetDimNum() != DIM_ONE,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            nodeName, "numRecv", (std::to_string(numRecvShape->GetStorageShape().GetDimNum()) + "D").c_str(),
            "The shape dim of numRecv must be 1D."),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(numRecvShape->GetStorageShape().GetDim(0) != 1,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        nodeName, "numRecv",
                        (std::string("dim0=") + std::to_string(numRecvShape->GetStorageShape().GetDim(0))).c_str(),
                        "dim0 must be 1."),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// gradUniqueOut: 2D
static ge::graphStatus CheckGradUniqueOutShape(const gert::TilingContext* context, const char* nodeName)
{
    const gert::StorageShape* gradUniqueShape = context->GetOutputShape(OUT_GRAD_UNIQUE);
    OP_TILING_CHECK(gradUniqueShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "gradUniqueOut"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        gradUniqueShape->GetStorageShape().GetDimNum() != DIM_TWO,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            nodeName, "gradUniqueOut", (std::to_string(gradUniqueShape->GetStorageShape().GetDimNum()) + "D").c_str(),
            "The shape dim of gradUniqueOut must be 2D."),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// uniqueLocalEntryOut: 1D; numUniqueOut: 1D, dim0 == 1
static ge::graphStatus CheckOutputEntryShapes(const gert::TilingContext* context, const char* nodeName)
{
    const gert::StorageShape* uniqueLocalEntryShape = context->GetOutputShape(OUT_UNIQUE_LOCAL_ENTRY);
    OP_TILING_CHECK(uniqueLocalEntryShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "uniqueLocalEntryOut"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(uniqueLocalEntryShape->GetStorageShape().GetDimNum() != DIM_ONE,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        nodeName, "uniqueLocalEntryOut",
                        (std::to_string(uniqueLocalEntryShape->GetStorageShape().GetDimNum()) + "D").c_str(),
                        "The shape dim of uniqueLocalEntryOut must be 1D."),
                    return ge::GRAPH_FAILED);

    const gert::StorageShape* numUniqueShape = context->GetOutputShape(OUT_NUM_UNIQUE);
    OP_TILING_CHECK(numUniqueShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "numUniqueOut"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        numUniqueShape->GetStorageShape().GetDimNum() != DIM_ONE,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            nodeName, "numUniqueOut", (std::to_string(numUniqueShape->GetStorageShape().GetDimNum()) + "D").c_str(),
            "The shape dim of numUniqueOut must be 1D."),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(numUniqueShape->GetStorageShape().GetDim(0) != 1,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        nodeName, "numUniqueOut",
                        (std::string("dim0=") + std::to_string(numUniqueShape->GetStorageShape().GetDim(0))).c_str(),
                        "dim0 must be 1."),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 输入/输出 shape 校验并按张量分组提取关键规模（numTokens/rankSize/totalRecv/hiddenDim）
static ge::graphStatus CheckTensorDim(const gert::TilingContext* context, int64_t& numTokens, uint32_t& rankSize,
                                      int64_t& totalRecv, int64_t& hiddenDim)
{
    const char* nodeName = context->GetNodeName();

    OP_TILING_CHECK(CheckCommContextShape(context, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check commContext shape failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckGradShape(context, nodeName, numTokens, hiddenDim) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check gradFetched shape failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckPermShape(context, nodeName, numTokens) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check perm shape failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckSendCountsShape(context, nodeName, rankSize) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check sendCounts shape failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRecvCountsShape(context, nodeName, rankSize) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check recvCounts shape failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRecvLocalEntryShape(context, nodeName, totalRecv) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check recvLocalEntry shape failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckNumRecvShape(context, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check numRecv shape failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckGradUniqueOutShape(context, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check gradUniqueOut shape failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckOutputEntryShapes(context, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check output entry shapes failed."), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// 主干输入 commContext/gradFetched/perm/sendCounts 格式校验（均须 ND）
static ge::graphStatus CheckMainInputsFormat(const gert::TilingContext* context, const char* nodeName)
{
    auto commContextDesc = context->GetInputDesc(IN_COMM_CONTEXT);
    OP_CHECK_NULL_WITH_CONTEXT(context, commContextDesc);
    ge::Format commContextFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(commContextDesc->GetStorageFormat()));
    OP_TILING_CHECK(
        commContextFormat != ge::FORMAT_ND,
        OP_LOGE_FOR_INVALID_FORMAT(nodeName, "commContext", Ops::Base::ToString(commContextFormat).c_str(), "ND"),
        return ge::GRAPH_FAILED);

    auto gradFetchedDesc = context->GetInputDesc(IN_GRAD_FETCHED);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradFetchedDesc);
    ge::Format gradFetchedFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(gradFetchedDesc->GetStorageFormat()));
    OP_TILING_CHECK(
        gradFetchedFormat != ge::FORMAT_ND,
        OP_LOGE_FOR_INVALID_FORMAT(nodeName, "gradFetched", Ops::Base::ToString(gradFetchedFormat).c_str(), "ND"),
        return ge::GRAPH_FAILED);

    auto permDesc = context->GetInputDesc(IN_PERM);
    OP_CHECK_NULL_WITH_CONTEXT(context, permDesc);
    ge::Format permFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(permDesc->GetStorageFormat()));
    OP_TILING_CHECK(permFormat != ge::FORMAT_ND,
                    OP_LOGE_FOR_INVALID_FORMAT(nodeName, "perm", Ops::Base::ToString(permFormat).c_str(), "ND"),
                    return ge::GRAPH_FAILED);

    auto sendCountsDesc = context->GetInputDesc(IN_SEND_COUNTS);
    OP_CHECK_NULL_WITH_CONTEXT(context, sendCountsDesc);
    ge::Format sendCountsFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(sendCountsDesc->GetStorageFormat()));
    OP_TILING_CHECK(
        sendCountsFormat != ge::FORMAT_ND,
        OP_LOGE_FOR_INVALID_FORMAT(nodeName, "sendCounts", Ops::Base::ToString(sendCountsFormat).c_str(), "ND"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 辅助输入 recvCounts/recvLocalEntry/numRecv 格式校验（均须 ND）
static ge::graphStatus CheckAuxInputsFormat(const gert::TilingContext* context, const char* nodeName)
{
    auto recvCountsDesc = context->GetInputDesc(IN_RECV_COUNTS);
    OP_CHECK_NULL_WITH_CONTEXT(context, recvCountsDesc);
    ge::Format recvCountsFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(recvCountsDesc->GetStorageFormat()));
    OP_TILING_CHECK(
        recvCountsFormat != ge::FORMAT_ND,
        OP_LOGE_FOR_INVALID_FORMAT(nodeName, "recvCounts", Ops::Base::ToString(recvCountsFormat).c_str(), "ND"),
        return ge::GRAPH_FAILED);

    auto recvLocalEntryDesc = context->GetInputDesc(IN_RECV_LOCAL_ENTRY);
    OP_CHECK_NULL_WITH_CONTEXT(context, recvLocalEntryDesc);
    ge::Format recvLocalEntryFormat =
        static_cast<ge::Format>(ge::GetPrimaryFormat(recvLocalEntryDesc->GetStorageFormat()));
    OP_TILING_CHECK(
        recvLocalEntryFormat != ge::FORMAT_ND,
        OP_LOGE_FOR_INVALID_FORMAT(nodeName, "recvLocalEntry", Ops::Base::ToString(recvLocalEntryFormat).c_str(), "ND"),
        return ge::GRAPH_FAILED);
    auto numRecvDesc = context->GetInputDesc(IN_NUM_RECV);
    OP_CHECK_NULL_WITH_CONTEXT(context, numRecvDesc);
    ge::Format numRecvFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(numRecvDesc->GetStorageFormat()));
    OP_TILING_CHECK(numRecvFormat != ge::FORMAT_ND,
                    OP_LOGE_FOR_INVALID_FORMAT(nodeName, "numRecv", Ops::Base::ToString(numRecvFormat).c_str(), "ND"),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 输出 gradUniqueOut/uniqueLocalEntryOut/numUniqueOut 格式校验（均须 ND）
static ge::graphStatus CheckOutputsFormat(const gert::TilingContext* context, const char* nodeName)
{
    auto gradUniqueDesc = context->GetOutputDesc(OUT_GRAD_UNIQUE);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradUniqueDesc);
    ge::Format gradUniqueFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(gradUniqueDesc->GetStorageFormat()));
    OP_TILING_CHECK(
        gradUniqueFormat != ge::FORMAT_ND,
        OP_LOGE_FOR_INVALID_FORMAT(nodeName, "gradUniqueOut", Ops::Base::ToString(gradUniqueFormat).c_str(), "ND"),
        return ge::GRAPH_FAILED);

    auto uniqueLocalEntryDesc = context->GetOutputDesc(OUT_UNIQUE_LOCAL_ENTRY);
    OP_CHECK_NULL_WITH_CONTEXT(context, uniqueLocalEntryDesc);
    ge::Format uniqueLocalEntryFormat =
        static_cast<ge::Format>(ge::GetPrimaryFormat(uniqueLocalEntryDesc->GetStorageFormat()));
    OP_TILING_CHECK(uniqueLocalEntryFormat != ge::FORMAT_ND,
                    OP_LOGE_FOR_INVALID_FORMAT(nodeName, "uniqueLocalEntryOut",
                                               Ops::Base::ToString(uniqueLocalEntryFormat).c_str(), "ND"),
                    return ge::GRAPH_FAILED);

    auto numUniqueDesc = context->GetOutputDesc(OUT_NUM_UNIQUE);
    OP_CHECK_NULL_WITH_CONTEXT(context, numUniqueDesc);
    ge::Format numUniqueFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(numUniqueDesc->GetStorageFormat()));
    OP_TILING_CHECK(
        numUniqueFormat != ge::FORMAT_ND,
        OP_LOGE_FOR_INVALID_FORMAT(nodeName, "numUniqueOut", Ops::Base::ToString(numUniqueFormat).c_str(), "ND"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 7 input + 3 output format 校验：按张量分组串行校验
static ge::graphStatus CheckTensorFormat(const gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();

    OP_TILING_CHECK(CheckMainInputsFormat(context, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check main inputs format failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckAuxInputsFormat(context, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check aux inputs format failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckOutputsFormat(context, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check outputs format failed."), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingCheckEngramFetchGrad(const gert::TilingContext* context, int64_t& numTokens,
                                                  uint32_t& rankSize, int64_t& totalRecv, int64_t& hiddenDim)
{
    const char* nodeName = context->GetNodeName();

    OP_TILING_CHECK(CheckTensorPtrNullptr(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "params check nullptr failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckTensorDataType(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "params dataType is invalid."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        CheckTensorDim(context, numTokens, rankSize, totalRecv, hiddenDim) != ge::GRAPH_SUCCESS,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(nodeName, "input tensors and output tensors",
                                                 "The shape of an input tensor or output tensor is invalid"),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        CheckTensorFormat(context) != ge::GRAPH_SUCCESS,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(nodeName, "input tensors and output tensors",
                                                 "The format of an input tensor or output tensor is invalid"),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckAttrs(const gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();
    auto attrs = context->GetAttrs();
    OP_TILING_CHECK(attrs == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "attrs"), return ge::GRAPH_FAILED);

    auto numEntriesPerRankPtr = attrs->GetAttrPointer<int64_t>(ATTR_NUM_ENTRIES_PER_RANK);
    OP_TILING_CHECK(numEntriesPerRankPtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "num_entries_per_rank"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(*numEntriesPerRankPtr <= 0 || *numEntriesPerRankPtr > INT32_MAX,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "num_entries_per_rank",
                                              std::to_string(*numEntriesPerRankPtr).c_str(), "[1, INT32_MAX]"),
                    return ge::GRAPH_FAILED);

    auto commBufferSizePtr = attrs->GetAttrPointer<int64_t>(ATTR_COMM_BUFFER_SIZE);
    OP_TILING_CHECK(commBufferSizePtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "comm_buffer_size"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        *commBufferSizePtr <= 0,
        OP_LOGE_FOR_INVALID_VALUE(nodeName, "comm_buffer_size", std::to_string(*commBufferSizePtr).c_str(), "> 0"),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SetPlatformInfo(gert::TilingContext* context, EngramFetchGradTilingData& tilingData)
{
    const char* nodeName = context->GetNodeName();

    auto platformInfo = context->GetPlatformInfo();
    OPS_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    uint32_t aicNum = ascendcPlatform.GetCoreNumAic();
    // 平台信息异常时拦在 tiling 源头: a2a 死锁硬约束要求至少 2 个 v 核
    // (1 send + 1 recv 并发, credit 背压依赖对端 receiver 在场)
    OP_TILING_CHECK(
        aivNum < 2U,
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{
                nodeName,
                CreateErrorMsg("EngramFetchGrad requires at least 2 AIV cores, got aivNum=%u", aivNum).data()})),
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

// unique 池预算派生量（整行/分块模式容量判定共用）
struct UniquePoolLayout {
    uint32_t maxByPong;
    uint32_t accumNeed;
    uint32_t availableForPool;
    uint32_t uniqueEntryBytes;
    uint32_t fp32RowStride;
    bool needCast;
    bool fullRowFits;
};

// hiddenBytes/输入输出 dtype 布局与整行落池初判（输出非 fp32 时叠加 flush cast 越界判否）
static ge::graphStatus CalcHiddenBytesLayout(const gert::TilingContext* context, const char* nodeName,
                                             EngramFetchGradTilingData& tilingData, int64_t& bytesPerElem,
                                             bool& fullRowFits)
{
    // hiddenBytes 按输入 dtype（gradFetched）算，作为 a2a 交换 stride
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
    fullRowFits = tilingData.hiddenBytes <= static_cast<int64_t>(Mc2Kernel::GRAD_BUF_BYTES);
    tilingData.inputDtype = static_cast<int32_t>(inputDtype);

    auto gradUniqueDesc = context->GetOutputDesc(OUT_GRAD_UNIQUE);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradUniqueDesc);
    tilingData.outputDtype = static_cast<int32_t>(gradUniqueDesc->GetDataType());
    if (tilingData.outputDtype != static_cast<int32_t>(ge::DT_FLOAT)) {
        int64_t flushCastNeed =
            Mc2Kernel::FLUSH_CAST_HEAD_BYTES +
            DOUBLE_BUFFER_NUM *
                AlignTo(static_cast<int64_t>(tilingData.hiddenDim) * HALF_DTYPE_BYTES, Mc2Kernel::UB_ALIGN);
        if (flushCastNeed > Mc2Kernel::ENTRY_BUF_BYTES) {
            fullRowFits = false;
        }
    }
    return ge::GRAPH_SUCCESS;
}

// 常驻 UB 布局：状态槽/垫片/indices 暂存三者取最大，叠加 hcomm 初始化区
static void CalcUbPermanentLayout(uint32_t rankSize, const EngramFetchGradTilingData& tilingData, uint32_t& statusBytes,
                                  uint32_t& tempBytes, uint32_t& indicesBytes, uint64_t& permanentUb)
{
    statusBytes =
        static_cast<uint32_t>(AlignTo(static_cast<int64_t>(rankSize) * Mc2Kernel::STATE_OFFSET, Mc2Kernel::UB_ALIGN));
    tempBytes = statusBytes;
    if (tempBytes < (Mc2Kernel::ENTRY_BATCH_CAP * sizeof(int32_t))) {
        tempBytes = (Mc2Kernel::ENTRY_BATCH_CAP * sizeof(int32_t));
    }
    // displs 批量构造区：sdispl+rdispl 两段各 rankSize*32B
    uint32_t displsBatchBytes = DUAL_SEG_NUM * rankSize * Mc2Kernel::STATE_OFFSET;
    if (tempBytes < displsBatchBytes) {
        tempBytes = displsBatchBytes;
    }
    uint32_t coreArrayBytes = static_cast<uint32_t>(
        AlignTo(static_cast<int64_t>(tilingData.aivNum) * sizeof(int32_t) * DUAL_SEG_NUM, Mc2Kernel::UB_ALIGN));
    if (tempBytes < coreArrayBytes) {
        tempBytes = coreArrayBytes;
    }
    indicesBytes = (Mc2Kernel::IDX_BUF_BYTES > statusBytes) ? Mc2Kernel::IDX_BUF_BYTES : statusBytes;
    // countsBuf 暂存区：recvCounts + sendCounts（偏移 rankSize*32B + 长度 rankSize*32B）
    uint32_t stagingBytes = DUAL_SEG_NUM * rankSize * Mc2Kernel::STATE_OFFSET;
    if (indicesBytes < stagingBytes) {
        indicesBytes = stagingBytes;
    }
    permanentUb = Mc2Kernel::HCOMM_INIT_SIZE + statusBytes + tempBytes + indicesBytes;
}

// unique 池容量派生：整行模式各缓冲需求 + 池可用量（fullRowFits 在池不足时判否）
static UniquePoolLayout CalcUniquePoolLayout(const EngramFetchGradTilingData& tilingData, uint64_t permanentUb,
                                             bool fullRowFits)
{
    UniquePoolLayout pool;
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
    pool.availableForPool = static_cast<uint32_t>(tilingData.ubSize) - static_cast<uint32_t>(permanentUb);
    pool.uniqueEntryBytes = Mc2Kernel::FLUSH_CAST_HEAD_BYTES;
    if (tilingData.outputDtype != static_cast<int32_t>(ge::DT_FLOAT)) {
        pool.uniqueEntryBytes += DOUBLE_BUFFER_NUM * static_cast<uint32_t>(AlignTo(
                                                         tilingData.hiddenDim * HALF_DTYPE_BYTES, Mc2Kernel::UB_ALIGN));
    }
    // cast 缓冲行 stride 同样 32B 对齐（fp32 行）
    pool.fp32RowStride = static_cast<uint32_t>(
        AlignTo(static_cast<int64_t>(tilingData.hiddenDim) * sizeof(float), static_cast<int64_t>(Mc2Kernel::UB_ALIGN)));
    uint32_t minUniqueNeed = Mc2Kernel::GRAD_BUF_BYTES + pool.uniqueEntryBytes + pool.accumNeed +
                             (pool.needCast ? DOUBLE_BUFFER_NUM * pool.fp32RowStride : 0U);
    pool.fullRowFits = fullRowFits;
    if (minUniqueNeed > pool.availableForPool) {
        pool.fullRowFits = false;
    }
    return pool;
}

// 整行模式：按 cast 行容量与 ping 容量取小确定 grad 子批行数
static void CalcFullRowSubBatch(EngramFetchGradTilingData& tilingData, const UniquePoolLayout& pool)
{
    // 布局常量已收敛至 tiling_data.h（Mc2Kernel 单一权威定义），此处直接引用、不再镜像；
    // gradSubBatchCap（文件级常量）为 Host 侧预算上界
    tilingData.chunkElems = 0U;
    uint32_t availableForCast =
        pool.availableForPool - Mc2Kernel::GRAD_BUF_BYTES - pool.uniqueEntryBytes - pool.accumNeed;
    uint32_t maxByCast =
        pool.needCast ? (availableForCast / (pool.fp32RowStride * Mc2Kernel::ACCUM_BUF_COPIES)) : pool.maxByPong;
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
}

// 平台资源不足导致的 Tiling 失败属「合法输入下 Tiling 执行失败」，按 EZ1008 首报正式码；
// 裸 OP_LOGE 的宏体写死 EZ9999 内部码，不可用于对外首报（与 mega_moe arch92 同口径）。
static void ReportPlatformTilingFailure(const char* nodeName, const std::string& reason)
{
    OP_LOGE_WITHOUT_REPORT(nodeName, "%s", reason.c_str());
    const std::vector<const char*> msgKey = {"opName", "reason"};
    const std::vector<const char*> msgValue = {nodeName, reason.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1008", msgKey, msgValue);
}

// chunk 档位求解（rail/非 rail 共用，保证两路档位口径一致，避免手工同步分叉）：
// 从 HIDDEN_CHUNK_ELEMS 逐级减半（保持 2 的幂）直至预算可容纳；降至 CHUNK_ELEMS_FLOOR 仍不足
// 属平台资源不足，按 EZ1008 首报。kernel 侧按下发值动态分块（numChunks_ = ceil(hiddenDim/chunkElems)，
// 尾块单独处理），各 chunk 缓冲（chunkIn/Out/Fp32Stride、castBuf、accumBuf、uniqueEntryBytes）随档位
// 单调变小。成功时同步给出 gradSubBatch = GRAD_BUF_BYTES / chunkInStride（下限 1）。
constexpr uint32_t CHUNK_ELEMS_FLOOR = 128U; // 性能下限：fp32 stride 512B，再小则 chunk 数爆炸
constexpr uint32_t CHUNK_ELEMS_HALVING = 2U; // 逐级减半，保持 2 的幂
static ge::graphStatus SolveChunkElems(const char* nodeName, int64_t bytesPerElem, int64_t hiddenDim,
                                       uint64_t availableForPool, uint32_t& chunkElems, uint32_t& gradSubBatch)
{
    // UB 对齐上取整，uint32 域内直接计算即可：chunkElems ≤ HIDDEN_CHUNK_ELEMS、dtype 字宽 ≤ 8，
    // 乘积远离 uint32 溢出；对齐并不吸收溢出，经 int64 中转再截回 uint32 只是把截断推后一步
    auto alignUb = [](uint32_t bytes) {
        return (bytes + Mc2Kernel::UB_ALIGN - 1U) / Mc2Kernel::UB_ALIGN * Mc2Kernel::UB_ALIGN;
    };
    chunkElems = Mc2Kernel::HIDDEN_CHUNK_ELEMS;
    auto chunkNeed = [&alignUb](uint32_t elems) {
        const uint32_t fp32Stride = alignUb(elems * sizeof(float));
        // flush cast staging 按 fp32 stride 上界预留（保守；与 kernel 侧 LoadTilingData 同口径），
        // 份数沿用 host 既有 DOUBLE_BUFFER_NUM；末项为 accum 双缓冲，与 kernel 侧 accumBufBytes_
        // 同源取 Mc2Kernel::ACCUM_BUF_COPIES（此前字面 2U/DOUBLE_BUFFER_NUM/ACCUM_BUF_COPIES 三种写法并存）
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

// 分块模式：按 UB 池预算自适应求解 chunk 档位与子批行数
static ge::graphStatus CalcChunkModeSubBatch(const char* nodeName, int64_t bytesPerElem, uint32_t availableForPool,
                                             EngramFetchGradTilingData& tilingData)
{
    return SolveChunkElems(nodeName, bytesPerElem, tilingData.hiddenDim, static_cast<uint64_t>(availableForPool),
                           tilingData.chunkElems, tilingData.gradSubBatch);
}

// SortLib 排序段 tiling：核数预算校验 + tile 数/tile 容量/临时区尺寸推导
static ge::graphStatus CalcSortLibTiling(const char* nodeName, int64_t totalRecv, EngramFetchGradTilingData& tilingData)
{
    constexpr uint32_t kSortCoreDivisor = 4U;
    uint32_t sortCoreCnt = tilingData.aivNum / kSortCoreDivisor;
    if (sortCoreCnt < 1U) {
        sortCoreCnt = 1U;
    }
    tilingData.sortCoreCnt = sortCoreCnt;

    uint64_t sortTileCalibReserve =
        Mc2Kernel::HCOMM_INIT_SIZE +
        ((static_cast<uint64_t>(tilingData.rankSize) * Mc2Kernel::STATE_OFFSET + Mc2Kernel::UB_ALIGN - 1U) /
         Mc2Kernel::UB_ALIGN * Mc2Kernel::UB_ALIGN) +
        A2A_COPY_BUFFER_NUM * Mc2Kernel::A2A_COPY_HALF_BYTES +
        SORT_CALIB_ENTRY_BATCH_NUM * Mc2Kernel::ENTRY_BATCH_CAP * sizeof(int32_t);
    constexpr uint64_t kSortLibFixedBytes = Mc2Kernel::SORT_LIB_FIXED_BYTES;
    constexpr uint64_t kMinTileElems = SORT_MIN_TILE_ELEMS;
    constexpr uint64_t kBytesPerElem = Mc2Kernel::SORT_BYTES_PER_ELEM;
    constexpr uint32_t kSortTmpHeadBytes = Mc2Kernel::SORT_TMP_HEAD_BYTES;
    constexpr uint32_t kSortTmpTailBytes = Mc2Kernel::SORT_TMP_TAIL_BYTES;
    constexpr uint32_t kSortTmpBytesPerGroup = Mc2Kernel::SORT_TMP_BYTES_PER_GROUP;
    constexpr uint32_t kSortTmpGroupTiles = Mc2Kernel::SORT_TMP_GROUP_TILES;
    const uint64_t sortNeed = kSortLibFixedBytes + kMinTileElems * kBytesPerElem;
    // 平台资源不足导致的 Tiling 失败按 EZ1008 首报（裸 OP_LOGE 写死 EZ9999 内部码，不可对外首报）；
    // 先比再减：ubSize 小于预留时无符号减法会下溢成极大值而误放行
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

static ge::graphStatus SetTilingData(const gert::TilingContext* context, EngramFetchGradTilingData& tilingData,
                                     int64_t numTokens, uint32_t rankSize, int64_t totalRecv, int64_t hiddenDim)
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
    // entry id 空间为 int32（rankId*numEntriesPerRank + 局部序号），乘积不得越界（SEC-2.1）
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
    bool fullRowFits = false;
    OP_TILING_CHECK(
        CalcHiddenBytesLayout(context, nodeName, tilingData, bytesPerElem, fullRowFits) != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(nodeName, "CalcHiddenBytesLayout failed."), return ge::GRAPH_FAILED);

    auto commBufferSizePtr = attrs->GetAttrPointer<int64_t>(ATTR_COMM_BUFFER_SIZE);
    OP_CHECK_NULL_WITH_CONTEXT(context, commBufferSizePtr);
    tilingData.commBufferSize = *commBufferSizePtr;
    using namespace Mc2Kernel::EngramWindow;
    const uint64_t reserve = ReservedBytes(rankSize);
    const uint32_t maxPipelines = GradPipelines(tilingData.aivNum, rankSize, GRAD_SLOTS);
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

    uint32_t statusBytes;
    uint32_t tempBytes;
    uint32_t indicesBytes;
    uint64_t permanentUb;
    CalcUbPermanentLayout(rankSize, tilingData, statusBytes, tempBytes, indicesBytes, permanentUb);
    OP_TILING_CHECK(
        permanentUb >= static_cast<uint64_t>(tilingData.ubSize),
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{nodeName, CreateErrorMsg("permanent UB (%llu) exceeds availUbSize (%llu)",
                                                               permanentUb, tilingData.ubSize)
                                                    .data()})),
        return ge::GRAPH_FAILED);

    UniquePoolLayout pool = CalcUniquePoolLayout(tilingData, permanentUb, fullRowFits);
    if (pool.fullRowFits) {
        CalcFullRowSubBatch(tilingData, pool);
    } else {
        OP_TILING_CHECK(
            CalcChunkModeSubBatch(nodeName, bytesPerElem, pool.availableForPool, tilingData) != ge::GRAPH_SUCCESS,
            OP_LOGE_WITHOUT_REPORT(nodeName, "CalcChunkModeSubBatch failed."), return ge::GRAPH_FAILED);
    }

    OP_TILING_CHECK(CalcSortLibTiling(nodeName, totalRecv, tilingData) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CalcSortLibTiling failed."), return ge::GRAPH_FAILED);

    OP_LOGD(nodeName, "gradSubBatch=%u chunkElems=%u (hiddenBytes=%lld, hiddenDim=%lld, maxByPong=%u)",
            tilingData.gradSubBatch, tilingData.chunkElems, tilingData.hiddenBytes, tilingData.hiddenDim,
            pool.maxByPong);
    OP_LOGD(nodeName, "permanentUb=%llu (status=%u, temp=%u, indices=%u)", permanentUb, statusBytes, tempBytes,
            indicesBytes);

    OP_LOGD(nodeName,
            "SetTilingData: numTokens=%lld, hiddenDim=%lld, numEntriesPerRank=%d, hiddenBytes=%lld, "
            "ubSize=%llu, rankSize=%u, totalRecv=%lld, commBufferSize=%lld",
            tilingData.numTokens, tilingData.hiddenDim, tilingData.numEntriesPerRank, tilingData.hiddenBytes,
            tilingData.ubSize, tilingData.rankSize, tilingData.totalRecv, tilingData.commBufferSize);
    return ge::GRAPH_SUCCESS;
}

static void SetTilingKey(gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();
    const uint64_t tilingKey = GET_TPL_TILING_KEY(ENGRAM_FETCH_GRAD_DEFAULT_MODE);
    context->SetTilingKey(tilingKey);
    OP_LOGD(nodeName, "tilingKey is [%llu] in engram_fetch_grad.", tilingKey);
}

// 反向 workspace 逐段乘加溢出校验（gradSorted/recvGrad/hiddenDim×totalRecv）
static ge::graphStatus CheckWorkSpaceOverflow(const char* nodeName, int64_t numTokens, int64_t hiddenBytes,
                                              int64_t totalRecv, int64_t hiddenDim)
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

// 排序区段总量：sortCompanion + radix 六段 + sortBarrier
static ge::graphStatus CalcSortWorkspaceTotal(const char* nodeName, const EngramFetchGradTilingData& tilingData,
                                              int64_t totalRecv, int64_t& sortTotal)
{
    OP_TILING_CHECK(totalRecv > INT64_MAX / static_cast<int64_t>(sizeof(int32_t)),
                    OP_LOGE_WITHOUT_REPORT(nodeName, "sort companion overflow: totalRecv=%lld", totalRecv),
                    return ge::GRAPH_FAILED);
    int64_t wsSortCompanion = (totalRecv * static_cast<int64_t>(sizeof(int32_t)) + Mc2Kernel::UB_ALIGN - 1) /
                              Mc2Kernel::UB_ALIGN * Mc2Kernel::UB_ALIGN;
    // radix 常量：workspace 契约，与 kernel / train 侧同源（engram_rail_route.h）
    constexpr int64_t kRadixRounds = Mc2Kernel::SORT_RADIX_ROUNDS;
    constexpr int64_t kRadixBinNum = Mc2Kernel::SORT_RADIX_BIN_NUM;
    constexpr int64_t kRadixCountBytes = Mc2Kernel::SORT_RADIX_COUNT_BYTES;
    constexpr int64_t kRadixHistElemBytes = Mc2Kernel::SORT_RADIX_HIST_ELEM_BYTES;
    constexpr int64_t kRadixHistArrayNum = Mc2Kernel::SORT_RADIX_HIST_ARRAY_NUM;
    int64_t slSeg0 = AlignTo(kRadixBinNum * kRadixRounds * kRadixCountBytes, Mc2Kernel::UB_ALIGN);
    int64_t slSeg1 =
        AlignTo(static_cast<int64_t>(tilingData.sortTileCount) * kRadixBinNum * kRadixRounds * kRadixCountBytes,
                Mc2Kernel::UB_ALIGN);
    int64_t slSeg2 = AlignTo(totalRecv * static_cast<int64_t>(sizeof(int32_t)), Mc2Kernel::UB_ALIGN);
    int64_t slSeg3 = kRadixHistArrayNum *
                     AlignTo(static_cast<int64_t>(tilingData.sortTileCount) * kRadixBinNum * kRadixHistElemBytes,
                             Mc2Kernel::UB_ALIGN);
    int64_t slSeg4 =
        AlignTo(static_cast<int64_t>(tilingData.sortTileCount) * tilingData.sortNumTileData, Mc2Kernel::UB_ALIGN);
    int64_t slSeg5 = AlignTo(totalRecv * static_cast<int64_t>(sizeof(int32_t)), Mc2Kernel::UB_ALIGN);

    constexpr int64_t SOFT_BARRIER_MAX_GENS = static_cast<int64_t>(Mc2Kernel::SOFT_BARRIER_MAX_GENS);
    int64_t wsSortBarrier = SOFT_BARRIER_MAX_GENS *
                            ((static_cast<int64_t>(tilingData.aivNum) * static_cast<int64_t>(Mc2Kernel::STATE_OFFSET) +
                              Mc2Kernel::UB_ALIGN - 1) /
                             Mc2Kernel::UB_ALIGN * Mc2Kernel::UB_ALIGN);
    sortTotal = wsSortCompanion + slSeg0 + slSeg1 + slSeg2 + slSeg3 + slSeg4 + slSeg5 + wsSortBarrier;
    return ge::GRAPH_SUCCESS;
}

// 反向 workspace 落表：gradSorted + recvGrad + sdispls + rdispls + counterScratch + flagScratch + 排序区 + 系统预留
static ge::graphStatus SetWorkSpace(gert::TilingContext* context, const EngramFetchGradTilingData& tilingData)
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

    OP_TILING_CHECK(
        CheckWorkSpaceOverflow(nodeName, numTokens, hiddenBytes, totalRecv, tilingData.hiddenDim) != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(nodeName, "check workspace overflow failed."), return ge::GRAPH_FAILED);

    int64_t wsGradSorted = AlignTo(numTokens * hiddenBytes, Mc2Kernel::UB_ALIGN);
    int64_t wsRecvGrad = AlignTo(totalRecv * hiddenBytes, Mc2Kernel::UB_ALIGN);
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

    int64_t wsTotal = wsGradSorted + wsRecvGrad + wsSdispls + wsRdispls + wsCounterScratch + wsFlagScratch +
                      wsSegCount + wsCoreStart + wsSortTotal;
    wsTotal = AlignTo(wsTotal, BUFFER_ALIGNMENT);
    wsTotal += SYSTEM_NEED_WORKSPACE;

    workSpaces[0] = static_cast<size_t>(wsTotal);
    OP_LOGD(nodeName,
            "backward workspace: gradSorted=%lld, recvGrad=%lld, sdispls=%lld, rdispls=%lld, "
            "counterScratch=%lld, flagScratch=%lld, total=%zu",
            wsGradSorted, wsRecvGrad, wsSdispls, wsRdispls, wsCounterScratch, wsFlagScratch, workSpaces[0]);
    return ge::GRAPH_SUCCESS;
}

/*!
 * \brief host侧tiling实现 — EngramFetchGrad 分轨模型（rail-aligned，204800 适配）
 *        - 由老 tiling 入口在 world > ranksPerSupernode 且平铺 rail ctx 时转调（老函数体零改动）
 *        - 感知只取一数（ranksPerSupernode，attr 透传），超节点数全推导（kernel 与 ctx 头部双源校验）
 *        - 校验：world%B==0；ranksPerSupernode ≤ 1024、超节点数 ≤ 2048（ctx node 表容量）；
 *          numEntriesPerRank×world ≤ INT32_MAX；N ≥ 2×批行数（信用窗口有效）
 *        - workspace 新布局；UB 常驻 O(1)（与 world 无关）
 */

// 分轨段：由老 tiling 入口 EngramFetchGradTilingFunc 转调（同文件下方）。

// 感知 attr（host HCCL 感知自动透传；索引与 def 声明顺序一致）
constexpr uint32_t ATTR_RANKS_PER_SUPERNODE = 2U; // 每超节点卡数（非用户输入）

// 分轨最少 v 核数。S/F/O 三组各 ≥1 只需 3；要求 ≥4 是为读池 / 生产者留 1 核余量（aiv=3 的 1/1/1 配置未验证）。
constexpr uint32_t MIN_AIV_NUM = 4U;

// ═══ 集群规模运行期推导（与 kernel 侧 DeriveWinLayout 同公式，零字面量） ═══
// 分轨模型（host 侧权威；与 kernel RailTopo 同公式，见 route.h MakeRailTopo）
struct RailTopology {
    uint32_t ranksPerSupernode{0}; // 每超节点卡数（感知 attr）
    uint32_t supernodeCnt{0};      // 超节点数 = world/ranksPerSupernode（推导，含自己）
    uint32_t railCnt{0};           // 轨道对端数 = world/ranksPerSupernode − 1（推导）
    uint64_t winHead{0}; // (W+1)×32；W = ranksPerSupernode + world/ranksPerSupernode（写者槽 + epoch 槽）
    uint64_t areas{0};   // W（rail: world/ranksPerSupernode 格 + owner: ranksPerSupernode 格）
};

/// @brief 集群规模运行期推导：由感知数与 world 推导超节点数/轨道对端数/写者槽 W
/// @return RailTopology（与 kernel 侧同公式，零字面量）
static RailTopology DeriveRailTopology(uint32_t ranksPerSupernode, uint32_t world)
{
    RailTopology topo;
    topo.ranksPerSupernode = ranksPerSupernode;
    topo.supernodeCnt = (ranksPerSupernode > 0U) ? world / ranksPerSupernode : 0U;
    topo.railCnt = (topo.supernodeCnt > 0U) ? topo.supernodeCnt - 1U : 0U;
    topo.areas = static_cast<uint64_t>(topo.supernodeCnt) + ranksPerSupernode;
    topo.winHead = (topo.areas + Mc2Kernel::EPOCH_SLOT_TAIL) * static_cast<uint64_t>(Mc2Kernel::STATE_OFFSET);
    return topo;
}

// 写者槽数 W = owner 槽 + 轨道槽（与 kernel RailTopo::writerSlots 同式）
static int64_t RailWriterSlots(const EngramFetchGradTilingData& tilingData)
{
    return static_cast<int64_t>(tilingData.ranksPerSupernode) + tilingData.rankSize / tilingData.ranksPerSupernode;
}

// ─────────────────────── 校验 ───────────────────────

// 单个 int32 输入描述符校验：非空 + dtype int32 + format ND
static ge::graphStatus CheckRailInt32NdInput(const gert::TilingContext* context, const char* nodeName, uint32_t idx,
                                             const char* name)
{
    auto desc = context->GetInputDesc(idx);
    OP_TILING_CHECK(desc == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, name), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        desc->GetDataType() != ge::DT_INT32,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(nodeName, name, Ops::Base::ToString(desc->GetDataType()).c_str(),
                                              "The dtype must be DT_INT32."),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        static_cast<ge::Format>(ge::GetPrimaryFormat(desc->GetStorageFormat())) != ge::FORMAT_ND,
        OP_LOGE_FOR_INVALID_FORMAT(
            nodeName, name, Ops::Base::ToString(static_cast<ge::Format>(desc->GetStorageFormat())).c_str(), "ND"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// commContext/perm/sendCounts/recvCounts/recvLocalEntry/numRecv 全部 int32 ND
static ge::graphStatus CheckRailInt32Inputs(const gert::TilingContext* context, const char* nodeName)
{
    const char* int32Inputs[] = {"commContext", "perm", "sendCounts", "recvCounts", "recvLocalEntry", "numRecv"};
    const uint32_t int32Idx[] = {IN_COMM_CONTEXT,     IN_PERM,    IN_SEND_COUNTS, IN_RECV_COUNTS,
                                 IN_RECV_LOCAL_ENTRY, IN_NUM_RECV};
    for (size_t i = 0; i < sizeof(int32Idx) / sizeof(int32Idx[0]); i++) {
        OP_TILING_CHECK(CheckRailInt32NdInput(context, nodeName, int32Idx[i], int32Inputs[i]) != ge::GRAPH_SUCCESS,
                        OP_LOGE_WITHOUT_REPORT(nodeName, "check int32 input %s failed.", int32Inputs[i]),
                        return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

// gradFetched：bf16/fp16/fp32 且 ND
static ge::graphStatus CheckRailGradDesc(const gert::TilingContext* context, const char* nodeName)
{
    auto gradDesc = context->GetInputDesc(IN_GRAD_FETCHED);
    OP_TILING_CHECK(gradDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "gradFetched"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(!IsContains(GRAD_DTYPE_LIST, gradDesc->GetDataType()),
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        nodeName, "gradFetched", Ops::Base::ToString(gradDesc->GetDataType()).c_str(),
                        "The dtype of gradFetched must be DT_BF16, DT_FLOAT16 or DT_FLOAT."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(static_cast<ge::Format>(ge::GetPrimaryFormat(gradDesc->GetStorageFormat())) != ge::FORMAT_ND,
                    OP_LOGE_FOR_INVALID_FORMAT(
                        nodeName, "gradFetched",
                        Ops::Base::ToString(static_cast<ge::Format>(gradDesc->GetStorageFormat())).c_str(), "ND"),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// gradUniqueOut：bf16/fp16/fp32 且 ND
static ge::graphStatus CheckRailGradUniqueDesc(const gert::TilingContext* context, const char* nodeName)
{
    auto gradUniqueDesc = context->GetOutputDesc(OUT_GRAD_UNIQUE);
    OP_TILING_CHECK(gradUniqueDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "gradUniqueOut"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(!IsContains(GRAD_DTYPE_LIST, gradUniqueDesc->GetDataType()),
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        nodeName, "gradUniqueOut", Ops::Base::ToString(gradUniqueDesc->GetDataType()).c_str(),
                        "The dtype of gradUniqueOut must be DT_BF16, DT_FLOAT16 or DT_FLOAT."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(static_cast<ge::Format>(ge::GetPrimaryFormat(gradUniqueDesc->GetStorageFormat())) != ge::FORMAT_ND,
                    OP_LOGE_FOR_INVALID_FORMAT(
                        nodeName, "gradUniqueOut",
                        Ops::Base::ToString(static_cast<ge::Format>(gradUniqueDesc->GetStorageFormat())).c_str(), "ND"),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// uniqueLocalEntryOut/numUniqueOut：int32
static ge::graphStatus CheckRailInt32Outputs(const gert::TilingContext* context, const char* nodeName)
{
    auto uniqueLocalEntryDesc = context->GetOutputDesc(OUT_UNIQUE_LOCAL_ENTRY);
    OP_TILING_CHECK(uniqueLocalEntryDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "uniqueLocalEntryOut"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        uniqueLocalEntryDesc->GetDataType() != ge::DT_INT32,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(nodeName, "uniqueLocalEntryOut",
                                              Ops::Base::ToString(uniqueLocalEntryDesc->GetDataType()).c_str(),
                                              "The dtype of uniqueLocalEntryOut must be DT_INT32."),
        return ge::GRAPH_FAILED);
    auto numUniqueDesc = context->GetOutputDesc(OUT_NUM_UNIQUE);
    OP_TILING_CHECK(numUniqueDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "numUniqueOut"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(numUniqueDesc->GetDataType() != ge::DT_INT32,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(nodeName, "numUniqueOut",
                                                          Ops::Base::ToString(numUniqueDesc->GetDataType()).c_str(),
                                                          "The dtype of numUniqueOut must be DT_INT32."),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

/// @brief 分轨段输入/输出 dtype/format 校验
static ge::graphStatus CheckRailTensorDataType(const gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();
    OP_TILING_CHECK(CheckRailInt32Inputs(context, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail check int32 inputs dtype/format failed."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRailGradDesc(context, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail check gradFetched dtype/format failed."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRailGradUniqueDesc(context, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail check gradUniqueOut dtype/format failed."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRailInt32Outputs(context, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail check int32 outputs dtype/format failed."),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 分轨 commContext：1D 且 dim0 == CTX_RAIL_ELEMS（平铺 rail ctx 兜底）
static ge::graphStatus CheckRailCommContextShape(const gert::TilingContext* context, const char* nodeName)
{
    const gert::StorageShape* commContextShape = context->GetInputShape(IN_COMM_CONTEXT);
    OP_TILING_CHECK(commContextShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "commContext"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        commContextShape->GetStorageShape().GetDimNum() != DIM_ONE,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            nodeName, "commContext", (std::to_string(commContextShape->GetStorageShape().GetDimNum()) + "D").c_str(),
            "The shape dim of commContext must be 1D."),
        return ge::GRAPH_FAILED);
    // 分轨硬校验：平铺 rail ctx（头部标量 + node 表两张，CTX_RAIL_ELEMS int32）——分发入口已查，此处兜底
    int64_t ctxElems = commContextShape->GetStorageShape().GetDim(0);
    OP_TILING_CHECK(ctxElems != Mc2Kernel::CTX_RAIL_ELEMS,
                    OP_LOGE_FOR_INVALID_VALUE(
                        nodeName, "commContext", (std::string("dim0=") + std::to_string(ctxElems)).c_str(),
                        (std::string("== ") + std::to_string(Mc2Kernel::CTX_RAIL_ELEMS) + " (flat rail ctx)").c_str()),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 分轨 gradFetched：2D (T, H)，取 numTokens/hiddenDim
static ge::graphStatus CheckRailGradShape(const gert::TilingContext* context, const char* nodeName, int64_t& numTokens,
                                          int64_t& hiddenDim)
{
    const gert::StorageShape* gradShape = context->GetInputShape(IN_GRAD_FETCHED);
    OP_TILING_CHECK(gradShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "gradFetched"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        gradShape->GetStorageShape().GetDimNum() != DIM_TWO,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            nodeName, "gradFetched", (std::to_string(gradShape->GetStorageShape().GetDimNum()) + "D").c_str(),
            "The shape dim of gradFetched must be 2D."),
        return ge::GRAPH_FAILED);
    numTokens = gradShape->GetStorageShape().GetDim(0);
    OP_TILING_CHECK(numTokens < 0,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "gradFetched",
                                              (std::string("dim0=") + std::to_string(numTokens)).c_str(), ">= 0"),
                    return ge::GRAPH_FAILED);
    hiddenDim = gradShape->GetStorageShape().GetDim(1);
    OP_TILING_CHECK(hiddenDim <= 0,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "gradFetched",
                                              (std::string("dim1=") + std::to_string(hiddenDim)).c_str(), "> 0"),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 分轨 perm：1D 且 dim0 == numTokens
static ge::graphStatus CheckRailPermShape(const gert::TilingContext* context, const char* nodeName, int64_t numTokens)
{
    const gert::StorageShape* permShape = context->GetInputShape(IN_PERM);
    OP_TILING_CHECK(permShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "perm"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        permShape->GetStorageShape().GetDimNum() != DIM_ONE || permShape->GetStorageShape().GetDim(0) != numTokens,
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            nodeName, "perm", (std::string("dim0=") + std::to_string(permShape->GetStorageShape().GetDim(0))).c_str(),
            (std::string("dim0 must equal gradFetched dim0=") + std::to_string(numTokens)).c_str()),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 分轨 sendCounts：1D，world = dim0/8，取 worldSize
static ge::graphStatus CheckRailSendCountsShape(const gert::TilingContext* context, const char* nodeName,
                                                int64_t& world, uint32_t& worldSize)
{
    // 分轨世界规则：world = sendCounts.dim0/8；分发判据 world > ranksPerSupernode 由
    const gert::StorageShape* sendCountsShape = context->GetInputShape(IN_SEND_COUNTS);
    OP_TILING_CHECK(sendCountsShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "sendCounts"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        sendCountsShape->GetStorageShape().GetDimNum() != DIM_ONE,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            nodeName, "sendCounts", (std::to_string(sendCountsShape->GetStorageShape().GetDimNum()) + "D").c_str(),
            "The shape dim of sendCounts must be 1D."),
        return ge::GRAPH_FAILED);
    int64_t sendCountsDim0 = sendCountsShape->GetStorageShape().GetDim(0);
    OP_TILING_CHECK(sendCountsDim0 <= 0 || sendCountsDim0 % SEND_COUNTS_ALIGN_FACTOR != 0,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "sendCounts.dim0", std::to_string(sendCountsDim0).c_str(),
                                              "must be positive multiple of 8"),
                    return ge::GRAPH_FAILED);
    world = sendCountsDim0 / SEND_COUNTS_ALIGN_FACTOR;
    OP_TILING_CHECK(world <= 0,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "world", std::to_string(world).c_str(),
                                              (std::string("must be positive (send_counts.dim0/") +
                                               std::to_string(SEND_COUNTS_ALIGN_FACTOR) + ")")
                                                  .c_str()),
                    return ge::GRAPH_FAILED);
    worldSize = static_cast<uint32_t>(world);
    return ge::GRAPH_SUCCESS;
}

// 分轨 recvCounts：1D 且 dim0 == world
static ge::graphStatus CheckRailRecvCountsShape(const gert::TilingContext* context, const char* nodeName, int64_t world)
{
    const gert::StorageShape* recvCountsShape = context->GetInputShape(IN_RECV_COUNTS);
    OP_TILING_CHECK(recvCountsShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "recvCounts"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(recvCountsShape->GetStorageShape().GetDimNum() != DIM_ONE ||
                        recvCountsShape->GetStorageShape().GetDim(0) != world,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        nodeName, "recvCounts",
                        (std::string("dim0=") + std::to_string(recvCountsShape->GetStorageShape().GetDim(0))).c_str(),
                        (std::string("dim0 must equal world=") + std::to_string(world)).c_str()),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 分轨 recvLocalEntry：1D (R,)，取 totalRecv
static ge::graphStatus CheckRailRecvLocalEntryShape(const gert::TilingContext* context, const char* nodeName,
                                                    int64_t& totalRecv)
{
    const gert::StorageShape* recvLocalEntryShape = context->GetInputShape(IN_RECV_LOCAL_ENTRY);
    OP_TILING_CHECK(recvLocalEntryShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "recvLocalEntry"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(recvLocalEntryShape->GetStorageShape().GetDimNum() != DIM_ONE,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        nodeName, "recvLocalEntry",
                        (std::to_string(recvLocalEntryShape->GetStorageShape().GetDimNum()) + "D").c_str(),
                        "The shape dim of recvLocalEntry must be 1D."),
                    return ge::GRAPH_FAILED);
    totalRecv = recvLocalEntryShape->GetStorageShape().GetDim(0);
    OP_TILING_CHECK(totalRecv < 0,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "recvLocalEntry",
                                              (std::string("dim0=") + std::to_string(totalRecv)).c_str(), ">= 0"),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 分轨 numRecv：1D 且 dim0 == 1
static ge::graphStatus CheckRailNumRecvShape(const gert::TilingContext* context, const char* nodeName)
{
    const gert::StorageShape* numRecvShape = context->GetInputShape(IN_NUM_RECV);
    OP_TILING_CHECK(numRecvShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "numRecv"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        numRecvShape->GetStorageShape().GetDimNum() != DIM_ONE || numRecvShape->GetStorageShape().GetDim(0) != 1,
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            nodeName, "numRecv",
            (std::string("dim0=") + std::to_string(numRecvShape->GetStorageShape().GetDim(0))).c_str(),
            "dim0 must be 1."),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 分轨 gradUniqueOut：2D，取 gradUniqueRows
static ge::graphStatus CheckRailGradUniqueShape(const gert::TilingContext* context, const char* nodeName,
                                                int64_t& gradUniqueRows)
{
    const gert::StorageShape* gradUniqueShape = context->GetOutputShape(OUT_GRAD_UNIQUE);
    OP_TILING_CHECK(gradUniqueShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "gradUniqueOut"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        gradUniqueShape->GetStorageShape().GetDimNum() != DIM_TWO,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            nodeName, "gradUniqueOut", (std::to_string(gradUniqueShape->GetStorageShape().GetDimNum()) + "D").c_str(),
            "The shape dim of gradUniqueOut must be 2D."),
        return ge::GRAPH_FAILED);
    gradUniqueRows = gradUniqueShape->GetStorageShape().GetDim(0);
    return ge::GRAPH_SUCCESS;
}

// 分轨 uniqueLocalEntryOut：1D；numUniqueOut：1D 且 dim0 == 1
static ge::graphStatus CheckRailOutputShapes(const gert::TilingContext* context, const char* nodeName)
{
    const gert::StorageShape* uniqueLocalEntryShape = context->GetOutputShape(OUT_UNIQUE_LOCAL_ENTRY);
    OP_TILING_CHECK(uniqueLocalEntryShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "uniqueLocalEntryOut"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(uniqueLocalEntryShape->GetStorageShape().GetDimNum() != DIM_ONE,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        nodeName, "uniqueLocalEntryOut",
                        (std::to_string(uniqueLocalEntryShape->GetStorageShape().GetDimNum()) + "D").c_str(),
                        "The shape dim of uniqueLocalEntryOut must be 1D."),
                    return ge::GRAPH_FAILED);

    const gert::StorageShape* numUniqueShape = context->GetOutputShape(OUT_NUM_UNIQUE);
    OP_TILING_CHECK(numUniqueShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "numUniqueOut"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        numUniqueShape->GetStorageShape().GetDimNum() != DIM_ONE || numUniqueShape->GetStorageShape().GetDim(0) != 1,
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            nodeName, "numUniqueOut",
            (std::string("dim0=") + std::to_string(numUniqueShape->GetStorageShape().GetDim(0))).c_str(),
            "dim0 must be 1."),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

/// @brief 分轨段 shape 校验并提取关键规模（numTokens/worldSize/totalRecv/hiddenDim）
static ge::graphStatus CheckRailTensorDim(const gert::TilingContext* context, int64_t& numTokens, uint32_t& worldSize,
                                          int64_t& totalRecv, int64_t& hiddenDim, int64_t& gradUniqueRows)
{
    const char* nodeName = context->GetNodeName();
    int64_t world = 0;

    OP_TILING_CHECK(CheckRailCommContextShape(context, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail check commContext shape failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRailGradShape(context, nodeName, numTokens, hiddenDim) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail check gradFetched shape failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRailPermShape(context, nodeName, numTokens) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail check perm shape failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRailSendCountsShape(context, nodeName, world, worldSize) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail check sendCounts shape failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRailRecvCountsShape(context, nodeName, world) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail check recvCounts shape failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRailRecvLocalEntryShape(context, nodeName, totalRecv) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail check recvLocalEntry shape failed."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRailNumRecvShape(context, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail check numRecv shape failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRailGradUniqueShape(context, nodeName, gradUniqueRows) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail check gradUniqueOut shape failed."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRailOutputShapes(context, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail check output shapes failed."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// num_entries_per_rank / comm_buffer_size attr 校验
static ge::graphStatus CheckRailEntryAttrs(const gert::RuntimeAttrs* attrs, const char* nodeName)
{
    auto numEntriesPerRankPtr = attrs->GetAttrPointer<int64_t>(ATTR_NUM_ENTRIES_PER_RANK);
    OP_TILING_CHECK(numEntriesPerRankPtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "num_entries_per_rank"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(*numEntriesPerRankPtr <= 0 || *numEntriesPerRankPtr > INT32_MAX,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "num_entries_per_rank",
                                              std::to_string(*numEntriesPerRankPtr).c_str(), "[1, INT32_MAX]"),
                    return ge::GRAPH_FAILED);

    auto commBufferSizePtr = attrs->GetAttrPointer<int64_t>(ATTR_COMM_BUFFER_SIZE);
    OP_TILING_CHECK(commBufferSizePtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "comm_buffer_size"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        *commBufferSizePtr <= 0,
        OP_LOGE_FOR_INVALID_VALUE(nodeName, "comm_buffer_size", std::to_string(*commBufferSizePtr).c_str(), "> 0"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 感知 attr ranks_per_supernode 校验并取值
static ge::graphStatus GetRailRanksPerSupernode(const gert::RuntimeAttrs* attrs, const char* nodeName,
                                                int64_t& ranksPerSupernode)
{
    // 感知 attr（host HCCL topo 感知自动填入，非用户输入）：ranksPerSupernode=每超节点卡数（直连域）。
    // 分轨模型唯一拓扑事实——超节点数=world÷ranksPerSupernode、轨道对端数=world÷ranksPerSupernode−1 全推导。
    auto ranksPerSupernodePtr = attrs->GetAttrPointer<int64_t>(ATTR_RANKS_PER_SUPERNODE);
    OP_TILING_CHECK(ranksPerSupernodePtr == nullptr || *ranksPerSupernodePtr <= 0,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        nodeName, "ranks_per_supernode",
                        (ranksPerSupernodePtr == nullptr) ? "missing" : std::to_string(*ranksPerSupernodePtr).c_str(),
                        "rail-aligned tiling requires sensed attr ranks_per_supernode > 0; pass "
                        "ElasticBuffer._get_ranks_per_supernode_attr() after rank_size (stale cached graph or "
                        "direct aclnn call without sensing?)"),
                    return ge::GRAPH_FAILED);
    ranksPerSupernode = *ranksPerSupernodePtr;
    OP_TILING_CHECK(
        ranksPerSupernode > static_cast<int64_t>(Mc2Kernel::MAX_QP_SIZE),
        OP_LOGE_FOR_INVALID_VALUE(nodeName, "ranks_per_supernode", std::to_string(ranksPerSupernode).c_str(),
                                  (std::string("(0, ") + std::to_string(Mc2Kernel::MAX_QP_SIZE) +
                                   "] (rail ctx node table supernode-segment limit)")
                                      .c_str()),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 由 send_counts 推 world，校验与 ranks_per_supernode 的整除/超节点数上限，并推导拓扑
static ge::graphStatus CalcRailTopoAttr(const gert::TilingContext* context, const char* nodeName,
                                        int64_t ranksPerSupernode, RailTopology& topoAttr)
{
    uint32_t worldFromShape = 0U;
    {
        const gert::StorageShape* sendCountsShape = context->GetInputShape(IN_SEND_COUNTS);
        OP_TILING_CHECK(sendCountsShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "sendCounts"),
                        return ge::GRAPH_FAILED);
        worldFromShape = static_cast<uint32_t>(sendCountsShape->GetStorageShape().GetDim(0) / SEND_COUNTS_ALIGN_FACTOR);
    }
    OP_TILING_CHECK(static_cast<int64_t>(worldFromShape) % ranksPerSupernode != 0,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        nodeName, "ranks_per_supernode", std::to_string(ranksPerSupernode).c_str(),
                        (std::string("world=") + std::to_string(worldFromShape) +
                         " is not a multiple of ranks_per_supernode (sensed topology inconsistent with "
                         "send_counts.dim0/" +
                         std::to_string(SEND_COUNTS_ALIGN_FACTOR) + ")")
                            .c_str()),
                    return ge::GRAPH_FAILED);
    // 分轨模型须超节点内 ≥ 2 卡：owner 收件区 = 同超节点 peer 的区，无 peer 则 O 组无区可收集
    OP_TILING_CHECK(ranksPerSupernode < 2,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        nodeName, "ranks_per_supernode", std::to_string(ranksPerSupernode).c_str(),
                        "rail-aligned model requires ranks_per_supernode >= 2 (no intra-supernode owner area)"),
                    return ge::GRAPH_FAILED);
    // rail ctx node 表轨道段容量上限：超节点数 world/ranksPerSupernode ≤ MAX_SN_DOMAIN
    OP_TILING_CHECK(
        static_cast<int64_t>(worldFromShape) / ranksPerSupernode > static_cast<int64_t>(Mc2Kernel::MAX_SN_DOMAIN),
        OP_LOGE_FOR_INVALID_VALUE(nodeName, "supernode_count",
                                  std::to_string(static_cast<int64_t>(worldFromShape) / ranksPerSupernode).c_str(),
                                  (std::string("(0, ") + std::to_string(Mc2Kernel::MAX_SN_DOMAIN) +
                                   "] (rail ctx node table rail-segment limit)")
                                      .c_str()),
        return ge::GRAPH_FAILED);
    topoAttr = DeriveRailTopology(static_cast<uint32_t>(ranksPerSupernode), worldFromShape);
    return ge::GRAPH_SUCCESS;
}

/// @brief 分轨段 attr 校验并推导拓扑
/// @note ranks_per_supernode 须 (0, 1024] 且整除 world；超节点数须 <= 2048
static ge::graphStatus CheckRailAttrs(const gert::TilingContext* context, RailTopology& topoAttr)
{
    const char* nodeName = context->GetNodeName();
    auto attrs = context->GetAttrs();
    OP_TILING_CHECK(attrs == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "attrs"), return ge::GRAPH_FAILED);

    OP_TILING_CHECK(CheckRailEntryAttrs(attrs, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail check num_entries_per_rank/comm_buffer_size attrs failed."),
                    return ge::GRAPH_FAILED);
    int64_t ranksPerSupernode = 0;
    OP_TILING_CHECK(GetRailRanksPerSupernode(attrs, nodeName, ranksPerSupernode) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail check ranks_per_supernode attr failed."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CalcRailTopoAttr(context, nodeName, ranksPerSupernode, topoAttr) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail derive topology attr failed."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ─────────────────────── 平台信息 ───────────────────────

/// @brief 平台信息落表：AIV 核数、blockDim、UB 预算（分轨要求 AIV >= 4，三组各 >= 1）
static ge::graphStatus SetRailPlatformInfo(gert::TilingContext* context, EngramFetchGradTilingData& tilingData)
{
    const char* nodeName = context->GetNodeName();

    auto platformInfo = context->GetPlatformInfo();
    OPS_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    // 分轨硬要求：三组并发（S/F/O 常驻消费），至少 MIN_AIV_NUM 个 v 核
    OP_TILING_CHECK(
        aivNum < MIN_AIV_NUM,
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{
                nodeName,
                CreateErrorMsg("rail requires at least %u AIV cores, got aivNum=%u", MIN_AIV_NUM, aivNum).data()})),
        return ge::GRAPH_FAILED);
    uint32_t numBlocks = ascendcPlatform.CalcTschNumBlocks(aivNum, 0, aivNum);
    OP_TILING_CHECK(
        numBlocks > aivNum,
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{
                nodeName,
                CreateErrorMsg("rail blockNum(%u) exceeds AIV core capacity(%u)", numBlocks, aivNum).data()})),
        return ge::GRAPH_FAILED);
    context->SetBlockDim(numBlocks);
    tilingData.aivNum = aivNum;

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
    return ge::GRAPH_SUCCESS;
}

// ─────────────────────── 分轨 tiling data ───────────────────────

// 分轨 unique 子批预算派生量（availableForPool 按 uint64 口径）
struct RailUniquePool {
    uint32_t maxByPong;
    uint32_t accumNeed;
    uint32_t uniqueEntryBytes;
    uint32_t fp32RowStride;
    uint64_t availableForPool;
    bool needCast;
    bool fullRowFits;
};

// 分轨基础布局：numEntries int32 域校验 + dtype/hiddenBytes + commBufferSize 落表
static ge::graphStatus SetRailBaseLayout(const gert::TilingContext* context, const char* nodeName,
                                         EngramFetchGradTilingData& tilingData, uint32_t worldSize,
                                         int64_t& bytesPerElem)
{
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    auto numEntriesPerRankPtr = attrs->GetAttrPointer<int64_t>(ATTR_NUM_ENTRIES_PER_RANK);
    OP_CHECK_NULL_WITH_CONTEXT(context, numEntriesPerRankPtr);
    tilingData.numEntriesPerRank = static_cast<int32_t>(*numEntriesPerRankPtr);
    // int32 空间校验：entry id 空间按 world 口径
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

// 分轨拼行批：P 行距 uint16 预算校验 + 批行数推导，并反解窗口行数 N（信用窗口校验）
static ge::graphStatus CalcRailWinRows(const char* nodeName, const RailTopology& topo,
                                       EngramFetchGradTilingData& tilingData, uint32_t& rowStride, uint32_t& batchRows)
{
    // ═══ 发送批行数（单次 WJE ≤ MAX_BLOCK_LEN_BYTES×格数；行头聚合 UB = 批行数 × 32B，不进 WIN 结构公式） ═══
    // blockLen 为 uint16，预算 MAX_BLOCK_LEN_BYTES（与 kernel 同源）：P 整除 65536 的满批 65536B 会截断为 0、拷 0
    // 字节； 行距在 int64 域校验后硬拒绝超预算值（host 期干净报错）
    const int64_t rowStrideI64 = AlignTo(tilingData.hiddenBytes + Mc2Kernel::ROW_HEAD_BYTES, Mc2Kernel::UB_ALIGN); // P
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

    // ═══ N 反解：把默认 buffer 分完——向下取整装到装不下为止（非 2 的幂，
    //     环形回绕用条件减法）；尾差 < W×P 留 DFX；校验 N ≥ 2×批行数（信用窗口有效） ═══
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

// 分轨收集容量校验：cap=recv_local_entry.dim0 与 gradUniqueRows 覆盖性
static ge::graphStatus CheckRailCollectCap(const char* nodeName, const EngramFetchGradTilingData& tilingData,
                                           int64_t totalRecv, int64_t gradUniqueRows, int64_t& cap)
{
    // ═══ 收集数组容量：cap = recv_local_entry.dim0（前向记账直接提供，零新增 attr） ═══
    cap = totalRecv;
    OP_TILING_CHECK(cap < 0 || cap > INT64_MAX / tilingData.hiddenBytes,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        nodeName, "recv_local_entry", std::to_string(cap).c_str(),
                        (std::string("collect cap overflow (cap > INT64_MAX/hiddenBytes, hiddenBytes=") +
                         std::to_string(tilingData.hiddenBytes) + ")")
                            .c_str()),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        gradUniqueRows < cap,
        OP_LOGE_FOR_INVALID_VALUE(nodeName, "grad_unique_out", std::to_string(gradUniqueRows).c_str(),
                                  (std::string(">= cap (") + std::to_string(cap) +
                                   " = recv_local_entry.dim0; rail output rows must cover expected reverse inflow)")
                                      .c_str()),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 分轨常驻 UB 预算：O(1) 三件套 + 收件区头/拼行块/自旋格/游标
static ge::graphStatus CalcRailPermanentUb(const char* nodeName, const EngramFetchGradTilingData& tilingData,
                                           uint32_t rowStride, uint32_t batchRows, uint32_t& statusBytes,
                                           uint64_t& permanentUb)
{
    // ═══ UB 常驻 O(1)（与 world 无关——替换老的 O(rankSize) 三件套） ═══
    const uint32_t rowHeadBytes = batchRows * Mc2Kernel::ROW_HEAD_BYTES; // 行头聚合块
    statusBytes = static_cast<uint32_t>(
        AlignTo(Mc2Kernel::RAIL_STATUS_SLOT_NUM * Mc2Kernel::STATE_OFFSET +
                    static_cast<int64_t>(tilingData.aivNum) * Mc2Kernel::RAIL_STATUS_PER_CORE_BYTES,
                Mc2Kernel::UB_ALIGN));
    uint32_t coreArrayBytes = static_cast<uint32_t>(
        AlignTo(AlignTo(static_cast<int64_t>(tilingData.aivNum) * sizeof(int32_t), Mc2Kernel::UB_ALIGN) +
                    static_cast<int64_t>(tilingData.aivNum) * sizeof(int32_t),
                Mc2Kernel::UB_ALIGN));
    uint32_t tempBytes = statusBytes;
    if (tempBytes < Mc2Kernel::ENTRY_BATCH_CAP * sizeof(int32_t)) {
        tempBytes = Mc2Kernel::ENTRY_BATCH_CAP * sizeof(int32_t);
    }
    if (tempBytes < coreArrayBytes) {
        tempBytes = coreArrayBytes;
    }
    uint32_t indicesBytes = Mc2Kernel::IDX_BUF_BYTES; // unsort perm 分片 + sendCounts walk 分块
    // 常驻 UB 预算账本：信用读自旋格 + 收件区三计数头 + 行头聚合块 + 游标/桶指针 + S 核流表
    const uint64_t creditSpinBytes = Mc2Kernel::UB_ALIGN;  // 信用读自旋格
    const uint64_t cursorBytes = 2U * Mc2Kernel::UB_ALIGN; // 游标/桶指针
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

// 分轨 unique 池派生（fullRowFits 初判 + 池不足判否）
static RailUniquePool CalcRailUniquePool(const EngramFetchGradTilingData& tilingData, uint64_t permanentUb,
                                         int64_t hiddenDim)
{
    // ═══ 阶段 C（unique/sort）缓冲预算——逻辑与老实现同口径（与 world 无关） ═══
    RailUniquePool pool;
    pool.fullRowFits = tilingData.hiddenBytes <= static_cast<int64_t>(Mc2Kernel::GRAD_BUF_BYTES);
    uint32_t inRowStride = static_cast<uint32_t>(AlignTo(tilingData.hiddenBytes, Mc2Kernel::UB_ALIGN));
    pool.maxByPong = Mc2Kernel::GRAD_PING_BYTES / inRowStride;
    if (pool.maxByPong < 1U) {
        pool.maxByPong = 1U;
    }
    pool.fp32RowStride =
        static_cast<uint32_t>(AlignTo(static_cast<int64_t>(tilingData.hiddenDim) * sizeof(float), Mc2Kernel::UB_ALIGN));
    pool.accumNeed =
        Mc2Kernel::ACCUM_BUF_COPIES *
        static_cast<uint32_t>(AlignTo(static_cast<int64_t>(tilingData.hiddenDim) * sizeof(float), Mc2Kernel::UB_ALIGN));
    pool.needCast = (tilingData.inputDtype != static_cast<int32_t>(ge::DT_FLOAT));
    pool.uniqueEntryBytes = Mc2Kernel::FLUSH_CAST_HEAD_BYTES;
    if (tilingData.outputDtype != static_cast<int32_t>(ge::DT_FLOAT)) {
        pool.uniqueEntryBytes +=
            DOUBLE_BUFFER_NUM * static_cast<uint32_t>(AlignTo(hiddenDim * HALF_DTYPE_BYTES, Mc2Kernel::UB_ALIGN));
        if (pool.uniqueEntryBytes > Mc2Kernel::ENTRY_BUF_BYTES) {
            pool.fullRowFits = false;
        }
    }
    pool.availableForPool = tilingData.ubSize - permanentUb;
    uint32_t minUniqueNeed = Mc2Kernel::GRAD_BUF_BYTES + pool.uniqueEntryBytes + pool.accumNeed +
                             (pool.needCast ? DOUBLE_BUFFER_NUM * pool.fp32RowStride : 0U);
    if (minUniqueNeed > pool.availableForPool) {
        pool.fullRowFits = false;
    }
    return pool;
}

// 分轨 unique 子批：整行模式取小 / 分块模式按 chunk 行容量
static ge::graphStatus CalcRailGradSubBatch(const char* nodeName, EngramFetchGradTilingData& tilingData,
                                            int64_t bytesPerElem, const RailUniquePool& pool)
{
    if (pool.fullRowFits) {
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
    } else {
        if (SolveChunkElems(nodeName, bytesPerElem, tilingData.hiddenDim, pool.availableForPool, tilingData.chunkElems,
                            tilingData.gradSubBatch) != ge::GRAPH_SUCCESS) {
            OP_LOGE_WITHOUT_REPORT(nodeName, "solve chunk elems failed.");
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

// 分轨三组核数：S 每目的 1 核（单写者环形流，目的数 = owner 槽 + 轨道槽），其余核按 F:O ≈ 1:2
// 组成读池（F 消费 rail 区、O 消费 owner 区 + 本地桶；O 侧多一份本地桶收集故多配）
static ge::graphStatus CalcRailCorePartition(const char* nodeName, EngramFetchGradTilingData& tilingData)
{
    const uint32_t aiv = tilingData.aivNum;
    constexpr uint32_t sendCapDivisor = 4U; // S 核上限 = aiv/4（每目的 1 核，封顶防挤占读池）
    constexpr uint32_t fwdRestDivisor = 3U; // F = rest/3，余下归 O（F:O ≈ 1:2）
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

// 分轨 SortLib 参数（total → cap=totalRecv 口径）
static ge::graphStatus CalcRailSortLibTiling(const char* nodeName, EngramFetchGradTilingData& tilingData, int64_t cap,
                                             uint32_t statusBytes, uint32_t batchRows)
{
    // ═══ SortLib 参数（total → cap=totalRecv 口径） ═══
    uint32_t sortCoreCnt = tilingData.aivNum / RAIL_SORT_CORE_DIVISOR;
    if (sortCoreCnt < 1U) {
        sortCoreCnt = 1U;
    }
    tilingData.sortCoreCnt = sortCoreCnt;

    uint64_t sortTileCalibReserve = Mc2Kernel::HCOMM_INIT_SIZE + statusBytes + batchRows * Mc2Kernel::ROW_HEAD_BYTES +
                                    A2A_COPY_BUFFER_NUM * Mc2Kernel::A2A_COPY_HALF_BYTES;
    constexpr uint64_t kSortLibFixedBytes = Mc2Kernel::SORT_LIB_FIXED_BYTES;
    constexpr uint64_t kMinTileElems = SORT_MIN_TILE_ELEMS;
    constexpr uint64_t kBytesPerElem = Mc2Kernel::SORT_BYTES_PER_ELEM;
    constexpr uint32_t kSortTmpHeadBytes = Mc2Kernel::SORT_TMP_HEAD_BYTES;
    constexpr uint32_t kSortTmpTailBytes = Mc2Kernel::SORT_TMP_TAIL_BYTES;
    constexpr uint32_t kSortTmpBytesPerGroup = Mc2Kernel::SORT_TMP_BYTES_PER_GROUP;
    constexpr uint32_t kSortTmpGroupTiles = Mc2Kernel::SORT_TMP_GROUP_TILES;
    const uint64_t sortNeed = kSortLibFixedBytes + kMinTileElems * kBytesPerElem;
    // 平台资源不足导致的 Tiling 失败按 EZ1008 首报（裸 OP_LOGE 写死 EZ9999 内部码，不可对外首报）；
    // 先比再减：ubSize 小于预留时无符号减法会下溢成极大值而误放行
    if (tilingData.ubSize <= sortTileCalibReserve || (tilingData.ubSize - sortTileCalibReserve) < sortNeed) {
        ReportPlatformTilingFailure(
            nodeName, "SortLib UB budget too small: ubSize=" + std::to_string(tilingData.ubSize) + ", calibReserve=" +
                          std::to_string(sortTileCalibReserve) + ", need>=" + std::to_string(sortNeed));
        return ge::GRAPH_FAILED;
    }
    const uint64_t budget = tilingData.ubSize - sortTileCalibReserve;

    constexpr uint32_t tilesPerSortCore = TILES_PER_SORT_CORE;
    uint32_t numTile =
        static_cast<uint32_t>((cap + sortCoreCnt * tilesPerSortCore - 1) / (sortCoreCnt * tilesPerSortCore));
    uint32_t ubCap = static_cast<uint32_t>((budget - kSortLibFixedBytes) / kBytesPerElem);
    if (numTile < kMinTileElems) {
        numTile = kMinTileElems;
    }
    if (numTile > ubCap) {
        numTile = ubCap;
    }
    tilingData.sortNumTileData = numTile;
    tilingData.sortTileCount = static_cast<uint32_t>((cap + numTile - 1) / numTile);
    uint32_t roundTile = (numTile + kSortTmpGroupTiles - 1U) / kSortTmpGroupTiles * kSortTmpGroupTiles;
    tilingData.sortTmpUbSize = kSortTmpHeadBytes + kSortTmpBytesPerGroup * roundTile + kSortTmpTailBytes;
    return ge::GRAPH_SUCCESS;
}

/// @brief 分轨 tilingData 落表：拓扑、行距、批行数、N 反解、SortLib 参数、UB 预算校验
/// @note N 反解把 commBufferSize 分满；批行数按 65504B 预算（blockLen 为 uint16）
static ge::graphStatus SetRailTilingData(const gert::TilingContext* context, EngramFetchGradTilingData& tilingData,
                                         const RailTopology& topoArg, int64_t numTokens, uint32_t worldSize,
                                         int64_t totalRecv, int64_t hiddenDim, int64_t gradUniqueRows)
{
    const char* nodeName = context->GetNodeName();
    tilingData.numTokens = numTokens;
    tilingData.rankSize = worldSize; // 分轨语义：world
    tilingData.totalRecv = totalRecv;
    tilingData.hiddenDim = hiddenDim;
    int64_t bytesPerElem = 0;
    OP_TILING_CHECK(SetRailBaseLayout(context, nodeName, tilingData, worldSize, bytesPerElem) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "SetRailBaseLayout failed."), return ge::GRAPH_FAILED);
    // ═══ 拓扑落表（感知 ranksPerSupernode → kernel 唯一权威；超节点数/轨道数 tiling 与 kernel 同公式推导） ═══
    RailTopology topo = topoArg;
    tilingData.ranksPerSupernode = topo.ranksPerSupernode;
    uint32_t rowStride = 0;
    uint32_t batchRows = 0;
    OP_TILING_CHECK(CalcRailWinRows(nodeName, topo, tilingData, rowStride, batchRows) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CalcRailWinRows failed."), return ge::GRAPH_FAILED);
    int64_t cap = 0;
    OP_TILING_CHECK(CheckRailCollectCap(nodeName, tilingData, totalRecv, gradUniqueRows, cap) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckRailCollectCap failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CalcRailCorePartition(nodeName, tilingData) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CalcRailCorePartition failed."), return ge::GRAPH_FAILED);
    uint32_t statusBytes = 0;
    uint64_t permanentUb = 0;
    OP_TILING_CHECK(
        CalcRailPermanentUb(nodeName, tilingData, rowStride, batchRows, statusBytes, permanentUb) != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(nodeName, "CalcRailPermanentUb failed."), return ge::GRAPH_FAILED);
    // ═══ 阶段 C（unique/sort）缓冲预算——逻辑与老实现同口径（与 world 无关） ═══
    RailUniquePool pool = CalcRailUniquePool(tilingData, permanentUb, hiddenDim);
    OP_TILING_CHECK(CalcRailGradSubBatch(nodeName, tilingData, bytesPerElem, pool) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CalcRailGradSubBatch failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CalcRailSortLibTiling(nodeName, tilingData, cap, statusBytes, batchRows) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CalcRailSortLibTiling failed."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ─────────────────────── 分轨 workspace（11 段布局） ───────────────────────

// 分轨 workspace 逐段尺寸（①-⑪ + 排序区）
struct RailWorkSpaceSegs {
    int64_t gradSorted{0};     // ① UnsortGrad 产出（行 = [32B 头 | 数据]，按 dst 升序段）
    int64_t ownerSorted{0};    // ② 每行 dst 伴随数组
    int64_t bucketSeg{0};      // ③ 桶表（头部 + 核条带 + 任务表）
    int64_t relay{0};          // ④ F 暂存环
    int64_t relayCtl{0};       // ⑤ relay 三表（staged/drained/eof）
    int64_t collectEntry{0};   // ⑥ O 组收集条目号
    int64_t collectRows{0};    // ⑦ O 组收集行
    int64_t counterScratch{0}; // ⑧ 信用读落地格
    int64_t recvPrefix{0};     // ⑨ recv_counts 前缀
    int64_t sendPrefix{0};     // ⑩ send_counts 前缀
    int64_t flagScratch{0};    // ⑪ collectedCount + S/F 汇总槽
    int64_t segCount{0};       // 排序区 segCount
    int64_t coreStart{0};      // 排序区 coreStart
    int64_t poolCtl{0};        // 多核读池控制块（rail + owner 区，每区 claim 槽 + 每核进度槽）
    int64_t sortTotal{0};      // 排序区总量
};

// 分轨 grad 行 stride：hiddenBytes 加行头后 align32，且须不超 UINT32_MAX
static ge::graphStatus CalcRailRowStride(const char* nodeName, int64_t hiddenBytes, uint32_t& rowStride)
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

// 分轨 workspace 逐段乘加溢出校验（gradSorted/collectRows/hiddenDim×cap）
static ge::graphStatus CheckRailWorkSpaceOverflow(const char* nodeName, int64_t numTokens, int64_t hiddenBytes,
                                                  int64_t cap, int64_t hiddenDim)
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

// 分轨 workspace ①-⑪ 段尺寸
static void CalcRailTransferSegs(const EngramFetchGradTilingData& tilingData, const RailTopology& topo,
                                 uint32_t rowStride, RailWorkSpaceSegs& segs)
{
    const int64_t numTokens = tilingData.numTokens;
    const int64_t cap = tilingData.totalRecv; // cap = recv_local_entry.dim0（零新增 attr）
    const uint32_t aivNum = tilingData.aivNum;
    const int64_t world = static_cast<int64_t>(tilingData.rankSize);
    // ① gradSorted：UnsortGrad 产出（按 dst 升序段）
    segs.gradSorted = numTokens * static_cast<int64_t>(rowStride); // 行 = [32B 头 | 数据]，S 核整行直发
    // ② ownerSorted：每行 dst 伴随数组
    segs.ownerSorted = AlignTo(numTokens * static_cast<int64_t>(sizeof(int32_t)), Mc2Kernel::UB_ALIGN);
    // ③ 桶表：头部(taskCount+每核段数) + 核条带(段(dst,start,cnt)×3 int32) + 任务表((kind,dst,start,cnt)×4)
    //    条带容量 = 行/核+2；任务容量 = numTokens+核数（每核段数上界之和）
    int64_t stripCap = (numTokens + aivNum - 1) / aivNum + 2;
    segs.bucketSeg = AlignTo((1 + aivNum) * static_cast<int64_t>(sizeof(int32_t)), Mc2Kernel::UB_ALIGN) +
                     static_cast<int64_t>(aivNum) * stripCap * static_cast<int64_t>(Mc2Kernel::RAIL_STRIP_ENT_BYTES) +
                     (numTokens + aivNum) * static_cast<int64_t>(Mc2Kernel::RAIL_TASK_ENT_BYTES);
    segs.bucketSeg = AlignTo(segs.bucketSeg, Mc2Kernel::UB_ALIGN);
    // ④ F 暂存环：fCoreCnt × ranksPerSupernode 槽 × RELAY_RING_SLOTS×batchRows 行 × P——每 (F核, owner 槽)
    //    一个 SPSC 环格（F 备行 / 属主 S 核发走）；容量 ×K 让 F 一次可备 K 批再被背压
    segs.relay = static_cast<int64_t>(tilingData.fwdCoreCnt) * static_cast<int64_t>(topo.ranksPerSupernode) *
                 static_cast<int64_t>(Mc2Kernel::RELAY_RING_SLOTS) * tilingData.batchRows * rowStride;
    // ⑤ relay 三表：staged（F 已备行数，F 单写）/ drained（属主 S 核游标，S 单写）/
    //    eof（F 相位完结标记）——各 align32(fCoreCnt×ranksPerSupernode×4)，与 kernel 逐段一致
    int64_t relayCtlBytes =
        AlignTo(static_cast<int64_t>(tilingData.fwdCoreCnt) * static_cast<int64_t>(topo.ranksPerSupernode) *
                    static_cast<int64_t>(sizeof(int32_t)),
                Mc2Kernel::UB_ALIGN);
    segs.relayCtl = static_cast<int64_t>(Mc2Kernel::RAIL_RELAY_CTL_TABLES) * relayCtlBytes;
    // ⑥ collectEntry：O 组收集条目号
    segs.collectEntry = AlignTo(cap * static_cast<int64_t>(sizeof(int32_t)), Mc2Kernel::UB_ALIGN);
    // ⑦ collectRows：O 组收集行
    segs.collectRows = cap * tilingData.hiddenBytes;
    // ⑧ counterScratch：信用读落地格（每核独占 32B）
    segs.counterScratch = static_cast<int64_t>(aivNum) * Mc2Kernel::UB_ALIGN;
    // ⑨ recvPrefix：recv_counts 前缀（收集侧按 src 查段首）
    segs.recvPrefix = AlignTo(world * static_cast<int64_t>(sizeof(int32_t)), Mc2Kernel::UB_ALIGN);
    // ⑩ sendPrefix：send_counts 前缀（MarkOwnerSorted 二分定位；多一槽存末尾总数）
    segs.sendPrefix = AlignTo((world + 1) * static_cast<int64_t>(sizeof(int32_t)), Mc2Kernel::UB_ALIGN);
    // ⑪ flagScratch：collectedCount + S ΣwriteCnt + F Σstaged（后两者为 AtomicAdd 目标）
    segs.flagScratch = static_cast<int64_t>(Mc2Kernel::RAIL_FLAG_AREA_BYTES);
}

// 分轨 workspace 排序/去重区段（老公式，totalRecv → cap；segCount/coreStart/sortCompanion/sort 六段/sortBarrier）
static ge::graphStatus CalcRailSortSegs(const char* nodeName, const EngramFetchGradTilingData& tilingData, int64_t cap,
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
    int64_t wsSortCompanion = AlignTo(cap * static_cast<int64_t>(sizeof(int32_t)), Mc2Kernel::UB_ALIGN);

    // radix 常量：workspace 契约，与 kernel / train 侧同源（engram_rail_route.h）
    constexpr int64_t kRadixRounds = Mc2Kernel::SORT_RADIX_ROUNDS;
    constexpr int64_t kRadixBinNum = Mc2Kernel::SORT_RADIX_BIN_NUM;
    constexpr int64_t kRadixCountBytes = Mc2Kernel::SORT_RADIX_COUNT_BYTES;
    constexpr int64_t kRadixHistElemBytes = Mc2Kernel::SORT_RADIX_HIST_ELEM_BYTES;
    constexpr int64_t kRadixHistArrayNum = Mc2Kernel::SORT_RADIX_HIST_ARRAY_NUM;
    int64_t slSeg0 = AlignTo(kRadixBinNum * kRadixRounds * kRadixCountBytes, Mc2Kernel::UB_ALIGN);
    int64_t slSeg1 =
        AlignTo(static_cast<int64_t>(tilingData.sortTileCount) * kRadixBinNum * kRadixRounds * kRadixCountBytes,
                Mc2Kernel::UB_ALIGN);
    int64_t slSeg2 = AlignTo(cap * static_cast<int64_t>(sizeof(int32_t)), Mc2Kernel::UB_ALIGN);
    int64_t slSeg3 = kRadixHistArrayNum *
                     AlignTo(static_cast<int64_t>(tilingData.sortTileCount) * kRadixBinNum * kRadixHistElemBytes,
                             Mc2Kernel::UB_ALIGN);
    int64_t slSeg4 =
        AlignTo(static_cast<int64_t>(tilingData.sortTileCount) * tilingData.sortNumTileData, Mc2Kernel::UB_ALIGN);
    int64_t slSeg5 = AlignTo(cap * static_cast<int64_t>(sizeof(int32_t)), Mc2Kernel::UB_ALIGN);

    constexpr int64_t SOFT_BARRIER_MAX_GENS = static_cast<int64_t>(Mc2Kernel::SOFT_BARRIER_MAX_GENS);
    int64_t wsSortBarrier = SOFT_BARRIER_MAX_GENS *
                            ((static_cast<int64_t>(tilingData.aivNum) * static_cast<int64_t>(Mc2Kernel::STATE_OFFSET) +
                              Mc2Kernel::UB_ALIGN - 1) /
                             Mc2Kernel::UB_ALIGN * Mc2Kernel::UB_ALIGN);
    segs.sortTotal = wsSortCompanion + slSeg0 + slSeg1 + slSeg2 + slSeg3 + slSeg4 + slSeg5 + wsSortBarrier;
    return ge::GRAPH_SUCCESS;
}

/// @brief 分轨 workspace 尺寸计算（与 kernel CalcWorkSpaceOffset 逐段一致）
///        落表：①-⑪ 段 + 排序区 + 系统预留
static ge::graphStatus SetRailWorkSpace(gert::TilingContext* context, const EngramFetchGradTilingData& tilingData)
{
    const char* nodeName = context->GetNodeName();
    size_t* workSpaces = context->GetWorkspaceSizes(1);
    OP_TILING_CHECK(workSpaces == nullptr,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{nodeName, "workSpaces is nullptr."})),
                    return ge::GRAPH_FAILED);

    int64_t numTokens = tilingData.numTokens;
    int64_t hiddenBytes = tilingData.hiddenBytes;
    int64_t cap = tilingData.totalRecv; // cap = recv_local_entry.dim0（零新增 attr）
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

// ═══ 分轨 tiling 主入口（老 tiling 入口 EngramFetchGradTilingFunc 转调）═══
/// @brief EngramFetchGrad 分轨模型 tiling 主入口
ge::graphStatus EngramFetchGradRailAlignedTilingFunc(gert::TilingContext* context)
{
    OP_TILING_CHECK(context == nullptr,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{"engram_fetch_grad_railaligned_tiling",
                                                                        "failed to get tiling context."})),
                    return ge::GRAPH_FAILED);
    const char* nodeName = context->GetNodeName();
    // nodeName 为空时不可作 entityName 传入宏（宏内 std::string 构造空指针为 UB）——
    // 以入口字面量兜底上报，与上行 context 判空分支口径一致
    OP_TILING_CHECK(nodeName == nullptr, OP_LOGE_WITH_INVALID_INPUT("engram_fetch_grad_railaligned_tiling", "nodeName"),
                    return ge::GRAPH_FAILED);

    EngramFetchGradTilingData* tilingData = context->GetTilingData<EngramFetchGradTilingData>();
    OP_TILING_CHECK(tilingData == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "tilingData"), return ge::GRAPH_FAILED);

    int64_t numTokens = 0;
    uint32_t worldSize = 0;
    int64_t totalRecv = 0;
    int64_t hiddenDim = 0;
    int64_t gradUniqueRows = 0;
    RailTopology topoAttr;
    OP_TILING_CHECK(CheckRailTensorDataType(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail check input/output dtype/format failed."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        CheckRailTensorDim(context, numTokens, worldSize, totalRecv, hiddenDim, gradUniqueRows) != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(nodeName, "rail check input/output shape failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRailAttrs(context, topoAttr) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail check attrs failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(SetRailPlatformInfo(context, *tilingData) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail set platform info failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(context->SetScheduleMode(SCHEDULE_MODE_BATCH) != ge::GRAPH_SUCCESS,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{nodeName, "rail SetScheduleMode(1) failed"})),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(SetRailTilingData(context, *tilingData, topoAttr, numTokens, worldSize, totalRecv, hiddenDim,
                                      gradUniqueRows) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail set tiling data failed."), return ge::GRAPH_FAILED);

    // 框架按分轨 tilingKey 实例分轨 kernel 模板
    context->SetTilingKey(GET_TPL_TILING_KEY(ENGRAM_FETCH_GRAD_RAIL_MODE));

    OP_TILING_CHECK(SetRailWorkSpace(context, *tilingData) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail set workspace failed."), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// 新老模板分发判据信息：感知 attr 与 ctx/sendCounts 形状
struct RailDispatchInfo {
    bool attrSensed{false};       // 感知 attr 是否合法（缺省/非法按 128 判界）
    int64_t ranksPerSupernode{0}; // 判界用每超节点卡数
    int64_t railCtxElems{0};      // commContext.dim0
    int64_t railWorld{-1};        // send_counts.dim0/8，非法为 -1
};

// 推导分发判据：attr 缺省 128；ctx 长度/ sendCounts 长度仅作一致性判定输入
static ge::graphStatus DeriveRailDispatchInfo(const gert::TilingContext* context, const char* nodeName,
                                              RailDispatchInfo& info)
{
    auto railAttrs = context->GetAttrs();
    OP_TILING_CHECK(railAttrs == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "attrs"), return ge::GRAPH_FAILED);
    // 128 = 新老模板分发兼容边界（非感知缺省）：attr 未感知/非法时按 128 判界
    constexpr int64_t dispatchDefaultRanksPerSupernode = 128;
    auto ranksPerSupernodePtr = railAttrs->GetAttrPointer<int64_t>(ATTR_RANKS_PER_SUPERNODE);
    info.attrSensed = ranksPerSupernodePtr != nullptr && *ranksPerSupernodePtr > 0 &&
                      *ranksPerSupernodePtr <= static_cast<int64_t>(Mc2Kernel::MAX_QP_SIZE);
    info.ranksPerSupernode = info.attrSensed ? *ranksPerSupernodePtr : dispatchDefaultRanksPerSupernode;
    const gert::StorageShape* railCtxShape = context->GetInputShape(IN_COMM_CONTEXT);
    OP_TILING_CHECK(railCtxShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "commContext"),
                    return ge::GRAPH_FAILED);
    info.railCtxElems = railCtxShape->GetStorageShape().GetDim(0);
    const gert::StorageShape* railSendShape = context->GetInputShape(IN_SEND_COUNTS);
    OP_TILING_CHECK(railSendShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "sendCounts"),
                    return ge::GRAPH_FAILED);
    int64_t railSendDim0 = railSendShape->GetStorageShape().GetDim(0);
    info.railWorld = (railSendDim0 > 0 && railSendDim0 % SEND_COUNTS_ALIGN_FACTOR == 0) ?
                         railSendDim0 / SEND_COUNTS_ALIGN_FACTOR :
                         -1;
    return ge::GRAPH_SUCCESS;
}

// 分发反例校验：world > ranksPerSupernode 但建链产物非平铺 rail ctx
static ge::graphStatus CheckRailCtxMismatch(const RailDispatchInfo& info, const char* nodeName)
{
    OP_TILING_CHECK(info.railWorld > info.ranksPerSupernode && info.railCtxElems != Mc2Kernel::CTX_RAIL_ELEMS &&
                        info.railCtxElems != 0 && (info.attrSensed || info.railCtxElems != Mc2Kernel::CTX_LEGACY_ELEMS),
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        nodeName, "comm_context", std::to_string(info.railCtxElems).c_str(),
                        (std::string("world=") + std::to_string(info.railWorld) +
                         " (>ranks_per_supernode=" + std::to_string(info.ranksPerSupernode) +
                         ") requires flat rail ctx " + std::to_string(Mc2Kernel::CTX_RAIL_ELEMS) +
                         " int32; rebuild ElasticBuffer under rail-aligned link setup (allow_hybrid_mode=True)")
                            .c_str()),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 老模板（非分轨）tiling 主体：校验 → 平台信息 → tilingData → tilingKey → workspace
static ge::graphStatus RunLegacyTiling(gert::TilingContext* context, const char* nodeName)
{
    OP_LOGI(nodeName, "Enter EngramFetchGrad tiling func.");

    EngramFetchGradTilingData* tilingData = context->GetTilingData<EngramFetchGradTilingData>();
    OP_TILING_CHECK(tilingData == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "tilingData"), return ge::GRAPH_FAILED);

    int64_t numTokens = 0;
    uint32_t rankSize = 0;
    int64_t totalRecv = 0;
    int64_t hiddenDim = 0;
    OP_TILING_CHECK(TilingCheckEngramFetchGrad(context, numTokens, rankSize, totalRecv, hiddenDim) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check input/output failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckAttrs(context) != ge::GRAPH_SUCCESS, OP_LOGE_WITHOUT_REPORT(nodeName, "check attrs failed."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(SetPlatformInfo(context, *tilingData) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "set platform info failed."), return ge::GRAPH_FAILED);
    auto schedRet = context->SetScheduleMode(SCHEDULE_MODE_BATCH);
    OP_TILING_CHECK(schedRet != ge::GRAPH_SUCCESS,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{nodeName, "SetScheduleMode(1) failed"})),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(SetTilingData(context, *tilingData, numTokens, rankSize, totalRecv, hiddenDim) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "set tiling data failed."), return ge::GRAPH_FAILED);
    SetTilingKey(context);
    OP_TILING_CHECK(SetWorkSpace(context, *tilingData) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "set workspace failed."), return ge::GRAPH_FAILED);
    PrintEngramFetchGradTilingData(tilingData, nodeName);
    OP_LOGI(nodeName, "EngramFetchGrad tiling end.");
    return ge::GRAPH_SUCCESS;
}

// 总入口：分轨/老模板分发后串行调用
static ge::graphStatus EngramFetchGradTilingFunc(gert::TilingContext* context)
{
    OP_TILING_CHECK(context == nullptr,
                    REPORT_PREDEFINED_ERR_MSG(
                        "EZ1008", (std::vector<const char*>{"opName", "reason"}),
                        (std::vector<const char*>{"engram_fetch_grad_tiling", "failed to get tiling context."})),
                    return ge::GRAPH_FAILED);
    const char* nodeName = context->GetNodeName();
    OP_TILING_CHECK(nodeName == nullptr, OP_LOGE_WITH_INVALID_INPUT("engram_fetch_grad_tiling", "nodeName"),
                    return ge::GRAPH_FAILED);

    // ═══ 分轨模型分发：world > ranksPerSupernode（attr 缺省 128）且平铺 rail ctx → 分轨模板；
    //     ctx 长度仅为建链产物一致性防御断言；world == ranksPerSupernode 单超节点走老模板。═══
    RailDispatchInfo railInfo;
    OP_TILING_CHECK(DeriveRailDispatchInfo(context, nodeName, railInfo) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "derive rail dispatch info failed."), return ge::GRAPH_FAILED);
    if (railInfo.railWorld > railInfo.ranksPerSupernode && railInfo.railCtxElems == Mc2Kernel::CTX_RAIL_ELEMS) {
        // 轨道分支：world > ranksPerSupernode（跨超节点轨道腿存在）且建链产物为平铺 rail ctx
        OP_LOGI(nodeName, "Enter rail-aligned tiling func, world=%lld, ranksPerSupernode=%lld.", railInfo.railWorld,
                railInfo.ranksPerSupernode);
        return EngramFetchGradRailAlignedTilingFunc(context);
    }
    OP_TILING_CHECK(CheckRailCtxMismatch(railInfo, nodeName) != ge::GRAPH_SUCCESS,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{nodeName, "rail ctx mismatch."})),
                    return ge::GRAPH_FAILED);

    return RunLegacyTiling(context, nodeName);
}

IMPL_OP_OPTILING(EngramFetchGrad).Tiling(EngramFetchGradTilingFunc);
} // namespace Mc2Tiling
