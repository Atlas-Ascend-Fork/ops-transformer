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
 * \file engram_fetch_grad_tiling_checker.cpp
 * \brief EngramFetchGrad tiling：输入校验
 */

#include <string>
#include <climits>
#include <cstdint>
#include <algorithm>
#include "mc2_log.h"
#include "graph/utils/type_utils.h"
#include "register/op_def_registry.h"
#include "../../../../common/moe/op_kernel/engram_window.h"
#include "engram_fetch_grad_tiling.h"

using namespace AscendC;
using namespace ge;

namespace Mc2Tiling {

ge::graphStatus EngramFetchGradTiling::CheckTensorPtrNullptr(const gert::TilingContext* context)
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

ge::graphStatus EngramFetchGradTiling::CheckCommContextDtype(const gert::TilingContext* context, const char* nodeName)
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

ge::graphStatus EngramFetchGradTiling::CheckGradFetchedDtype(const gert::TilingContext* context, const char* nodeName)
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

ge::graphStatus EngramFetchGradTiling::CheckCountsDtype(const gert::TilingContext* context, const char* nodeName)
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

ge::graphStatus EngramFetchGradTiling::CheckEntryDtype(const gert::TilingContext* context, const char* nodeName)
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

ge::graphStatus EngramFetchGradTiling::CheckGradUniqueDtype(const gert::TilingContext* context, const char* nodeName)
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

ge::graphStatus EngramFetchGradTiling::CheckUniqueOutputsDtype(const gert::TilingContext* context, const char* nodeName)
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

ge::graphStatus EngramFetchGradTiling::CheckTensorDataType(const gert::TilingContext* context)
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

ge::graphStatus EngramFetchGradTiling::CheckCommContextShape(const gert::TilingContext* context, const char* nodeName)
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

ge::graphStatus EngramFetchGradTiling::CheckGradShape(const gert::TilingContext* context, const char* nodeName,
                                                      int64_t& numTokens, int64_t& hiddenDim)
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
    OP_TILING_CHECK(
        numTokens < 0 || numTokens > INT32_MAX,
        OP_LOGE_FOR_INVALID_VALUE(nodeName, "gradFetched", (std::string("dim0=") + std::to_string(numTokens)).c_str(),
                                  "[0, INT32_MAX]"),
        return ge::GRAPH_FAILED);
    hiddenDim = gradShape->GetStorageShape().GetDim(1);
    OP_TILING_CHECK(hiddenDim <= 0,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "gradFetched",
                                              (std::string("dim1=") + std::to_string(hiddenDim)).c_str(), "> 0"),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchGradTiling::CheckPermShape(const gert::TilingContext* context, const char* nodeName,
                                                      int64_t numTokens, uint32_t rankSize, int64_t totalRecv)
{
    const gert::StorageShape* permShape = context->GetInputShape(IN_PERM);
    OP_TILING_CHECK(permShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "perm"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(permShape->GetStorageShape().GetDimNum() != DIM_ONE,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        nodeName, "perm", (std::to_string(permShape->GetStorageShape().GetDimNum()) + "D").c_str(),
                        "The shape dim of perm must be 1D."),
                    return ge::GRAPH_FAILED);
    const int64_t words = permShape->GetStorageShape().GetDim(0);
    if (words != numTokens) {
        const auto layout = Mc2Kernel::GetEngramRunLayout(numTokens, rankSize, totalRecv);
        OP_TILING_CHECK(words < 0 || static_cast<uint64_t>(words) != layout.words,
                        OP_LOGE_WITHOUT_REPORT(nodeName, "Expected perm[N] or the complete private run context."),
                        return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchGradTiling::CheckSendCountsShape(const gert::TilingContext* context, const char* nodeName,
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

ge::graphStatus EngramFetchGradTiling::CheckRecvCountsShape(const gert::TilingContext* context, const char* nodeName,
                                                            uint32_t rankSize)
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
    // recvCounts 按 rank 连续排列，每个 rank 一项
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

ge::graphStatus EngramFetchGradTiling::CheckRecvLocalEntryShape(const gert::TilingContext* context,
                                                                const char* nodeName, int64_t& totalRecv)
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
    OP_TILING_CHECK(
        totalRecv < 0 || totalRecv > INT32_MAX,
        OP_LOGE_FOR_INVALID_VALUE(nodeName, "recvLocalEntry",
                                  (std::string("dim0=") + std::to_string(totalRecv)).c_str(), "[0, INT32_MAX]"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchGradTiling::CheckNumRecvShape(const gert::TilingContext* context, const char* nodeName)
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

ge::graphStatus EngramFetchGradTiling::CheckGradUniqueOutShape(const gert::TilingContext* context, const char* nodeName)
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

ge::graphStatus EngramFetchGradTiling::CheckOutputEntryShapes(const gert::TilingContext* context, const char* nodeName)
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

ge::graphStatus EngramFetchGradTiling::CheckOutputCapacity(const gert::TilingContext* context, const char* nodeName,
                                                           int64_t totalRecv, int32_t numEntriesPerRank)
{
    int64_t uniqueCap = (totalRecv < numEntriesPerRank) ? totalRecv : static_cast<int64_t>(numEntriesPerRank);
    const gert::StorageShape* gradUniqueShape = context->GetOutputShape(OUT_GRAD_UNIQUE);
    const gert::StorageShape* uniqueLocalEntryShape = context->GetOutputShape(OUT_UNIQUE_LOCAL_ENTRY);
    OP_TILING_CHECK(gradUniqueShape == nullptr || uniqueLocalEntryShape == nullptr,
                    OP_LOGE_WITH_INVALID_INPUT(nodeName, "gradUniqueOut/uniqueLocalEntryOut"), return ge::GRAPH_FAILED);
    int64_t gradUniqueRows = gradUniqueShape->GetStorageShape().GetDim(0);
    int64_t uniqueLocalEntryRows = uniqueLocalEntryShape->GetStorageShape().GetDim(0);
    OP_TILING_CHECK(gradUniqueRows < uniqueCap || uniqueLocalEntryRows < uniqueCap,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        nodeName, "gradUniqueOut/uniqueLocalEntryOut",
                        (std::to_string(gradUniqueRows) + "/" + std::to_string(uniqueLocalEntryRows)).c_str(),
                        (std::string("dim0 must be >= uniqueCap (") + std::to_string(uniqueCap) +
                         " = min(recv_local_entry.dim0, numEntriesPerRank)); output rows must cover expected unique "
                         "reverse inflow)")
                            .c_str()),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchGradTiling::CheckTensorDim(const gert::TilingContext* context, int64_t& numTokens,
                                                      uint32_t& rankSize, int64_t& totalRecv, int64_t& hiddenDim)
{
    const char* nodeName = context->GetNodeName();

    OP_TILING_CHECK(CheckCommContextShape(context, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check commContext shape failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckGradShape(context, nodeName, numTokens, hiddenDim) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check gradFetched shape failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckSendCountsShape(context, nodeName, rankSize) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check sendCounts shape failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRecvCountsShape(context, nodeName, rankSize) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check recvCounts shape failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRecvLocalEntryShape(context, nodeName, totalRecv) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check recvLocalEntry shape failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckPermShape(context, nodeName, numTokens, rankSize, totalRecv) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check perm shape failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckNumRecvShape(context, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check numRecv shape failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckGradUniqueOutShape(context, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check gradUniqueOut shape failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckOutputEntryShapes(context, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check output entry shapes failed."), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchGradTiling::CheckMainInputsFormat(const gert::TilingContext* context, const char* nodeName)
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

ge::graphStatus EngramFetchGradTiling::CheckAuxInputsFormat(const gert::TilingContext* context, const char* nodeName)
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

ge::graphStatus EngramFetchGradTiling::CheckOutputsFormat(const gert::TilingContext* context, const char* nodeName)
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

ge::graphStatus EngramFetchGradTiling::CheckTensorFormat(const gert::TilingContext* context)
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

ge::graphStatus EngramFetchGradTiling::TilingCheckEngramFetchGrad(const gert::TilingContext* context,
                                                                  int64_t& numTokens, uint32_t& rankSize,
                                                                  int64_t& totalRecv, int64_t& hiddenDim)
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

ge::graphStatus EngramFetchGradTiling::CheckAttrs(const gert::TilingContext* context)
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
} // namespace Mc2Tiling
