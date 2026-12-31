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
 * \file engram_fetch_tiling_checker.cpp
 * \brief EngramFetch tiling：输入校验
 */

#include <string>
#include <climits>
#include <cstdint>
#include <algorithm>
#include "mc2_log.h"
#include "graph/utils/type_utils.h"
#include "register/op_def_registry.h"
#include "../../../../common/moe/op_kernel/engram_window.h"
#include "engram_fetch_tiling.h"

using namespace AscendC;
using namespace ge;

namespace Mc2Tiling {

ge::graphStatus EngramFetchTiling::CheckTensorPtrNullptr(const gert::TilingContext* context)
{
    auto commContextDesc = context->GetInputDesc(IN_COMM_CONTEXT);
    auto indicesDesc = context->GetInputDesc(IN_INDICES);
    auto fetchedDesc = context->GetOutputDesc(OUT_FETCHED);

    OP_CHECK_NULL_WITH_CONTEXT(context, commContextDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, fetchedDesc);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckTensorDataType(const gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();

    auto commContextDesc = context->GetInputDesc(IN_COMM_CONTEXT);
    OP_CHECK_NULL_WITH_CONTEXT(context, commContextDesc);
    OP_TILING_CHECK(commContextDesc->GetDataType() != ge::DT_INT32,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(nodeName, "commContext",
                                                          Ops::Base::ToString(commContextDesc->GetDataType()).c_str(),
                                                          "The dtype of commContext must be DT_INT32."),
                    return ge::GRAPH_FAILED);

    auto indicesDesc = context->GetInputDesc(IN_INDICES);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesDesc);
    OP_TILING_CHECK(indicesDesc->GetDataType() != ge::DT_INT32,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(nodeName, "indices",
                                                          Ops::Base::ToString(indicesDesc->GetDataType()).c_str(),
                                                          "The dtype of indices must be DT_INT32."),
                    return ge::GRAPH_FAILED);

    auto fetchedDesc = context->GetOutputDesc(OUT_FETCHED);
    OP_CHECK_NULL_WITH_CONTEXT(context, fetchedDesc);
    ge::DataType fetchedDtype = fetchedDesc->GetDataType();
    OP_TILING_CHECK(
        !IsContains(FETCH_DTYPE_LIST, fetchedDtype),
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            nodeName, "fetched", Ops::Base::ToString(fetchedDtype).c_str(),
            "The dtype of fetched must be DT_BF16, DT_FLOAT16, DT_FLOAT, DT_FLOAT8_E4M3FN or DT_FLOAT8_E5M2."),
        return ge::GRAPH_FAILED);

    auto localStorageAddrDesc = context->GetInputDesc(IN_LOCAL_STORAGE_ADDR);
    const gert::StorageShape* localStorageAddrShape = context->GetInputShape(IN_LOCAL_STORAGE_ADDR);
    if (localStorageAddrDesc != nullptr && localStorageAddrShape != nullptr) {
        OP_TILING_CHECK(
            localStorageAddrDesc->GetDataType() != ge::DT_INT64,
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(nodeName, "localStorageAddr",
                                                  Ops::Base::ToString(localStorageAddrDesc->GetDataType()).c_str(),
                                                  "The dtype of localStorageAddr must be DT_INT64."),
            return ge::GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckCommContextDim(const gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();
    // input dim check
    const gert::StorageShape* commContextShape = context->GetInputShape(IN_COMM_CONTEXT);
    OP_TILING_CHECK(commContextShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "commContext"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        commContextShape->GetStorageShape().GetDimNum() != DIM_ONE,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            nodeName, "commContext", (std::to_string(commContextShape->GetStorageShape().GetDimNum()) + "D").c_str(),
            "The shape dim of commContext must be 1D."),
        return ge::GRAPH_FAILED);
    int64_t commContextDim0 = commContextShape->GetStorageShape().GetDim(0);
    OP_LOGD(nodeName, "commContext dim0 = %ld", commContextDim0);
    OP_TILING_CHECK(commContextDim0 <= 0,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "commContext",
                                              (std::string("dim0=") + std::to_string(commContextDim0)).c_str(), "> 0"),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckIndicesDim(const gert::TilingContext* context, int64_t& numTokens)
{
    const char* nodeName = context->GetNodeName();
    // input dim check
    const gert::StorageShape* indicesShape = context->GetInputShape(IN_INDICES);
    OP_TILING_CHECK(indicesShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "indices"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        indicesShape->GetStorageShape().GetDimNum() != DIM_ONE,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            nodeName, "indices", (std::to_string(indicesShape->GetStorageShape().GetDimNum()) + "D").c_str(),
            "The shape dim of indices must be 1D."),
        return ge::GRAPH_FAILED);
    numTokens = indicesShape->GetStorageShape().GetDim(0);
    OP_TILING_CHECK(
        numTokens < 0 || numTokens > UINT32_MAX,
        OP_LOGE_FOR_INVALID_VALUE(nodeName, "indices", (std::string("dim0=") + std::to_string(numTokens)).c_str(),
                                  "[0, UINT32_MAX]"),
        return ge::GRAPH_FAILED);
    OP_LOGD(nodeName, "indices dim0 (numTokens) = %ld", numTokens);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckFetchedDim(const gert::TilingContext* context, int64_t numTokens)
{
    const char* nodeName = context->GetNodeName();
    // output dim check
    const gert::StorageShape* fetchedShape = context->GetOutputShape(OUT_FETCHED);
    OP_TILING_CHECK(fetchedShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "fetched"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        fetchedShape->GetStorageShape().GetDimNum() != DIM_TWO,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            nodeName, "fetched", (std::to_string(fetchedShape->GetStorageShape().GetDimNum()) + "D").c_str(),
            "The shape dim of fetched must be 2D."),
        return ge::GRAPH_FAILED);
    const int64_t fetchedDim0 = fetchedShape->GetStorageShape().GetDim(0);
    const int64_t fetchedDim1 = fetchedShape->GetStorageShape().GetDim(1);
    OP_LOGD(nodeName, "fetched dim0 = %ld", fetchedDim0);
    OP_LOGD(nodeName, "fetched dim1 = %ld", fetchedDim1);
    OP_TILING_CHECK(fetchedDim0 != numTokens,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        nodeName, "fetched", (std::string("dim0=") + std::to_string(fetchedDim0)).c_str(),
                        (std::string("dim0 must equal numTokens=") + std::to_string(numTokens)).c_str()),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckLocalStorageAddrDim(const gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();
    const gert::StorageShape* localStorageAddrShape = context->GetInputShape(IN_LOCAL_STORAGE_ADDR);
    if (localStorageAddrShape != nullptr) {
        OP_TILING_CHECK(localStorageAddrShape->GetStorageShape().GetDimNum() != DIM_ONE,
                        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                            nodeName, "localStorageAddr",
                            (std::to_string(localStorageAddrShape->GetStorageShape().GetDimNum()) + "D").c_str(),
                            "The shape dim of localStorageAddr must be 1D."),
                        return ge::GRAPH_FAILED);
        OP_TILING_CHECK(
            localStorageAddrShape->GetStorageShape().GetDim(0) != 1,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                nodeName, "localStorageAddr",
                (std::string("dim0=") + std::to_string(localStorageAddrShape->GetStorageShape().GetDim(0))).c_str(),
                "dim0 must be 1."),
            return ge::GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckTensorDim(const gert::TilingContext* context, int64_t& numTokens)
{
    const char* nodeName = context->GetNodeName();
    [[maybe_unused]] int64_t totalRecv = 0;

    OP_TILING_CHECK(CheckCommContextDim(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckCommContextDim failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckIndicesDim(context, numTokens) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckIndicesDim failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckFetchedDim(context, numTokens) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckFetchedDim failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckLocalStorageAddrDim(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckLocalStorageAddrDim failed."), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckTensorFormat(const gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();

    auto commContextDesc = context->GetInputDesc(IN_COMM_CONTEXT);
    OP_CHECK_NULL_WITH_CONTEXT(context, commContextDesc);
    ge::Format commContextFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(commContextDesc->GetStorageFormat()));
    OP_TILING_CHECK(
        commContextFormat != ge::FORMAT_ND,
        OP_LOGE_FOR_INVALID_FORMAT(nodeName, "commContext", Ops::Base::ToString(commContextFormat).c_str(), "ND"),
        return ge::GRAPH_FAILED);

    auto indicesDesc = context->GetInputDesc(IN_INDICES);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesDesc);
    ge::Format indicesFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(indicesDesc->GetStorageFormat()));
    OP_TILING_CHECK(indicesFormat != ge::FORMAT_ND,
                    OP_LOGE_FOR_INVALID_FORMAT(nodeName, "indices", Ops::Base::ToString(indicesFormat).c_str(), "ND"),
                    return ge::GRAPH_FAILED);

    auto fetchedDesc = context->GetOutputDesc(OUT_FETCHED);
    OP_CHECK_NULL_WITH_CONTEXT(context, fetchedDesc);
    ge::Format fetchedFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(fetchedDesc->GetStorageFormat()));
    OP_TILING_CHECK(fetchedFormat != ge::FORMAT_ND,
                    OP_LOGE_FOR_INVALID_FORMAT(nodeName, "fetched", Ops::Base::ToString(fetchedFormat).c_str(), "ND"),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::TilingCheckEngramFetch(const gert::TilingContext* context, int64_t& numTokens)
{
    const char* nodeName = context->GetNodeName();

    OP_TILING_CHECK(CheckTensorPtrNullptr(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "params check nullptr failed."), return ge::GRAPH_FAILED);

    OP_TILING_CHECK(
        CheckTensorDataType(context) != ge::GRAPH_SUCCESS,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(nodeName, "input tensors and output tensors",
                                                 "The dtype of an input tensor or output tensor is invalid"),
        return ge::GRAPH_FAILED);

    OP_TILING_CHECK(
        CheckTensorDim(context, numTokens) != ge::GRAPH_SUCCESS,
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

ge::graphStatus EngramFetchTiling::CheckAttrPtrNullptr(const gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();
    auto attrs = context->GetAttrs();
    OP_TILING_CHECK(attrs == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "attrs"), return ge::GRAPH_FAILED);

    auto hiddenSizePtr = attrs->GetAttrPointer<int64_t>(ATTR_HIDDEN_SIZE);
    OP_TILING_CHECK(hiddenSizePtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "hidden_size"),
                    return ge::GRAPH_FAILED);

    auto numEntriesPerRankPtr = attrs->GetAttrPointer<int64_t>(ATTR_NUM_ENTRIES_PER_RANK);
    OP_TILING_CHECK(numEntriesPerRankPtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "num_entries_per_rank"),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckAttrParams(const gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    auto fetchedDesc = context->GetOutputDesc(OUT_FETCHED);
    const gert::StorageShape* fetchedShape = context->GetOutputShape(OUT_FETCHED);
    OP_CHECK_NULL_WITH_CONTEXT(context, fetchedDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, fetchedShape);

    auto hiddenSizePtr = attrs->GetAttrPointer<int64_t>(ATTR_HIDDEN_SIZE);
    OP_CHECK_NULL_WITH_CONTEXT(context, hiddenSizePtr);
    OP_TILING_CHECK(*hiddenSizePtr <= 0,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "hidden_size", std::to_string(*hiddenSizePtr).c_str(), "> 0"),
                    return ge::GRAPH_FAILED);
    OP_LOGD(nodeName, "hidden_size is %ld", *hiddenSizePtr);

    // fetched dim1 must equal hidden_size attr
    int64_t hiddenDim = *hiddenSizePtr;
    const int64_t fetchedDim1 = fetchedShape->GetStorageShape().GetDim(1);
    OP_TILING_CHECK(fetchedDim1 != hiddenDim,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        nodeName, "fetched", (std::string("dim1=") + std::to_string(fetchedDim1)).c_str(),
                        (std::string("dim1 must equal hidden_size attr(") + std::to_string(hiddenDim) + ").").c_str()),
                    return ge::GRAPH_FAILED);

    auto numEntriesPerRankPtr = attrs->GetAttrPointer<int64_t>(ATTR_NUM_ENTRIES_PER_RANK);
    OP_CHECK_NULL_WITH_CONTEXT(context, numEntriesPerRankPtr);
    OP_TILING_CHECK(*numEntriesPerRankPtr <= 0 || *numEntriesPerRankPtr > INT32_MAX,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "num_entries_per_rank",
                                              std::to_string(*numEntriesPerRankPtr).c_str(), "[1, INT32_MAX]"),
                    return ge::GRAPH_FAILED);
    OP_LOGD(nodeName, "num_entries_per_rank is %ld", *numEntriesPerRankPtr);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckTrainingAttrs(const gert::TilingContext* context, int64_t numTokens)
{
    const char* nodeName = context->GetNodeName();
    OP_TILING_CHECK(
        numTokens > INT32_MAX,
        OP_LOGE_FOR_INVALID_VALUE(nodeName, "num_tokens", std::to_string(numTokens).c_str(), "[0, INT32_MAX]"),
        return ge::GRAPH_FAILED);
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    auto numMaxTokensPerRankPtr = attrs->GetAttrPointer<int64_t>(ATTR_NUM_MAX_TOKENS_PER_RANK);
    OP_TILING_CHECK(numMaxTokensPerRankPtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "num_max_tokens_per_rank"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(*numMaxTokensPerRankPtr <= 0,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "num_max_tokens_per_rank",
                                              std::to_string(*numMaxTokensPerRankPtr).c_str(), "> 0"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        *numMaxTokensPerRankPtr < numTokens,
        OP_LOGE_FOR_INVALID_VALUE(nodeName, "num_max_tokens_per_rank", std::to_string(*numMaxTokensPerRankPtr).c_str(),
                                  (std::string(">= numTokens(") + std::to_string(numTokens) + ")").c_str()),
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

ge::graphStatus EngramFetchTiling::CheckPermOutDim(const gert::TilingContext* context, int64_t numTokens)
{
    const char* nodeName = context->GetNodeName();
    const gert::StorageShape* permOutShape = context->GetOutputShape(OUT_PERM);
    OP_TILING_CHECK(permOutShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "permOut"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        permOutShape->GetStorageShape().GetDimNum() != DIM_ONE,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            nodeName, "permOut", (std::to_string(permOutShape->GetStorageShape().GetDimNum()) + "D").c_str(),
            "The shape dim of permOut must be 1D."),
        return ge::GRAPH_FAILED);
    const int64_t words = permOutShape->GetStorageShape().GetDim(0);
    if (words != numTokens) {
        const auto* counts = context->GetOutputShape(OUT_RECV_COUNTS);
        const auto* entries = context->GetOutputShape(OUT_RECV_LOCAL_ENTRY);
        OP_CHECK_NULL_WITH_CONTEXT(context, counts);
        OP_CHECK_NULL_WITH_CONTEXT(context, entries);
        OP_TILING_CHECK(
            counts->GetStorageShape().GetDimNum() != DIM_ONE || entries->GetStorageShape().GetDimNum() != DIM_ONE,
            OP_LOGE_WITHOUT_REPORT(nodeName, "Invalid Engram run context dimensions."), return ge::GRAPH_FAILED);
        const int64_t ranks = counts->GetStorageShape().GetDim(0);
        const int64_t cap = entries->GetStorageShape().GetDim(0);
        OP_TILING_CHECK(numTokens < 0 || numTokens > INT32_MAX || ranks <= 0 || ranks > INT32_MAX || cap < 0 ||
                            cap > INT32_MAX || words < 0 ||
                            static_cast<uint64_t>(words) != Mc2Kernel::GetEngramRunLayout(numTokens, ranks, cap).words,
                        OP_LOGE_WITHOUT_REPORT(nodeName, "Expected perm[N] or the complete private run context."),
                        return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckSendCountsOutDim(const gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();
    const gert::StorageShape* sendCountsOutShape = context->GetOutputShape(OUT_SEND_COUNTS);
    OP_TILING_CHECK(sendCountsOutShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "sendCountsOut"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(sendCountsOutShape->GetStorageShape().GetDimNum() != DIM_ONE,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        nodeName, "sendCountsOut",
                        (std::to_string(sendCountsOutShape->GetStorageShape().GetDimNum()) + "D").c_str(),
                        "The shape dim of sendCountsOut must be 1D."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        sendCountsOutShape->GetStorageShape().GetDim(0) <= 0,
        OP_LOGE_FOR_INVALID_VALUE(
            nodeName, "sendCountsOut",
            (std::string("dim0=") + std::to_string(sendCountsOutShape->GetStorageShape().GetDim(0))).c_str(), "> 0"),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckRecvCountsOutDim(const gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();
    const gert::StorageShape* recvCountsOutShape = context->GetOutputShape(OUT_RECV_COUNTS);
    OP_TILING_CHECK(recvCountsOutShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "recvCountsOut"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(recvCountsOutShape->GetStorageShape().GetDimNum() != DIM_ONE,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        nodeName, "recvCountsOut",
                        (std::to_string(recvCountsOutShape->GetStorageShape().GetDimNum()) + "D").c_str(),
                        "The shape dim of recvCountsOut must be 1D."),
                    return ge::GRAPH_FAILED);
    const auto* sendCountsOutShape = context->GetOutputShape(OUT_SEND_COUNTS);
    OP_CHECK_NULL_WITH_CONTEXT(context, sendCountsOutShape);
    const int64_t ranks = recvCountsOutShape->GetStorageShape().GetDim(0);
    OP_TILING_CHECK(
        ranks <= 0,
        OP_LOGE_FOR_INVALID_SHAPESIZE(nodeName, "recvCountsOut", ("dim0=" + std::to_string(ranks)).c_str(), "> 0"),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(ranks > Mc2Kernel::MAX_QP_SIZE,
                    OP_LOGE_FOR_INVALID_SHAPESIZE(nodeName, "recvCountsOut", ("dim0=" + std::to_string(ranks)).c_str(),
                                                  ("<= " + std::to_string(Mc2Kernel::MAX_QP_SIZE)).c_str()),
                    return ge::GRAPH_FAILED);

    const int64_t sendDim0 = sendCountsOutShape->GetStorageShape().GetDim(0);
    const int64_t expectedSendDim0 = ranks * SEND_COUNTS_ALIGN_FACTOR;
    OP_TILING_CHECK(
        sendDim0 != expectedSendDim0,
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            nodeName, "sendCountsOut and recvCountsOut",
            ("[" + std::to_string(sendDim0) + "] and [" + std::to_string(ranks) + "]").c_str(),
            ("sendCountsOut.dim0 must equal recvCountsOut.dim0 * " + std::to_string(SEND_COUNTS_ALIGN_FACTOR) +
             " (expected " + std::to_string(expectedSendDim0) + ")")
                .c_str()),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckRecvLocalEntryOutDim(const gert::TilingContext* context, int64_t& totalRecv)
{
    const char* nodeName = context->GetNodeName();

    const gert::StorageShape* recvLocalEntryShape = context->GetOutputShape(OUT_RECV_LOCAL_ENTRY);
    OP_TILING_CHECK(recvLocalEntryShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "recvLocalEntryOut"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(recvLocalEntryShape->GetStorageShape().GetDimNum() != DIM_ONE,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        nodeName, "recvLocalEntryOut",
                        (std::to_string(recvLocalEntryShape->GetStorageShape().GetDimNum()) + "D").c_str(),
                        "The shape dim of recvLocalEntryOut must be 1D."),
                    return ge::GRAPH_FAILED);
    totalRecv = recvLocalEntryShape->GetStorageShape().GetDim(0);
    OP_TILING_CHECK(
        totalRecv < 0 || totalRecv > INT32_MAX,
        OP_LOGE_FOR_INVALID_VALUE(nodeName, "recvLocalEntryOut",
                                  (std::string("dim0=") + std::to_string(totalRecv)).c_str(), "[0, INT32_MAX]"),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckNumRecvOutDim(const gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();
    const gert::StorageShape* numRecvOutShape = context->GetOutputShape(OUT_NUM_RECV);
    OP_TILING_CHECK(numRecvOutShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "numRecvOut"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        numRecvOutShape->GetStorageShape().GetDimNum() != DIM_ONE,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            nodeName, "numRecvOut", (std::to_string(numRecvOutShape->GetStorageShape().GetDimNum()) + "D").c_str(),
            "The shape dim of numRecvOut must be 1D."),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(numRecvOutShape->GetStorageShape().GetDim(0) != 1,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        nodeName, "numRecvOut",
                        (std::string("dim0=") + std::to_string(numRecvOutShape->GetStorageShape().GetDim(0))).c_str(),
                        "dim0 must be 1."),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckTrainingParams(const gert::TilingContext* context, int64_t numTokens)
{
    const char* nodeName = context->GetNodeName();
    [[maybe_unused]] int64_t totalRecv = 0;

    OP_TILING_CHECK(CheckTrainingAttrs(context, numTokens) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckTrainingAttrs failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckPermOutDim(context, numTokens) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckPermOutDim failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckSendCountsOutDim(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckSendCountsOutDim failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRecvCountsOutDim(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckRecvCountsOutDim failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRecvLocalEntryOutDim(context, totalRecv) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckRecvLocalEntryOutDim failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckNumRecvOutDim(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckNumRecvOutDim failed."), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckAttrs(const gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();

    OP_TILING_CHECK(CheckAttrPtrNullptr(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "attr params check nullptr failed."), return ge::GRAPH_FAILED);

    OP_TILING_CHECK(CheckAttrParams(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check attr params failed."), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

bool EngramFetchTiling::IsSfValueDtype(ge::DataType dtype)
{
    return dtype == ge::DT_FLOAT || dtype == ge::DT_FLOAT8_E8M0;
}

ge::graphStatus EngramFetchTiling::CheckFetchedSf(const char* nodeName, const gert::CompileTimeTensorDesc* desc,
                                                  const gert::StorageShape* shape, int64_t numTokens, int64_t& dim1)
{
    const auto& storageShape = shape->GetStorageShape();
    OP_TILING_CHECK(storageShape.GetDimNum() != DIM_TWO,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        nodeName, "fetchedSf", (std::to_string(storageShape.GetDimNum()) + "D").c_str(),
                        "The shape dim of fetchedSf must be 2D when SF is provided."),
                    return ge::GRAPH_FAILED);
    int64_t fetchedSfDim0 = storageShape.GetDim(0);
    dim1 = storageShape.GetDim(1);
    OP_TILING_CHECK(dim1 <= 0 || !IsSfValueDtype(desc->GetDataType()),
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                        nodeName, "fetchedSf",
                        "dim1 must be positive and the dtype must be DT_FLOAT or DT_FLOAT8_E8M0 when fetchedSf is 2D"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(fetchedSfDim0 != numTokens,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        nodeName, "fetchedSf", (std::string("dim0=") + std::to_string(fetchedSfDim0)).c_str(),
                        (std::string("dim0 must equal numTokens=") + std::to_string(numTokens)).c_str()),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckTrainingSfTable(const char* nodeName, const gert::CompileTimeTensorDesc* desc,
                                                        const gert::StorageShape* shape)
{
    OP_TILING_CHECK(
        desc == nullptr || shape == nullptr || shape->GetStorageShape().GetDimNum() != DIM_ONE ||
            shape->GetStorageShape().GetDim(0) != 1 || desc->GetDataType() != ge::DT_INT64,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            nodeName, "sfTable",
            "In training mode, sfTable must be a 1-element DT_INT64 device-address tensor when fetchedSf is provided"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckInferenceSfTable(const char* nodeName, const gert::CompileTimeTensorDesc* desc,
                                                         const gert::StorageShape* shape, int64_t fetchedSfDim1,
                                                         ge::DataType fetchedSfDtype, int64_t numEntriesPerRank)
{
    OP_TILING_CHECK(desc == nullptr || shape == nullptr || shape->GetStorageShape().GetDimNum() != DIM_TWO,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        nodeName, "sfTable",
                        (std::to_string(shape == nullptr ? 0 : shape->GetStorageShape().GetDimNum()) + "D").c_str(),
                        "The shape dim of inference sfTable must be 2D when fetchedSf is provided."),
                    return ge::GRAPH_FAILED);

    int64_t sfTableDim0 = shape->GetStorageShape().GetDim(0);
    int64_t sfTableDim1 = shape->GetStorageShape().GetDim(1);
    // kernel 按 commContext 中的 rank 数校验 SF 表是否覆盖全部词表
    OP_TILING_CHECK(numEntriesPerRank <= 0 || sfTableDim0 <= 0 || sfTableDim0 % numEntriesPerRank != 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        nodeName, "sfTable", (std::string("dim0=") + std::to_string(sfTableDim0)).c_str(),
                        (std::string("dim0 must be a positive multiple of num_entries_per_rank=") +
                         std::to_string(numEntriesPerRank))
                            .c_str()),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(sfTableDim1 != fetchedSfDim1,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        nodeName, "sfTable", (std::string("dim1=") + std::to_string(sfTableDim1)).c_str(),
                        (std::string("dim1 must equal fetchedSf dim1=") + std::to_string(fetchedSfDim1)).c_str()),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(!IsSfValueDtype(desc->GetDataType()) || desc->GetDataType() != fetchedSfDtype,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        nodeName, "sfTable", Ops::Base::ToString(desc->GetDataType()).c_str(),
                        "The dtype of inference sfTable must match fetchedSf and be DT_FLOAT or DT_FLOAT8_E8M0."),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckSfTensors(const gert::TilingContext* context, bool isTraining,
                                                  int64_t numTokens, int64_t numEntriesPerRank)
{
    const char* nodeName = context->GetNodeName();
    auto sfTableDesc = context->GetInputDesc(IN_SF_TABLE);
    auto sfTableShape = context->GetInputShape(IN_SF_TABLE);
    auto fetchedSfDesc = context->GetOutputDesc(OUT_FETCHED_SF);
    auto fetchedSfShape = context->GetOutputShape(OUT_FETCHED_SF);

    const bool hasSfTable = !IsEmptySfPlaceholder(sfTableDesc, sfTableShape);
    const bool hasFetchedSf = !IsEmptySfPlaceholder(fetchedSfDesc, fetchedSfShape);
    OP_TILING_CHECK(hasSfTable != hasFetchedSf,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(nodeName, "sfTable and fetchedSf",
                                                             "sfTable and fetchedSf must be provided together"),
                    return ge::GRAPH_FAILED);
    if (!hasFetchedSf) {
        return ge::GRAPH_SUCCESS;
    }

    int64_t fetchedSfDim1 = 0;
    OP_TILING_CHECK(
        CheckFetchedSf(nodeName, fetchedSfDesc, fetchedSfShape, numTokens, fetchedSfDim1) != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(nodeName, "check fetchedSf failed."), return ge::GRAPH_FAILED);
    if (isTraining) {
        OP_TILING_CHECK(CheckTrainingSfTable(nodeName, sfTableDesc, sfTableShape) != ge::GRAPH_SUCCESS,
                        OP_LOGE_WITHOUT_REPORT(nodeName, "check training sfTable failed."), return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    }
    OP_TILING_CHECK(
        CheckInferenceSfTable(nodeName, sfTableDesc, sfTableShape, fetchedSfDim1, fetchedSfDesc->GetDataType(),
                              numEntriesPerRank) != ge::GRAPH_SUCCESS,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(nodeName, "sfTable", "The shape or dtype of sfTable is invalid"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckEngramFetchTensorsAndAttrs(const gert::TilingContext* context, bool isTraining,
                                                                   int64_t& numTokens)
{
    const char* nodeName = context->GetNodeName();

    // 1. tensor check (ptr + dtype + shape + format)
    OP_TILING_CHECK(TilingCheckEngramFetch(context, numTokens) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check input/output failed."), return ge::GRAPH_FAILED);

    // 2. attr check
    OP_TILING_CHECK(CheckAttrs(context) != ge::GRAPH_SUCCESS, OP_LOGE_WITHOUT_REPORT(nodeName, "check attrs failed."),
                    return ge::GRAPH_FAILED);

    // 2.1 SF tensor contract check
    auto attrs = context->GetAttrs();
    auto numEntriesPerRankPtr = attrs->GetAttrPointer<int64_t>(ATTR_NUM_ENTRIES_PER_RANK);
    OP_TILING_CHECK(numEntriesPerRankPtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "num_entries_per_rank"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckSfTensors(context, isTraining, numTokens, *numEntriesPerRankPtr) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check sf tensors failed."), return ge::GRAPH_FAILED);

    // 2.2 training params check
    if (isTraining) {
        OP_TILING_CHECK(CheckTrainingParams(context, numTokens) != ge::GRAPH_SUCCESS,
                        OP_LOGE_WITHOUT_REPORT(nodeName, "check training params failed."), return ge::GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}
} // namespace Mc2Tiling
