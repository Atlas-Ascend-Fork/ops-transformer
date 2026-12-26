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
 * \file engram_fetch_rail_tiling.cpp
 * \brief EngramFetch 分轨模式 tiling 入口与校验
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

ge::graphStatus EngramFetchTiling::CheckRailCommDtype(const gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();

    auto commDesc = context->GetInputDesc(IN_COMM_CONTEXT);
    OP_TILING_CHECK(commDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "commContext"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(commDesc->GetDataType() != ge::DT_INT32,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(nodeName, "commContext",
                                                          Ops::Base::ToString(commDesc->GetDataType()).c_str(),
                                                          "The dtype must be DT_INT32."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(static_cast<ge::Format>(ge::GetPrimaryFormat(commDesc->GetStorageFormat())) != ge::FORMAT_ND,
                    OP_LOGE_FOR_INVALID_FORMAT(
                        nodeName, "commContext",
                        Ops::Base::ToString(static_cast<ge::Format>(commDesc->GetStorageFormat())).c_str(), "ND"),
                    return ge::GRAPH_FAILED);
    // 校验 commContext 长度为 CTX_RAIL_ELEMS（rail 布局：4 个头部 int32 + 两张 node 表）；分发入口已校验，此处重复检查
    const gert::StorageShape* commShape = context->GetInputShape(IN_COMM_CONTEXT);
    OP_TILING_CHECK(commShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "commContext"), return ge::GRAPH_FAILED);
    int64_t ctxElems = commShape->GetStorageShape().GetDim(0);
    OP_TILING_CHECK(ctxElems != Mc2Kernel::CTX_RAIL_ELEMS,
                    OP_LOGE_FOR_INVALID_VALUE(
                        nodeName, "commContext", (std::string("dim0=") + std::to_string(ctxElems)).c_str(),
                        (std::string("== ") + std::to_string(Mc2Kernel::CTX_RAIL_ELEMS) + " (flat rail ctx)").c_str()),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckRailIndicesDtype(const gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();

    auto indicesDesc = context->GetInputDesc(IN_INDICES);
    OP_TILING_CHECK(indicesDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "indices"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(indicesDesc->GetDataType() != ge::DT_INT32,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(nodeName, "indices",
                                                          Ops::Base::ToString(indicesDesc->GetDataType()).c_str(),
                                                          "The dtype must be DT_INT32."),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckRailLocalStorageDtype(const gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();

    auto storageDesc = context->GetInputDesc(IN_LOCAL_STORAGE_ADDR);
    OP_TILING_CHECK(storageDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "localStorageAddr"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(storageDesc->GetDataType() != ge::DT_INT64,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        nodeName, "localStorageAddr", Ops::Base::ToString(storageDesc->GetDataType()).c_str(),
                        "The dtype must be DT_INT64 (1-element device-address tensor)."),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckRailFetchedDtype(const gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();

    auto fetchedDesc = context->GetOutputDesc(OUT_FETCHED);
    OP_TILING_CHECK(fetchedDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "fetched"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(!IsContains(FETCH_DTYPE_LIST, fetchedDesc->GetDataType()),
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        nodeName, "fetched", Ops::Base::ToString(fetchedDesc->GetDataType()).c_str(),
                        "The dtype of fetched must be BF16/FP16/FLOAT/FLOAT8_E4M3FN/FLOAT8_E5M2."),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckRailInt32OutputDtype(const gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();

    const char* int32Outputs[] = {"perm", "sendCountsOut", "recvCountsOut", "recvLocalEntryOut", "numRecvOut"};
    const uint32_t int32Idx[] = {OUT_PERM, OUT_SEND_COUNTS, OUT_RECV_COUNTS, OUT_RECV_LOCAL_ENTRY, OUT_NUM_RECV};
    for (size_t i = 0; i < sizeof(int32Idx) / sizeof(int32Idx[0]); i++) {
        auto desc = context->GetOutputDesc(int32Idx[i]);
        OP_TILING_CHECK(desc == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, int32Outputs[i]),
                        return ge::GRAPH_FAILED);
        OP_TILING_CHECK(desc->GetDataType() != ge::DT_INT32,
                        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(nodeName, int32Outputs[i],
                                                              Ops::Base::ToString(desc->GetDataType()).c_str(),
                                                              "The dtype must be DT_INT32."),
                        return ge::GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckRailTensorDataType(const gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();

    OP_TILING_CHECK(CheckRailCommDtype(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckRailCommDtype failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRailIndicesDtype(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckRailIndicesDtype failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRailLocalStorageDtype(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckRailLocalStorageDtype failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRailFetchedDtype(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckRailFetchedDtype failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRailInt32OutputDtype(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckRailInt32OutputDtype failed."), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckRailIndicesDim(const gert::TilingContext* context, int64_t& numTokens)
{
    const char* nodeName = context->GetNodeName();

    const gert::StorageShape* indicesShape = context->GetInputShape(IN_INDICES);
    OP_TILING_CHECK(indicesShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "indices"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        indicesShape->GetStorageShape().GetDimNum() != DIM_ONE,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            nodeName, "indices", (std::to_string(indicesShape->GetStorageShape().GetDimNum()) + "D").c_str(),
            "The shape dim of indices must be 1D."),
        return ge::GRAPH_FAILED);
    numTokens = indicesShape->GetStorageShape().GetDim(0);
    OP_TILING_CHECK(numTokens < 0,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "indices",
                                              (std::string("dim0=") + std::to_string(numTokens)).c_str(), ">= 0"),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckRailFetchedDim(const gert::TilingContext* context, int64_t numTokens,
                                                       int64_t& hiddenDim)
{
    const char* nodeName = context->GetNodeName();

    const gert::StorageShape* fetchedShape = context->GetOutputShape(OUT_FETCHED);
    OP_TILING_CHECK(fetchedShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "fetched"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(fetchedShape->GetStorageShape().GetDimNum() != DIM_TWO ||
                        fetchedShape->GetStorageShape().GetDim(0) != numTokens,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        nodeName, "fetched",
                        (std::to_string(fetchedShape->GetStorageShape().GetDim(0)) + "x" +
                         std::to_string(fetchedShape->GetStorageShape().GetDim(1)))
                            .c_str(),
                        (std::string("dim0 must equal indices dim0=") + std::to_string(numTokens)).c_str()),
                    return ge::GRAPH_FAILED);
    hiddenDim = fetchedShape->GetStorageShape().GetDim(1);
    OP_TILING_CHECK(hiddenDim <= 0,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "fetched",
                                              (std::string("dim1=") + std::to_string(hiddenDim)).c_str(), "> 0"),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckRailPermOutDim(const gert::TilingContext* context, int64_t numTokens)
{
    const char* nodeName = context->GetNodeName();

    const gert::StorageShape* permShape = context->GetOutputShape(OUT_PERM);
    OP_TILING_CHECK(permShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "permOut"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        permShape->GetStorageShape().GetDimNum() != DIM_ONE || permShape->GetStorageShape().GetDim(0) != numTokens,
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            nodeName, "permOut",
            (std::string("dim0=") + std::to_string(permShape->GetStorageShape().GetDim(0))).c_str(),
            (std::string("dim0 must equal indices dim0=") + std::to_string(numTokens)).c_str()),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckRailWorldFromSendCounts(const gert::TilingContext* context, uint32_t& worldSize,
                                                                int64_t& world)
{
    const char* nodeName = context->GetNodeName();

    const gert::StorageShape* sendCountsShape = context->GetOutputShape(OUT_SEND_COUNTS);
    OP_TILING_CHECK(sendCountsShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "sendCountsOut"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        sendCountsShape->GetStorageShape().GetDimNum() != DIM_ONE,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            nodeName, "sendCountsOut", (std::to_string(sendCountsShape->GetStorageShape().GetDimNum()) + "D").c_str(),
            "The shape dim of sendCountsOut must be 1D."),
        return ge::GRAPH_FAILED);
    int64_t sendCountsDim0 = sendCountsShape->GetStorageShape().GetDim(0);
    OP_TILING_CHECK(
        sendCountsDim0 <= 0 || sendCountsDim0 % SEND_COUNTS_ALIGN_FACTOR != 0,
        OP_LOGE_FOR_INVALID_VALUE(
            nodeName, "sendCountsOut.dim0", std::to_string(sendCountsDim0).c_str(),
            (std::string("must be positive multiple of ") + std::to_string(SEND_COUNTS_ALIGN_FACTOR)).c_str()),
        return ge::GRAPH_FAILED);
    world = sendCountsDim0 / SEND_COUNTS_ALIGN_FACTOR;
    OP_TILING_CHECK(world <= 0,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "world", std::to_string(world).c_str(),
                                              (std::string("must be positive (send_counts_out.dim0/") +
                                               std::to_string(SEND_COUNTS_ALIGN_FACTOR) + ")")
                                                  .c_str()),
                    return ge::GRAPH_FAILED);
    worldSize = static_cast<uint32_t>(world);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckRailRecvCountsDim(const gert::TilingContext* context, int64_t world)
{
    const char* nodeName = context->GetNodeName();

    const gert::StorageShape* recvCountsShape = context->GetOutputShape(OUT_RECV_COUNTS);
    OP_TILING_CHECK(recvCountsShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "recvCountsOut"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(recvCountsShape->GetStorageShape().GetDimNum() != DIM_ONE ||
                        recvCountsShape->GetStorageShape().GetDim(0) != world,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        nodeName, "recvCountsOut",
                        (std::string("dim0=") + std::to_string(recvCountsShape->GetStorageShape().GetDim(0))).c_str(),
                        (std::string("dim0 must equal world=") + std::to_string(world)).c_str()),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckRailNumRecvDim(const gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();

    const gert::StorageShape* numRecvShape = context->GetOutputShape(OUT_NUM_RECV);
    OP_TILING_CHECK(numRecvShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "numRecvOut"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        numRecvShape->GetStorageShape().GetDimNum() != DIM_ONE || numRecvShape->GetStorageShape().GetDim(0) != 1,
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            nodeName, "numRecvOut",
            (std::string("dim0=") + std::to_string(numRecvShape->GetStorageShape().GetDim(0))).c_str(),
            "dim0 must be 1."),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckRailSfPairDim(const gert::TilingContext* context, int64_t numTokens,
                                                      int64_t& numSfPacks)
{
    const char* nodeName = context->GetNodeName();

    auto fetchedSfDesc = context->GetOutputDesc(OUT_FETCHED_SF);
    auto fetchedSfShape = context->GetOutputShape(OUT_FETCHED_SF);
    auto sfTableDesc = context->GetInputDesc(IN_SF_TABLE);
    auto sfTableShape = context->GetInputShape(IN_SF_TABLE);
    const bool hasFetchedSf = !IsEmptySfPlaceholder(fetchedSfDesc, fetchedSfShape);
    const bool hasSfTable = !IsEmptySfPlaceholder(sfTableDesc, sfTableShape);
    OP_TILING_CHECK(
        hasFetchedSf != hasSfTable,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(nodeName, "sfTable",
                                              (std::string("sfTable=") + std::to_string(static_cast<int>(hasSfTable)) +
                                               ", fetchedSf=" + std::to_string(static_cast<int>(hasFetchedSf)))
                                                  .c_str(),
                                              "sfTable and fetchedSf must be provided together"),
        return ge::GRAPH_FAILED);
    if (hasFetchedSf) {
        const auto& sfShape = fetchedSfShape->GetStorageShape();
        OP_TILING_CHECK(
            sfShape.GetDimNum() != DIM_TWO || sfShape.GetDim(0) != numTokens || sfShape.GetDim(1) <= 0,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                nodeName, "fetchedSf",
                (std::to_string(sfShape.GetDim(0)) + "x" + std::to_string(sfShape.GetDim(1))).c_str(),
                (std::string("must be (numTokens=") + std::to_string(numTokens) + ", positive sfPacks)").c_str()),
            return ge::GRAPH_FAILED);
        numSfPacks = sfShape.GetDim(1);
        OP_TILING_CHECK(sfTableDesc->GetDataType() != ge::DT_INT64 ||
                            sfTableShape->GetStorageShape().GetDimNum() != DIM_ONE ||
                            sfTableShape->GetStorageShape().GetDim(0) != 1,
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                            nodeName, "sfTable",
                            (std::string(Ops::Base::ToString(sfTableDesc->GetDataType())) + " " +
                             std::to_string(sfTableShape->GetStorageShape().GetDim(0)) + "-element")
                                .c_str(),
                            "must be a 1-element DT_INT64 device-address tensor when fetchedSf is provided"),
                        return ge::GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckRailTensorDim(const gert::TilingContext* context, int64_t& numTokens,
                                                      uint32_t& worldSize, int64_t& totalRecv, int64_t& hiddenDim,
                                                      int64_t& numSfPacks)
{
    const char* nodeName = context->GetNodeName();
    numSfPacks = 0;
    int64_t world = 0;

    OP_TILING_CHECK(CheckRailIndicesDim(context, numTokens) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckRailIndicesDim failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRailFetchedDim(context, numTokens, hiddenDim) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckRailFetchedDim failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRailPermOutDim(context, numTokens) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckRailPermOutDim failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRailWorldFromSendCounts(context, worldSize, world) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckRailWorldFromSendCounts failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRailRecvCountsDim(context, world) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckRailRecvCountsDim failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRecvLocalEntryOutDim(context, totalRecv) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckRecvLocalEntryOutDim failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRailNumRecvDim(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckRailNumRecvDim failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRailSfPairDim(context, numTokens, numSfPacks) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckRailSfPairDim failed."), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckRailBasicAttrs(const gert::TilingContext* context)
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

    auto withGradPtr = attrs->GetAttrPointer<int64_t>(ATTR_WITH_GRAD);
    OP_TILING_CHECK(withGradPtr == nullptr || *withGradPtr == 0,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "with_grad", "0 (or missing)", "1 (training path)"),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckRailRanksPerSupernode(const gert::TilingContext* context,
                                                              int64_t& ranksPerSupernode)
{
    const char* nodeName = context->GetNodeName();
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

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

ge::graphStatus EngramFetchTiling::CheckRailWorldTopology(const gert::TilingContext* context, int64_t ranksPerSupernode,
                                                          RailTopology& topoAttr)
{
    const char* nodeName = context->GetNodeName();

    uint32_t worldFromShape = 0U;
    {
        const gert::StorageShape* sendCountsShape = context->GetOutputShape(OUT_SEND_COUNTS);
        OP_TILING_CHECK(sendCountsShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "sendCountsOut"),
                        return ge::GRAPH_FAILED);
        worldFromShape = static_cast<uint32_t>(sendCountsShape->GetStorageShape().GetDim(0) / SEND_COUNTS_ALIGN_FACTOR);
    }
    OP_TILING_CHECK(static_cast<int64_t>(worldFromShape) % ranksPerSupernode != 0,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        nodeName, "ranks_per_supernode", std::to_string(ranksPerSupernode).c_str(),
                        (std::string("world=") + std::to_string(worldFromShape) +
                         " is not a multiple of ranks_per_supernode (sensed topology inconsistent with "
                         "send_counts_out.dim0/" +
                         std::to_string(SEND_COUNTS_ALIGN_FACTOR) + ")")
                            .c_str()),
                    return ge::GRAPH_FAILED);
    // commContext 的 node 表轨道段容量为 MAX_SN_DOMAIN，超节点数 world/ranksPerSupernode 不能超过该值
    OP_TILING_CHECK(
        static_cast<int64_t>(worldFromShape) / ranksPerSupernode > static_cast<int64_t>(Mc2Kernel::MAX_SN_DOMAIN),
        OP_LOGE_FOR_INVALID_VALUE(nodeName, "supernode_count",
                                  std::to_string(static_cast<int64_t>(worldFromShape) / ranksPerSupernode).c_str(),
                                  (std::string("(0, ") + std::to_string(Mc2Kernel::MAX_SN_DOMAIN) +
                                   "] (rail ctx node table rail-segment limit)")
                                      .c_str()),
        return ge::GRAPH_FAILED);
    // 要求 world >= ranksPerSupernode：world == ranksPerSupernode 时是单超节点，全部直连，不走分轨模板
    // world < ranksPerSupernode 说明 attr 与 shape 不一致
    OP_TILING_CHECK(
        static_cast<int64_t>(worldFromShape) < ranksPerSupernode,
        OP_LOGE_FOR_INVALID_VALUE(nodeName, "world", std::to_string(worldFromShape).c_str(),
                                  (std::string(">= ranks_per_supernode (") + std::to_string(ranksPerSupernode) +
                                   "; rail-aligned handles cross-sn, smaller world means attrs/shape mismatch)")
                                      .c_str()),
        return ge::GRAPH_FAILED);
    topoAttr = DeriveRailTopology(static_cast<uint32_t>(ranksPerSupernode), worldFromShape);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::CheckRailAttrs(const gert::TilingContext* context, RailTopology& topoAttr)
{
    const char* nodeName = context->GetNodeName();
    int64_t ranksPerSupernode = 0;

    OP_TILING_CHECK(CheckRailBasicAttrs(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckRailBasicAttrs failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRailRanksPerSupernode(context, ranksPerSupernode) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckRailRanksPerSupernode failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRailWorldTopology(context, ranksPerSupernode, topoAttr) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckRailWorldTopology failed."), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchTiling::SetRailPlatformInfo(gert::TilingContext* context, EngramFetchTilingData& tilingData)
{
    const char* nodeName = context->GetNodeName();

    auto platformInfo = context->GetPlatformInfo();
    OPS_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    // 分轨模式需要 S/F/O 三组核同时工作，vector 核数至少为 MIN_AIV_NUM
    OP_TILING_CHECK(
        aivNum < MIN_AIV_NUM,
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{
                nodeName,
                CreateErrorMsg("rail requires at least %u AIV cores, got aivNum=%u", MIN_AIV_NUM, aivNum).data()})),
        return ge::GRAPH_FAILED);
    uint32_t numBlocks = ascendcPlatform.CalcTschNumBlocks(aivNum, 0, aivNum);
    context->SetBlockDim(numBlocks);
    tilingData.aivNum = aivNum;

    // 训练模式用 SortLib（SIMT）排序，需要预留 SIMT dcache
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

void EngramFetchTiling::SetRailAlignedTilingKey(gert::TilingContext* context)
{
    bool hasSf = false;
    auto fetchedSfDesc = context->GetOutputDesc(OUT_FETCHED_SF);
    auto fetchedSfShape = context->GetOutputShape(OUT_FETCHED_SF);
    hasSf = fetchedSfDesc != nullptr && fetchedSfShape != nullptr &&
            fetchedSfShape->GetStorageShape().GetDimNum() == DIM_TWO && fetchedSfShape->GetStorageShape().GetDim(1) > 0;
    const uint64_t tilingKey = GET_TPL_TILING_KEY(ENGRAM_FETCH_TRAIN_RAIL_MODE, hasSf);
    context->SetTilingKey(tilingKey);
}

ge::graphStatus EngramFetchTiling::SplitRailCoreCnt(EngramFetchTilingData& tilingData, const char* nodeName)
{
    // S/F/O 三组核数按 aivNum 档位查表确定，O 组取剩余核数；aivNum 低于最低档位时按 1:2:2 分配
    constexpr uint32_t aivTierHi = 72U;
    constexpr uint32_t aivTierMid = 64U;
    constexpr uint32_t aivTierLow = 56U;
    constexpr uint32_t tierHiSend = 14U;
    constexpr uint32_t tierHiFwd = 29U;
    constexpr uint32_t tierMidSend = 12U;
    constexpr uint32_t tierMidFwd = 26U;
    constexpr uint32_t tierLowSend = 11U;
    constexpr uint32_t tierLowFwd = 22U;
    uint32_t aiv = tilingData.aivNum;
    uint32_t sendCores = 0;
    uint32_t fwdCores = 0;
    uint32_t ownerCores = 0;
    if (aiv >= aivTierHi) {
        sendCores = tierHiSend;
        fwdCores = tierHiFwd;
        ownerCores = aiv - tierHiSend - tierHiFwd;
    } else if (aiv >= aivTierMid) {
        sendCores = tierMidSend;
        fwdCores = tierMidFwd;
        ownerCores = aiv - tierMidSend - tierMidFwd;
    } else if (aiv >= aivTierLow) {
        sendCores = tierLowSend;
        fwdCores = tierLowFwd;
        ownerCores = aiv - tierLowSend - tierLowFwd;
    } else {
        sendCores = (aiv / Mc2Kernel::CORE_PART_RATIO_DEN >= 1U) ? aiv / Mc2Kernel::CORE_PART_RATIO_DEN : 1U;
        fwdCores = (aiv >= Mc2Kernel::CORE_PART_RATIO_DEN) ?
                       Mc2Kernel::FWD_RATIO_NUM * aiv / Mc2Kernel::CORE_PART_RATIO_DEN :
                       1U;
        ownerCores = (aiv > sendCores + fwdCores) ? aiv - sendCores - fwdCores : 1U;
        if (sendCores + fwdCores + ownerCores != aiv) {
            fwdCores = aiv - sendCores - 1U;
            ownerCores = 1U;
        }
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

ge::graphStatus EngramFetchTiling::EngramFetchRailAlignedTilingFunc(gert::TilingContext* context)
{
    OP_TILING_CHECK(context == nullptr,
                    REPORT_PREDEFINED_ERR_MSG(
                        "EZ1008", (std::vector<const char*>{"opName", "reason"}),
                        (std::vector<const char*>{"engram_fetch_railaligned_tiling", "failed to get tiling context."})),
                    return ge::GRAPH_FAILED);
    const char* nodeName = context->GetNodeName();
    OP_TILING_CHECK(nodeName == nullptr, OP_LOGE_WITH_INVALID_INPUT("engram_fetch_railaligned_tiling", "nodeName"),
                    return ge::GRAPH_FAILED);

    EngramFetchTilingData* tilingData = context->GetTilingData<EngramFetchTilingData>();
    OP_TILING_CHECK(tilingData == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "tilingData"), return ge::GRAPH_FAILED);

    int64_t numTokens = 0;
    uint32_t worldSize = 0;
    int64_t totalRecv = 0;
    int64_t hiddenDim = 0;
    int64_t numSfPacks = 0;
    RailTopology topoAttr;
    OP_TILING_CHECK(CheckRailTensorDataType(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail check input/output dtype/format failed."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        CheckRailTensorDim(context, numTokens, worldSize, totalRecv, hiddenDim, numSfPacks) != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(nodeName, "rail check input/output shape failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRailAttrs(context, topoAttr) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail check attrs failed."), return ge::GRAPH_FAILED);

    OP_TILING_CHECK(SetRailPlatformInfo(context, *tilingData) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail set platform info failed."), return ge::GRAPH_FAILED);

    OP_TILING_CHECK(SplitRailCoreCnt(*tilingData, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "SplitRailCoreCnt failed."), return ge::GRAPH_FAILED);

    OP_TILING_CHECK(context->SetScheduleMode(1) != ge::GRAPH_SUCCESS,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{nodeName, "rail SetScheduleMode(1) failed"})),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(SetRailTilingData(context, *tilingData, topoAttr, numTokens, worldSize, totalRecv, hiddenDim,
                                      numSfPacks) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail set tiling data failed."), return ge::GRAPH_FAILED);

    SetRailAlignedTilingKey(context);

    OP_TILING_CHECK(SetRailWorkSpace(context, *tilingData) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail set workspace failed."), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}
} // namespace Mc2Tiling
