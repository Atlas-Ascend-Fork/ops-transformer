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
 * \file engram_fetch_grad_rail_tiling.cpp
 * \brief EngramFetchGrad 分轨模式 tiling 入口与校验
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

ge::graphStatus EngramFetchGradTiling::CheckRailInt32NdInput(const gert::TilingContext* context, const char* nodeName,
                                                             uint32_t idx, const char* name)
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

ge::graphStatus EngramFetchGradTiling::CheckRailInt32Inputs(const gert::TilingContext* context, const char* nodeName)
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

ge::graphStatus EngramFetchGradTiling::CheckRailGradDesc(const gert::TilingContext* context, const char* nodeName)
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

ge::graphStatus EngramFetchGradTiling::CheckRailGradUniqueDesc(const gert::TilingContext* context, const char* nodeName)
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

ge::graphStatus EngramFetchGradTiling::CheckRailInt32Outputs(const gert::TilingContext* context, const char* nodeName)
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

ge::graphStatus EngramFetchGradTiling::CheckRailTensorDataType(const gert::TilingContext* context)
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

ge::graphStatus EngramFetchGradTiling::CheckRailCommContextShape(const gert::TilingContext* context,
                                                                 const char* nodeName)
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
    // 校验 commContext 长度为 CTX_RAIL_ELEMS（rail 布局：4 个头部 int32 + 两张 node 表）；分发入口已校验，此处重复检查
    int64_t ctxElems = commContextShape->GetStorageShape().GetDim(0);
    OP_TILING_CHECK(ctxElems != Mc2Kernel::CTX_RAIL_ELEMS,
                    OP_LOGE_FOR_INVALID_VALUE(
                        nodeName, "commContext", (std::string("dim0=") + std::to_string(ctxElems)).c_str(),
                        (std::string("== ") + std::to_string(Mc2Kernel::CTX_RAIL_ELEMS) + " (flat rail ctx)").c_str()),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchGradTiling::CheckRailPermShape(const gert::TilingContext* context, const char* nodeName,
                                                          int64_t numTokens)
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

ge::graphStatus EngramFetchGradTiling::CheckRailSendCountsShape(const gert::TilingContext* context,
                                                                const char* nodeName, int64_t& world,
                                                                uint32_t& worldSize)
{
    // world = sendCounts.dim0 / 8，dim0 须为 8 的整数倍且大于 0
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

ge::graphStatus EngramFetchGradTiling::CheckRailRecvCountsShape(const gert::TilingContext* context,
                                                                const char* nodeName, int64_t world)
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

ge::graphStatus EngramFetchGradTiling::CheckRailRecvLocalEntryShape(const gert::TilingContext* context,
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
    OP_TILING_CHECK(totalRecv < 0,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "recvLocalEntry",
                                              (std::string("dim0=") + std::to_string(totalRecv)).c_str(), ">= 0"),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchGradTiling::CheckRailNumRecvShape(const gert::TilingContext* context, const char* nodeName)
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

ge::graphStatus EngramFetchGradTiling::CheckRailGradUniqueShape(const gert::TilingContext* context,
                                                                const char* nodeName, int64_t& gradUniqueRows)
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

ge::graphStatus EngramFetchGradTiling::CheckRailOutputShapes(const gert::TilingContext* context, const char* nodeName,
                                                             int64_t& uniqueLocalEntryRows)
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
    uniqueLocalEntryRows = uniqueLocalEntryShape->GetStorageShape().GetDim(0);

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

ge::graphStatus EngramFetchGradTiling::CheckRailTensorDim(const gert::TilingContext* context, int64_t& numTokens,
                                                          uint32_t& worldSize, int64_t& totalRecv, int64_t& hiddenDim,
                                                          int64_t& gradUniqueRows, int64_t& uniqueLocalEntryRows)
{
    const char* nodeName = context->GetNodeName();
    int64_t world = 0;

    OP_TILING_CHECK(CheckRailCommContextShape(context, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail check commContext shape failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckGradShape(context, nodeName, numTokens, hiddenDim) != ge::GRAPH_SUCCESS,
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
    OP_TILING_CHECK(CheckRailOutputShapes(context, nodeName, uniqueLocalEntryRows) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail check output shapes failed."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchGradTiling::CheckRailEntryAttrs(const gert::RuntimeAttrs* attrs, const char* nodeName)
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

ge::graphStatus EngramFetchGradTiling::GetRailRanksPerSupernode(const gert::RuntimeAttrs* attrs, const char* nodeName,
                                                                int64_t& ranksPerSupernode)
{
    // ranks_per_supernode attr（host 根据 HCCL 拓扑自动填入，非用户输入）：每个超节点的卡数
    // 分轨模式下超节点数 = world / ranksPerSupernode、轨道对端数 = world / ranksPerSupernode - 1，均由此推导。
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

ge::graphStatus EngramFetchGradTiling::CalcRailTopoAttr(const gert::TilingContext* context, const char* nodeName,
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
    // 分轨模式要求每个超节点至少 2 卡：owner 收件区对应同超节点的 peer，没有 peer 时 O 组无区可收集
    OP_TILING_CHECK(ranksPerSupernode < 2,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        nodeName, "ranks_per_supernode", std::to_string(ranksPerSupernode).c_str(),
                        "rail-aligned model requires ranks_per_supernode >= 2 (no intra-supernode owner area)"),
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
    topoAttr = DeriveRailTopology(static_cast<uint32_t>(ranksPerSupernode), worldFromShape);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus EngramFetchGradTiling::CheckRailAttrs(const gert::TilingContext* context, RailTopology& topoAttr)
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

ge::graphStatus EngramFetchGradTiling::EngramFetchGradRailAlignedTilingFunc(gert::TilingContext* context)
{
    OP_TILING_CHECK(context == nullptr,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{"engram_fetch_grad_railaligned_tiling",
                                                                        "failed to get tiling context."})),
                    return ge::GRAPH_FAILED);
    const char* nodeName = context->GetNodeName();
    OP_TILING_CHECK(nodeName == nullptr, OP_LOGE_WITH_INVALID_INPUT("engram_fetch_grad_railaligned_tiling", "nodeName"),
                    return ge::GRAPH_FAILED);

    EngramFetchGradTilingData* tilingData = context->GetTilingData<EngramFetchGradTilingData>();
    OP_TILING_CHECK(tilingData == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "tilingData"), return ge::GRAPH_FAILED);
    tilingData->dedupMode = 0U;

    int64_t numTokens = 0;
    uint32_t worldSize = 0;
    int64_t totalRecv = 0;
    int64_t hiddenDim = 0;
    int64_t gradUniqueRows = 0;
    int64_t uniqueLocalEntryRows = 0;
    RailTopology topoAttr;
    OP_TILING_CHECK(CheckRailTensorDataType(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail check input/output dtype/format failed."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRailTensorDim(context, numTokens, worldSize, totalRecv, hiddenDim, gradUniqueRows,
                                       uniqueLocalEntryRows) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail check input/output shape failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRailAttrs(context, topoAttr) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail check attrs failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(SetPlatformInfo(context, *tilingData, MIN_AIV_NUM) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail set platform info failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(context->SetScheduleMode(SCHEDULE_MODE_BATCH) != ge::GRAPH_SUCCESS,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{nodeName, "rail SetScheduleMode(1) failed"})),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(SetRailTilingData(context, *tilingData, topoAttr, numTokens, worldSize, totalRecv, hiddenDim,
                                      gradUniqueRows, uniqueLocalEntryRows) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail set tiling data failed."), return ge::GRAPH_FAILED);

    // 框架按分轨 tilingKey 选择对应的 kernel 模板
    context->SetTilingKey(GET_TPL_TILING_KEY(ENGRAM_FETCH_GRAD_RAIL_MODE));

    OP_TILING_CHECK(SetRailWorkSpace(context, *tilingData) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "rail set workspace failed."), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}
} // namespace Mc2Tiling
