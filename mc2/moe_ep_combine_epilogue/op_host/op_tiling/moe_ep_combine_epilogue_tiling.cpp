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
 * \file moe_ep_combine_epilogue_tiling.cpp
 * \brief Combine Epilogue tiling — computes Window offsets for recv+reduce phase.
 */

#include <cmath>
#include <cstdint>
#include <cstdio>

#include "mc2_log.h"
#include "graph/utils/type_utils.h"
#include "mc2_tiling_utils.h"
#include "../../../common/moe/op_host/moe_ep_metadata_layout.h"
#include "../../../common/moe/op_host/op_tiling/moe_ep_window_layout.h"
#include "../../../common/moe/utils/moe_ep_exception_dump.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "../../op_kernel/moe_ep_combine_epilogue_base.h"
#include "../../op_kernel/moe_ep_combine_epilogue_tiling.h"
#include "../../../common/moe/op_kernel/moe_shared_jetty_context.h"
#include "../../../common/moe/op_api/moe_ep_comm_alg.h"
#include "../../op_kernel/moe_ep_combine_epilogue_tiling_key.h"

using namespace AscendC;
using namespace ge;
using namespace Mc2Tiling;

namespace {

constexpr uint32_t CONTEXT_INDEX = 0U;
constexpr uint32_t X_INDEX = 1U;
constexpr uint32_t TOPK_IDX_INDEX = 2U;
constexpr uint32_t RECV_SRC_METADATA_INDEX = 3U;
constexpr uint32_t TOPK_WEIGHTS_INDEX = 4U;

constexpr uint32_t OUT_COMBINED_X_INDEX = 0U;
constexpr uint32_t OUT_COMBINED_TOPK_WEIGHTS_INDEX = 1U;

constexpr uint32_t ATTR_EP_WORLD_SIZE_INDEX = 0;
constexpr uint32_t ATTR_EP_RANK_ID_INDEX = 1;
constexpr uint32_t ATTR_NUM_EXPERTS_INDEX = 2;
constexpr uint32_t ATTR_NUM_MAX_TPR_INDEX = 3;
constexpr uint32_t ATTR_CCL_BUFFER_SIZE_INDEX = 4;
constexpr uint32_t ATTR_HAS_TOPK_WEIGHTS_INDEX = 5;
constexpr uint32_t ATTR_TOPO_TYPE_INDEX = 6;
constexpr uint32_t ATTR_RANK_NUM_PER_SERVER_INDEX = 7;
constexpr uint32_t ATTR_COMM_ALG_INDEX = 8;
constexpr uint32_t ATTR_ALLOW_MULTIPLE_REDUCTION_INDEX = 9;

constexpr uint32_t ONE_DIMS = 1U;
constexpr uint32_t TWO_DIMS = 2U;
constexpr int64_t MAX_EP_WORLD_SIZE = 1024;
constexpr int64_t MIN_EP_WORLD_SIZE = 2;
constexpr int64_t MAX_NUM_EXPERTS = 2048;
constexpr int64_t MIN_NUM_EXPERTS = 2;
constexpr uint32_t SYSTEM_NEED_WORKSPACE = 16U * 1024U * 1024U;
constexpr uint64_t MASK_ALIGN = 256UL;
constexpr int64_t H_MIN = 1;
constexpr int64_t H_MAX = 8192;
constexpr int64_t K_MAX = MoeEpPartialLayout::MAX_TOP_K;
constexpr uint32_t NETWORK_DIRECT = 0U;
constexpr uint32_t NETWORK_HYBRID = 1U;

static void PrintTilingDataInfo(const char* nodeName, const MoeEpCombineEpilogueInfo& info)
{
    OP_LOGD(nodeName, "epWorldSize=%u, epRankId=%u, numExperts=%u, numLocalExperts=%u", info.cfg.epWorldSize,
            info.cfg.epRankId, info.cfg.numExperts, info.cfg.numLocalExperts);
    OP_LOGD(nodeName, "numTokens=%u, hidden=%u, topK=%u, numMaxTokensPerRank=%u", info.cfg.numTokens, info.cfg.hidden,
            info.cfg.topK, info.cfg.numMaxTokensPerRank);
    OP_LOGD(nodeName, "perSlotBytes=%u, hasTopkWeights=%u, aivNum=%u, recvCapacity=%lu", info.cfg.perSlotBytes,
            info.hasTopkWeights, info.aivNum, info.recvCapacity);
    OP_LOGD(nodeName, "combineStateWinOffset=%lu, combineDataWinOffset=%lu, totalUbSize=%lu",
            info.combineStateWinOffset, info.combineDataWinOffset, info.totalUbSize);
}

static ge::graphStatus CheckInputTensorShape(const gert::TilingContext* context, const char* nodeName,
                                             MoeEpCombineEpilogueInfo& info, const uint32_t commAlg)
{
    const gert::StorageShape* contextStorageShape = context->GetInputShape(CONTEXT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, contextStorageShape);
    OP_TILING_CHECK(contextStorageShape->GetStorageShape().GetDimNum() != 1,
                    OP_LOGE_FOR_INVALID_SHAPEDIM(
                        nodeName, "context",
                        (std::to_string(contextStorageShape->GetStorageShape().GetDimNum()) + "D").c_str(), "1D"),
                    return ge::GRAPH_FAILED);
    // Preserve the legacy auto-context shape contract; clos_only has a new, fixed shared-Jetty context ABI.
    if (commAlg == Mc2Tiling::MOE_EP_COMM_ALG_SHARED_JETTY) {
        constexpr int64_t expectedContextElements = sizeof(Mc2Kernel::MoeSharedJettyContext) / sizeof(int32_t);
        OP_TILING_CHECK(
            contextStorageShape->GetStorageShape().GetDim(0) != expectedContextElements,
            OP_LOGE_FOR_INVALID_SHAPESIZE(nodeName, "context",
                                          std::to_string(contextStorageShape->GetStorageShape().GetDim(0)).c_str(),
                                          std::to_string(expectedContextElements).c_str()),
            return ge::GRAPH_FAILED);
    }

    const gert::StorageShape* xShape = context->GetInputShape(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    OP_TILING_CHECK(xShape->GetStorageShape().GetDimNum() != TWO_DIMS,
                    OP_LOGE_FOR_INVALID_SHAPEDIM(
                        nodeName, "x", (std::to_string(xShape->GetStorageShape().GetDimNum()) + "D").c_str(), "2D"),
                    return ge::GRAPH_FAILED);
    const int64_t xDim0 = xShape->GetStorageShape().GetDim(0);
    const int64_t xDim1 = xShape->GetStorageShape().GetDim(1);
    OP_TILING_CHECK(
        xDim0 < 0 || xDim0 > INT32_MAX,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(nodeName, "x", std::to_string(xDim0).c_str(),
                                              "The first dimension of x must be in the range [0, INT32_MAX]"),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        (xDim1 < H_MIN) || (xDim1 > H_MAX),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(nodeName, "x", std::to_string(xDim1).c_str(),
                                              "The second dimension of x must be in the range [H_MIN, H_MAX]"),
        return ge::GRAPH_FAILED);

    const gert::StorageShape* topkIdxShape = context->GetInputShape(TOPK_IDX_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, topkIdxShape);
    OP_TILING_CHECK(
        topkIdxShape->GetStorageShape().GetDimNum() != TWO_DIMS,
        OP_LOGE_FOR_INVALID_SHAPEDIM(nodeName, "topk_idx",
                                     (std::to_string(topkIdxShape->GetStorageShape().GetDimNum()) + "D").c_str(), "2D"),
        return ge::GRAPH_FAILED);

    const int64_t topkDim0 = topkIdxShape->GetStorageShape().GetDim(0);
    const int64_t topkDim1 = topkIdxShape->GetStorageShape().GetDim(1);
    int64_t numExperts = static_cast<int64_t>(info.cfg.numExperts);
    OP_TILING_CHECK(topkDim0 <= 0 || topkDim0 > info.cfg.numMaxTokensPerRank,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "topk_idx", std::to_string(topkDim0).c_str(),
                                              "[1, num_max_tokens_per_rank]"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK((topkDim1 <= 0) || (topkDim1 > K_MAX) || (topkDim1 > numExperts),
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        nodeName, "topk_idx", std::to_string(topkDim1).c_str(),
                        "The second dimension of topk_idx must be in the range (0, min(K_MAX, num_experts)]"),
                    return ge::GRAPH_FAILED);

    const int64_t numLocalExperts = static_cast<int64_t>(info.cfg.numLocalExperts);
    const int64_t epWorldSize = static_cast<int64_t>(info.cfg.epWorldSize);
    const int64_t nmt = static_cast<int64_t>(info.cfg.numMaxTokensPerRank);
    const int64_t minTopKLocalExperts = topkDim1 < numLocalExperts ? topkDim1 : numLocalExperts;
    const int64_t aAllocUpper = epWorldSize * nmt * minTopKLocalExperts;
    OP_TILING_CHECK(
        xDim0 > aAllocUpper,
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
            nodeName, "x", std::to_string(xDim0).c_str(),
            CreateErrorMsg("x dim0(A) must not exceed A_Upper=%ld (ep_world_size=%ld * num_max_tokens_per_rank=%ld "
                           "* min(top_k=%ld, num_local_experts=%ld)), but got %ld.",
                           aAllocUpper, epWorldSize, nmt, topkDim1, numLocalExperts, xDim0)
                .data()),
        return ge::GRAPH_FAILED);

    OP_TILING_CHECK(topkDim0 > INT32_MAX / topkDim1,
                    OP_LOGE_FOR_INVALID_SHAPESIZE(nodeName, "topk_idx", std::to_string(topkDim0 * topkDim1).c_str(),
                                                  ("<= " + std::to_string(INT32_MAX)).c_str()),
                    return ge::GRAPH_FAILED);
    info.cfg.numTokens = static_cast<uint32_t>(topkDim0);
    info.cfg.topK = static_cast<uint32_t>(topkDim1);
    info.recvCapacity = static_cast<uint64_t>(xDim0);
    const auto layout = MakeMoeEpMetadataLayout(info.recvCapacity, info.cfg.epWorldSize,
                                                static_cast<uint64_t>(info.cfg.numTokens) * info.cfg.topK);
    info.metadataRankOffsetsOffset = layout.rankOffsetsOffset;
    info.localRecvIndexOffset = layout.localRecvIndexOffset;

    const gert::StorageShape* recvSrcMetadataShape = context->GetInputShape(RECV_SRC_METADATA_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, recvSrcMetadataShape);
    OP_TILING_CHECK(recvSrcMetadataShape->GetStorageShape().GetDimNum() != ONE_DIMS,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(nodeName, "recv_src_metadata", "unknown",
                                                             "The shape dim of recv_src_metadata must be 1D"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        !layout.IsValidLength(recvSrcMetadataShape->GetStorageShape().GetDim(0)),
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(nodeName, "recv_src_metadata", "Invalid packed metadata length"),
        return ge::GRAPH_FAILED);

    const gert::StorageShape* topkWeightsShape = context->GetOptionalInputShape(TOPK_WEIGHTS_INDEX);
    if (info.hasTopkWeights) {
        OP_CHECK_NULL_WITH_CONTEXT(context, topkWeightsShape);
    }
    if (topkWeightsShape != nullptr) {
        OP_TILING_CHECK(topkWeightsShape->GetStorageShape().GetDimNum() != ONE_DIMS,
                        OP_LOGE_FOR_INVALID_SHAPEDIM(
                            nodeName, "topk_weights",
                            (std::to_string(topkWeightsShape->GetStorageShape().GetDimNum()) + "D").c_str(), "1D"),
                        return ge::GRAPH_FAILED);
        OP_TILING_CHECK(
            topkWeightsShape->GetStorageShape().GetDim(0) != xDim0,
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                nodeName, "topk_weights and x",
                (std::to_string(topkWeightsShape->GetStorageShape().GetDim(0)) + " and " + std::to_string(xDim0))
                    .c_str(),
                "The first dimension of topk_weights must be equal to the first dimension of x"),
            return ge::GRAPH_FAILED);
    }

    const gert::StorageShape* combinedXShape = context->GetOutputShape(OUT_COMBINED_X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, combinedXShape);
    OP_TILING_CHECK(combinedXShape->GetStorageShape().GetDimNum() != TWO_DIMS,
                    OP_LOGE_FOR_INVALID_SHAPEDIM(
                        nodeName, "combined_x",
                        (std::to_string(combinedXShape->GetStorageShape().GetDimNum()) + "D").c_str(), "2D"),
                    return ge::GRAPH_FAILED);
    const int64_t combinedXDim0 = combinedXShape->GetStorageShape().GetDim(0);
    const int64_t combinedXDim1 = combinedXShape->GetStorageShape().GetDim(1);
    OP_TILING_CHECK(combinedXDim0 != topkDim0,
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        nodeName, "combined_x and topk_idx",
                        (std::to_string(combinedXDim0) + " and " + std::to_string(topkDim0)).c_str(),
                        "The first dimension of combined_x must be equal to the first dimension of topk_idx"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        (combinedXDim1 < H_MIN) || (combinedXDim1 > H_MAX),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(nodeName, "combined_x", std::to_string(combinedXDim1).c_str(),
                                              "The second dimension of combined_x must be in the range [H_MIN, H_MAX]"),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        combinedXDim1 != xDim1,
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            nodeName, "combined_x and x", (std::to_string(combinedXDim1) + " and " + std::to_string(xDim1)).c_str(),
            "The second dimension of combined_x must be equal to the second dimension of x"),
        return ge::GRAPH_FAILED);
    info.cfg.hidden = static_cast<uint32_t>(combinedXDim1);

    if (info.hasTopkWeights) {
        const gert::StorageShape* combinedTopkWeightsShape = context->GetOutputShape(OUT_COMBINED_TOPK_WEIGHTS_INDEX);
        OP_CHECK_NULL_WITH_CONTEXT(context, combinedTopkWeightsShape);
        OP_TILING_CHECK(
            combinedTopkWeightsShape->GetStorageShape().GetDimNum() != TWO_DIMS,
            OP_LOGE_FOR_INVALID_SHAPEDIM(
                nodeName, "combined_topk_weights",
                (std::to_string(combinedTopkWeightsShape->GetStorageShape().GetDimNum()) + "D").c_str(), "2D"),
            return ge::GRAPH_FAILED);
        OP_TILING_CHECK(
            combinedTopkWeightsShape->GetStorageShape().GetDim(0) != topkDim0,
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                nodeName, "combined_topk_weights and topk_idx",
                (std::to_string(combinedTopkWeightsShape->GetStorageShape().GetDim(0)) + " and " +
                 std::to_string(topkDim0))
                    .c_str(),
                "The first dimension of combined_topk_weights must be equal to the first dimension of topk_idx"),
            return ge::GRAPH_FAILED);
        OP_TILING_CHECK(
            combinedTopkWeightsShape->GetStorageShape().GetDim(1) != topkDim1,
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                nodeName, "combined_topk_weights and topk_idx",
                (std::to_string(combinedTopkWeightsShape->GetStorageShape().GetDim(1)) + " and " +
                 std::to_string(topkDim1))
                    .c_str(),
                "The second dimension of combined_topk_weights must be equal to the second dimension of topk_idx"),
            return ge::GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckInputDataType(const gert::TilingContext* context, const char* nodeName,
                                          const MoeEpCombineEpilogueInfo& info)
{
    auto contextDesc = context->GetInputDesc(CONTEXT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, contextDesc);
    OP_TILING_CHECK(
        contextDesc->GetDataType() != ge::DT_INT32,
        OP_LOGE_FOR_INVALID_DTYPE(
            nodeName, "context", ge::TypeUtils::DataTypeToSerialString(contextDesc->GetDataType()).c_str(), "DT_INT32"),
        return ge::GRAPH_FAILED);

    auto topkIdxDesc = context->GetInputDesc(TOPK_IDX_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, topkIdxDesc);
    OP_TILING_CHECK(topkIdxDesc->GetDataType() != ge::DT_INT32,
                    OP_LOGE_FOR_INVALID_DTYPE(nodeName, "topk_idx",
                                              ge::TypeUtils::DataTypeToSerialString(topkIdxDesc->GetDataType()).c_str(),
                                              "DT_INT32"),
                    return ge::GRAPH_FAILED);

    auto xDesc = context->GetInputDesc(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    OP_TILING_CHECK(
        xDesc->GetDataType() != ge::DT_BF16 && xDesc->GetDataType() != ge::DT_FLOAT16,
        OP_LOGE_FOR_INVALID_DTYPE(nodeName, "x", ge::TypeUtils::DataTypeToSerialString(xDesc->GetDataType()).c_str(),
                                  "DT_BF16/DT_FLOAT16"),
        return ge::GRAPH_FAILED);

    auto recvSrcMetadataDesc = context->GetInputDesc(RECV_SRC_METADATA_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, recvSrcMetadataDesc);
    OP_TILING_CHECK(recvSrcMetadataDesc->GetDataType() != ge::DT_INT32,
                    OP_LOGE_FOR_INVALID_DTYPE(
                        nodeName, "recv_src_metadata",
                        ge::TypeUtils::DataTypeToSerialString(recvSrcMetadataDesc->GetDataType()).c_str(), "DT_INT32"),
                    return ge::GRAPH_FAILED);

    auto topkWeightsDesc = context->GetOptionalInputDesc(TOPK_WEIGHTS_INDEX);
    if (topkWeightsDesc != nullptr) {
        OP_TILING_CHECK(topkWeightsDesc->GetDataType() != ge::DT_FLOAT,
                        OP_LOGE_FOR_INVALID_DTYPE(
                            nodeName, "topk_weights",
                            ge::TypeUtils::DataTypeToSerialString(topkWeightsDesc->GetDataType()).c_str(), "DT_FLOAT"),
                        return ge::GRAPH_FAILED);
    }

    auto combinedXDesc = context->GetOutputDesc(OUT_COMBINED_X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, combinedXDesc);
    OP_TILING_CHECK(
        combinedXDesc->GetDataType() != ge::DT_BF16 && combinedXDesc->GetDataType() != ge::DT_FLOAT16,
        OP_LOGE_FOR_INVALID_DTYPE(nodeName, "combined_x",
                                  ge::TypeUtils::DataTypeToSerialString(combinedXDesc->GetDataType()).c_str(),
                                  "DT_BF16/DT_FLOAT16"),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(combinedXDesc->GetDataType() != xDesc->GetDataType(),
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        nodeName, "combined_x and x",
                        (std::string(ge::TypeUtils::DataTypeToSerialString(combinedXDesc->GetDataType())) + " and " +
                         ge::TypeUtils::DataTypeToSerialString(xDesc->GetDataType()))
                            .c_str(),
                        "The dtype of combined_x must be equal to the dtype of x"),
                    return ge::GRAPH_FAILED);

    auto combinedTopkWeightsDesc = context->GetOutputDesc(OUT_COMBINED_TOPK_WEIGHTS_INDEX);
    if (info.hasTopkWeights) {
        OP_CHECK_NULL_WITH_CONTEXT(context, combinedTopkWeightsDesc);
        OP_TILING_CHECK(
            combinedTopkWeightsDesc->GetDataType() != ge::DT_FLOAT,
            OP_LOGE_FOR_INVALID_DTYPE(
                nodeName, "combined_topk_weights",
                ge::TypeUtils::DataTypeToSerialString(combinedTopkWeightsDesc->GetDataType()).c_str(), "DT_FLOAT"),
            return ge::GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckAttrParams(const gert::TilingContext* context, const char* nodeName,
                                       MoeEpCombineEpilogueInfo& info, MoeEpTopology& topology, uint32_t& commAlg)
{
    auto attrs = context->GetAttrs();
    OP_TILING_CHECK(attrs == nullptr,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{nodeName, "attrs is nullptr."})),
                    return ge::GRAPH_FAILED);

    auto epWorldSizePtr = attrs->GetAttrPointer<int64_t>(ATTR_EP_WORLD_SIZE_INDEX);
    auto epRankIdPtr = attrs->GetAttrPointer<int64_t>(ATTR_EP_RANK_ID_INDEX);
    auto numExpertsPtr = attrs->GetAttrPointer<int64_t>(ATTR_NUM_EXPERTS_INDEX);
    auto nmtPtr = attrs->GetAttrPointer<int64_t>(ATTR_NUM_MAX_TPR_INDEX);
    auto cclBufferSizePtr = attrs->GetAttrPointer<int64_t>(ATTR_CCL_BUFFER_SIZE_INDEX);
    auto hasTopkWeightsPtr = attrs->GetAttrPointer<bool>(ATTR_HAS_TOPK_WEIGHTS_INDEX);
    auto requestedNetworkModePtr = attrs->GetAttrPointer<int64_t>(ATTR_TOPO_TYPE_INDEX);
    auto rankNumPerServerPtr = attrs->GetAttrPointer<int64_t>(ATTR_RANK_NUM_PER_SERVER_INDEX);
    auto commAlgPtr = attrs->GetAttrPointer<char>(ATTR_COMM_ALG_INDEX);

    OP_TILING_CHECK(epWorldSizePtr == nullptr,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{nodeName, "epWorldSizePtr is null."})),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(epRankIdPtr == nullptr,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{nodeName, "epRankIdPtr is null."})),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(numExpertsPtr == nullptr,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{nodeName, "numExpertsPtr is null."})),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(nmtPtr == nullptr,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{nodeName, "nmtPtr is null."})),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(cclBufferSizePtr == nullptr,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{nodeName, "cclBufferSizePtr is null."})),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(hasTopkWeightsPtr == nullptr,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{nodeName, "hasTopkWeightsPtr is null."})),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(requestedNetworkModePtr == nullptr,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{nodeName, "requestedNetworkModePtr is null."})),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(rankNumPerServerPtr == nullptr,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{nodeName, "rankNumPerServerPtr is null."})),
                    return ge::GRAPH_FAILED);
    int64_t epWorldSize = *epWorldSizePtr;
    int64_t requestedNetworkMode = *requestedNetworkModePtr;
    int64_t rankNumPerServer = *rankNumPerServerPtr;
    OP_TILING_CHECK(
        (epWorldSize < MIN_EP_WORLD_SIZE) || (epWorldSize > MAX_EP_WORLD_SIZE),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(nodeName, "ep_world_size", std::to_string(epWorldSize).c_str(),
                                              "The value of ep_world_size must be in the supported range"),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        (*epRankIdPtr < 0) || (*epRankIdPtr >= epWorldSize),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(nodeName, "ep_rank_id", std::to_string(*epRankIdPtr).c_str(),
                                              "The value of ep_rank_id must be in the range [0, ep_world_size)"),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        (*numExpertsPtr < MIN_NUM_EXPERTS) || (*numExpertsPtr > MAX_NUM_EXPERTS) || (*numExpertsPtr % epWorldSize != 0),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            nodeName, "num_experts", std::to_string(*numExpertsPtr).c_str(),
            "The value of num_experts must be in the supported range and divisible by ep_world_size"),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(*nmtPtr <= 0 || *nmtPtr > UINT32_MAX,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "num_max_tokens_per_rank", std::to_string(*nmtPtr).c_str(),
                                              "(0, UINT32_MAX]"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        *cclBufferSizePtr <= 0,
        OP_LOGE_FOR_INVALID_VALUE(nodeName, "ccl_buffer_size", std::to_string(*cclBufferSizePtr).c_str(), "positive"),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(!Mc2Aclnn::IsValidMoeEpCommAlg(commAlgPtr),
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "comm_alg", commAlgPtr == nullptr ? "null" : commAlgPtr,
                                              "a supported communication algorithm"),
                    return ge::GRAPH_FAILED);
    if (Mc2Aclnn::IsMoeEpClosOnly(commAlgPtr)) {
        OP_TILING_CHECK(
            epWorldSize < Mc2Aclnn::MOE_EP_CLOS_ONLY_MIN_RANK_SIZE,
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(nodeName, "ep_world_size", std::to_string(epWorldSize).c_str(),
                                                  "clos_only requires at least 2 ranks"),
            return ge::GRAPH_FAILED);
        OP_TILING_CHECK(
            requestedNetworkMode != NETWORK_DIRECT,
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(nodeName, "topo_type", "non-direct topology",
                                                  "clos_only combine epilogue supports direct topology only"),
            return ge::GRAPH_FAILED);
    }
    OP_TILING_CHECK(ResolveMoeEpTopology(static_cast<uint32_t>(epWorldSize), requestedNetworkMode, rankNumPerServer,
                                         topology) != ge::GRAPH_SUCCESS,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        nodeName, "Moe EP topology attributes", "invalid combination",
                        "The combination of ep_world_size, topo_type, and rank_num_per_server is not supported"),
                    return ge::GRAPH_FAILED);

    info.cfg.epWorldSize = static_cast<uint32_t>(epWorldSize);
    info.cfg.epRankId = static_cast<uint32_t>(*epRankIdPtr);
    info.cfg.numExperts = static_cast<uint32_t>(*numExpertsPtr);
    info.cfg.numLocalExperts = static_cast<uint32_t>(*numExpertsPtr / epWorldSize);
    info.cfg.numMaxTokensPerRank = static_cast<uint32_t>(*nmtPtr);
    info.totalWinSizeEp = static_cast<uint64_t>(*cclBufferSizePtr);
    info.hasTopkWeights = *hasTopkWeightsPtr ? 1 : 0;
    commAlg = Mc2Aclnn::ParseMoeEpCommAlg(commAlgPtr);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus BuildAndCheckWindowLayout(MoeEpCombineEpilogueInfo& info, const MoeEpTopology& topology,
                                                 uint32_t commAlg, bool allowMultipleReduction, const char* nodeName)
{
    const MoeEpWindowLayoutParams params = {info.cfg.epWorldSize,
                                            info.cfg.numLocalExperts,
                                            info.cfg.numMaxTokensPerRank,
                                            info.cfg.topK,
                                            info.cfg.hidden,
                                            topology.networkMode,
                                            topology.rankNumPerServer,
                                            topology.serverNum,
                                            commAlg,
                                            allowMultipleReduction};
    // Use a fresh zero-initialized layout because DIRECT leaves the HYBRID-only scaleout fields untouched.
    MoeEpWindowLayout layout{};
    OP_TILING_CHECK(CalcMoeEpWindowLayout(params, layout) != ge::GRAPH_SUCCESS,
                    OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(nodeName, "moeEpWindow", "invalid",
                                                           "Calculate Moe EP window layout failed."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckMoeEpWindowCapacity(layout.requiredBytes, info.totalWinSizeEp, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "Check Moe EP window capacity failed."), return ge::GRAPH_FAILED);

    info.dumpMetadata = BuildMoeEpDumpMetadata(params, layout, info.aivNum);
    info.combineStateWinOffset = layout.combineStateWinOffset;
    info.cfg.perSlotBytes = static_cast<uint32_t>(layout.combineReservedPerSlotBytes);
    info.weightOffset = static_cast<uint32_t>(layout.combineWeightOffset);
    info.combineDataWinOffset = layout.combineDataWinOffset;

    return ge::GRAPH_SUCCESS;
}

static bool SetLocalReduceBuffers(MoeEpCombineEpilogueInfo& info)
{
    using namespace MoeEpPartialLayout;
    const uint32_t accumulator = info.cfg.hidden * sizeof(float);
    info.accumulatorBytes = (accumulator + REGISTER_BYTES - 1U) / REGISTER_BYTES * REGISTER_BYTES;
    // A full-register load at the aligned weight offset must stay inside each UB allocation.
    info.packetBufferBytes = info.weightOffset + (info.hasTopkWeights ? REGISTER_BYTES : 0U);
    const uint64_t flagSlots = info.cfg.epWorldSize > MOE_EP_FULLMESH_COMBINE_CHANNEL_HANDLE_COUNT ?
                                   info.cfg.epWorldSize :
                                   MOE_EP_FULLMESH_COMBINE_CHANNEL_HANDLE_COUNT;
    // Two int32 route tiles: expert IDs and the original token/k -> local X row map.
    const uint64_t routeBytes = 2UL * ROUTE_TILE_TOKENS * info.cfg.topK * sizeof(int32_t);
    const uint64_t required = MOE_EP_CORE_DIAG_RECORD_BYTES + 4U * MOE_EP_UB_ALIGN + flagSlots * MOE_EP_UB_ALIGN +
                              routeBytes + info.accumulatorBytes + (PACKET_BUFFERS + 1U) * info.packetBufferBytes;
    const uint64_t limit = info.totalUbSize < LOCAL_REDUCE_UB_LIMIT ? info.totalUbSize : LOCAL_REDUCE_UB_LIMIT;
    if (required > limit) {
        return false;
    }
    const uint64_t extraBytes = (MAX_PACKETS_PER_BATCH - 1U) * PACKET_BUFFERS * info.packetBufferBytes;
    info.packetsPerBatch = (info.cfg.topK >= MAX_PACKETS_PER_BATCH && info.cfg.epWorldSize >= MAX_PACKETS_PER_BATCH &&
                            limit - required >= extraBytes) ?
                               MAX_PACKETS_PER_BATCH :
                               1U;
    return true;
}

static ge::graphStatus MoeEpCombineEpilogueTilingFunc(gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();
    OP_TILING_CHECK(nodeName == nullptr,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{"unKnownNodeName", "nodeName is nullptr."})),
                    return ge::GRAPH_FAILED);

    OP_TILING_CHECK(context->SetScheduleMode(1U) != ge::GRAPH_SUCCESS,
                    OP_LOGE(nodeName, "Failed to set batch schedule mode."), return ge::GRAPH_FAILED);

    MoeEpCombineEpilogueTilingData* tilingData = context->GetTilingData<MoeEpCombineEpilogueTilingData>();
    OP_TILING_CHECK(tilingData == nullptr,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{nodeName, "tilingData is nullptr."})),
                    return ge::GRAPH_FAILED);
    OP_LOGI(nodeName, "Enter MoeEpCombineEpilogue tiling func.");

    MoeEpCombineEpilogueInfo& info = tilingData->moeEpCombineEpilogueInfo;
    uint32_t commAlg = Mc2Tiling::MOE_EP_COMM_ALG_AUTO;
    MoeEpTopology topology{};

    OP_TILING_CHECK(CheckAttrParams(context, nodeName, info, topology, commAlg) != ge::GRAPH_SUCCESS,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(nodeName, "operator attributes",
                                                             "One or more operator attributes are invalid"),
                    return ge::GRAPH_FAILED);

    const auto* attrs = context->GetAttrs(); // Validated by CheckAttrParams.
    const bool* reductionAttr = attrs->GetAttrNum() > ATTR_ALLOW_MULTIPLE_REDUCTION_INDEX ?
                                    attrs->GetAttrPointer<bool>(ATTR_ALLOW_MULTIPLE_REDUCTION_INDEX) :
                                    nullptr;
    const bool allowMultipleReduction = reductionAttr != nullptr && *reductionAttr;

    OP_TILING_CHECK(
        CheckInputTensorShape(context, nodeName, info, commAlg) != ge::GRAPH_SUCCESS,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(nodeName, "input tensors", "The shape of an input tensor is invalid"),
        return ge::GRAPH_FAILED);

    OP_TILING_CHECK(
        CheckInputDataType(context, nodeName, info) != ge::GRAPH_SUCCESS,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(nodeName, "input tensors", "The dtype of an input tensor is invalid"),
        return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    OP_TILING_CHECK(aivNum == 0U || aivNum > MOE_EP_PER_CORE_DIAG_SLOT_COUNT,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        nodeName, "aiv_num", std::to_string(aivNum).c_str(),
                        "The value of aiv_num must be in the range [1, MOE_EP_PER_CORE_DIAG_SLOT_COUNT]"),
                    return ge::GRAPH_FAILED);
    uint64_t ubSize = 0UL;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    uint32_t blockDim = ascendcPlatform.CalcTschBlockDim(aivNum, 0, aivNum);
    OP_TILING_CHECK(context->SetBlockDim(blockDim) != ge::GRAPH_SUCCESS,
                    OP_LOGE(nodeName, "Failed to set blockDim to %u.", blockDim), return ge::GRAPH_FAILED);
    info.aivNum = aivNum;
    info.totalUbSize = ubSize;

    OP_TILING_CHECK(
        BuildAndCheckWindowLayout(info, topology, commAlg, allowMultipleReduction, nodeName) != ge::GRAPH_SUCCESS,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(nodeName, "window layout", "The computed window size is invalid"),
        return ge::GRAPH_FAILED);

    OP_TILING_CHECK(allowMultipleReduction && !SetLocalReduceBuffers(info),
                    OP_LOGE(nodeName, "Insufficient UB capacity for Local Reduce."), return ge::GRAPH_FAILED);

    size_t* workSpaces = context->GetWorkspaceSizes(1);
    OP_TILING_CHECK(workSpaces == nullptr,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{nodeName, "workSpaces is nullptr."})),
                    return ge::GRAPH_FAILED);
    uint64_t maskCalcWorkspaceSize = aivNum * (((static_cast<uint64_t>(info.cfg.numMaxTokensPerRank) + aivNum - 1UL) /
                                                    aivNum * static_cast<uint64_t>(info.cfg.topK) +
                                                MASK_ALIGN - 1UL) /
                                               MASK_ALIGN * MASK_ALIGN);
    workSpaces[0] = SYSTEM_NEED_WORKSPACE + (allowMultipleReduction ? 0UL : maskCalcWorkspaceSize);

    uint32_t tplHasTopkWeights = info.hasTopkWeights ? 1 : 0;
    uint64_t tilingKey = GET_TPL_TILING_KEY(tplHasTopkWeights, TILINGKEY_TPL_A5,
                                            commAlg == Mc2Tiling::MOE_EP_COMM_ALG_SHARED_JETTY, allowMultipleReduction);
    context->SetTilingKey(tilingKey);

    OP_LOGD(nodeName, "tilingKey=%lu, blockDim=%u, aivNum=%u", tilingKey, blockDim, aivNum);
    PrintTilingDataInfo(nodeName, info);
    return ge::GRAPH_SUCCESS;
}

struct MoeEpCombineEpilogueCompileInfo {};
ge::graphStatus TilingParseForMoeEpCombineEpilogue(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MoeEpCombineEpilogue)
    .Tiling(MoeEpCombineEpilogueTilingFunc)
    .TilingParse<MoeEpCombineEpilogueCompileInfo>(TilingParseForMoeEpCombineEpilogue);

#if RUNTIME_VERSION_NUM >= EXCEPTION_DUMP_SUPPORT_VERSION && METADEF_VERSION_NUM >= EXCEPTION_DUMP_SUPPORT_VERSION
inline void MoeEpCombineEpilogueExceptionImplWrapper(aclrtExceptionInfo* args, void* userdata)
{
    Mc2Exception::MoeEpExceptionImpl(args, userdata, "MoeEpCombineEpilogue");
}

__attribute__((constructor)) void RegisterMoeEpCombineEpilogueExceptionFunc()
{
    int32_t runtimeVersionNum = 0;
    int32_t metadefVersionNum = 0;
    if (aclsysGetVersionNum("runtime", &runtimeVersionNum) != ACL_SUCCESS ||
        aclsysGetVersionNum("metadef", &metadefVersionNum) != ACL_SUCCESS ||
        runtimeVersionNum < EXCEPTION_DUMP_SUPPORT_VERSION || metadefVersionNum < EXCEPTION_DUMP_SUPPORT_VERSION) {
        OP_LOGW("MoeEpCombineEpilogue", "Runtime or metadef does not support exception dump registration.");
        return;
    }
    IMPL_OP(MoeEpCombineEpilogue).ExceptionDumpParseFunc(MoeEpCombineEpilogueExceptionImplWrapper);
}
#endif
} // namespace
