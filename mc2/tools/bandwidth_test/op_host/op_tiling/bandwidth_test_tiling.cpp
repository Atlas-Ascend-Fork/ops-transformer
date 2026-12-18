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
 * \file bandwidth_test_tiling.cpp
 * \brief
 */

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <queue>
#include <string>
#include <vector>

#include "../../op_kernel/bandwidth_test_tiling.h"
#include "../../op_kernel/bandwidth_test_tiling_key.h"
#include "graph/utils/type_utils.h"
#include "mc2_hcom_topo_info.h"
#include "mc2_log.h"
#include "op_host/op_tiling/mc2_tiling_utils.h"
#include "platform/platform_infos_def.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include "op_host/tiling_templates_registry.h"

using namespace BandwidthTestTiling;
using namespace AscendC;
using namespace ge;

namespace optiling {

// Input/output index constants
constexpr uint32_t INPUT_CONTEXT_INDEX = 0U;      // Index of the context input
constexpr uint32_t INPUT_X_INDEX = 1U;            // Index of the x input
constexpr uint32_t INPUT_DST_RANK_ID_INDEX = 2U;  // Index of the dst_rank_id input
constexpr uint32_t OUTPUT_Y_INDEX = 0U;           // Index of the y output
constexpr uint32_t OUTPUT_RECEIVE_CNT_INDEX = 1U; // Index of the receive_cnt output

// Attribute index constants
constexpr uint32_t ATTR_GROUP_INDEX = 0U;            // Communication group name
constexpr uint32_t ATTR_WORLD_SIZE_INDEX = 1U;       // World size
constexpr uint32_t ATTR_MAX_BS_INDEX = 2U;           // Max batch size
constexpr uint32_t ATTR_MODE_INDEX = 3U;             // Execution mode
constexpr uint32_t ATTR_CCL_BUFFER_SIZE_INDEX = 4U;  // Communication window size registered by the context (bytes)
constexpr uint32_t ATTR_COMM_ALG_INDEX = 5U;         // Communication algorithm
constexpr uint32_t ATTR_AIV_NUM_INDEX = 6U;          // AIV core count
constexpr uint32_t ATTR_BATCH_TOKENS_INDEX = 7U;     // URMA WQEs per batch, 0 for auto
constexpr uint32_t ATTR_SHARED_JETTY_INDEX = 8U;     // Whether the URMA shared jetty is used
constexpr uint32_t ATTR_SHARED_JETTY_NUM_INDEX = 9U; // Shared jetty count
constexpr uint32_t ATTR_DRAIN_THRESHOLD_INDEX = 10U; // URMA in-flight WQE limit
constexpr uint32_t ATTR_PEERS_PER_JETTY_INDEX = 11U; // mode 3 peers per jetty, 0 for all peers

// Other constants
constexpr uint32_t TWO_DIMS = 2U;
constexpr uint32_t ONE_DIM = 1U;
// Context prefix read by the kernel: 2 uint32 + 1 uint64 + two 1024-entry uint64 address tables
constexpr int64_t MIN_CONTEXT_INT32_SIZE =
    (2 * sizeof(uint32_t) + sizeof(uint64_t) + 2 * 1024 * sizeof(uint64_t)) / sizeof(int32_t);
constexpr uint32_t SYSTEM_NEED_WORKSPACE = 16U * 1024U * 1024U; // System-reserved workspace, 16MB
constexpr uint64_t MB_SIZE = 1024UL * 1024UL;
constexpr uint32_t OP_TYPE_ALL_TO_ALL = 8U; // AlltoAll operation type
constexpr uint32_t WORKSPACE_ELEMENT_OFFSET = 512UL;
constexpr int64_t UB_ALIGN_BYTES = 32;            // Same as UB_ALIGN on the kernel side
constexpr int64_t MAX_BLOCK_LEN_BYTES = 65535;    // DataCopyParams.blockLen is uint16_t on the kernel side
constexpr uint64_t WIN_ADDR_ALIGN_BYTES = 512ULL; // Same as WIN_ADDR_ALIGN on the kernel side (window alignment)
constexpr uint64_t RANK_ALIGN_COUNT = 8ULL;       // Status blocks are handled in groups of eight
// Usable UB budget on Ascend950 after system reservation, used by URMA batch planning
constexpr uint64_t URMA_USABLE_UB_SIZE = 248UL * 1024UL;

// Parameter range constraints
const size_t MAX_GROUP_NAME_LENGTH = 128UL;
const int64_t MIN_WORLD_SIZE = 1;

// Tiling key
constexpr uint64_t TILING_KEY_BASE_A5 = 2ULL; // A5 architecture base key

static bool IsUrma(const gert::TilingContext* context)
{
    auto commAlg = context->GetAttrs()->GetAttrPointer<char>(ATTR_COMM_ALG_INDEX);
    return commAlg != nullptr && std::strcmp(commAlg, "urma") == 0;
}

static bool IsSharedJetty(const gert::TilingContext* context)
{
    auto shared = context->GetAttrs()->GetAttrPointer<bool>(ATTR_SHARED_JETTY_INDEX);
    return IsUrma(context) && shared != nullptr && *shared;
}

static bool IsWinStreamMode(int32_t mode)
{
    return mode >= 2 &&
           mode <= 4; // Direct Win streaming (2, mte/urma) and shared-jetty streaming (3/4, urma only) modes
}

// Print TilingData debug information
static void PrintTilingDataInfo(const char* nodeName, BandwidthTestTilingData& tilingData)
{
    OP_LOGD(nodeName, "data_size is %d.", tilingData.dataSize);
    OP_LOGD(nodeName, "world_size is %d.", tilingData.worldSize);
    OP_LOGD(nodeName, "max_bs is %d.", tilingData.maxBs);
    OP_LOGD(nodeName, "mode is %d.", tilingData.mode);
    OP_LOGD(nodeName, "aiv_num is %d.", tilingData.aivNum);
    OP_LOGD(nodeName, "shared_jetty_num is %d.", tilingData.sharedJettyNum);
    OP_LOGD(nodeName, "batch_buffer_bytes is %u.", tilingData.batchBufferBytes);
    OP_LOGD(nodeName, "batch_tokens is %u.", tilingData.batchTokens);
    OP_LOGD(nodeName, "drain_threshold is %u.", tilingData.drainThreshold);
    OP_LOGD(nodeName, "total_ub_size is %lu.", tilingData.totalUbSize);
    OP_LOGD(nodeName, "total_win_size is %lu.", tilingData.totalWinSize);
}

// Check that attribute pointers are not null
static ge::graphStatus CheckAttrPointersNotNull(gert::TilingContext* context, const char* nodeName)
{
    auto attrs = context->GetAttrs();
    auto groupPtr = attrs->GetAttrPointer<char>(static_cast<int>(ATTR_GROUP_INDEX));
    auto worldSizePtr = attrs->GetAttrPointer<int64_t>(ATTR_WORLD_SIZE_INDEX);
    auto maxBsPtr = attrs->GetAttrPointer<int64_t>(ATTR_MAX_BS_INDEX);
    auto modePtr = attrs->GetAttrPointer<int64_t>(ATTR_MODE_INDEX);

    OP_TILING_CHECK(groupPtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "group"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(worldSizePtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "worldSize"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(maxBsPtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "maxBs"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(modePtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "mode"), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// Check that attribute values are in valid ranges
static ge::graphStatus CheckAttrValuesValid(gert::TilingContext* context, const char* nodeName)
{
    auto attrs = context->GetAttrs();
    auto groupPtr = attrs->GetAttrPointer<char>(static_cast<int>(ATTR_GROUP_INDEX));
    auto worldSizePtr = attrs->GetAttrPointer<int64_t>(ATTR_WORLD_SIZE_INDEX);
    auto maxBsPtr = attrs->GetAttrPointer<int64_t>(ATTR_MAX_BS_INDEX);
    auto modePtr = attrs->GetAttrPointer<int64_t>(ATTR_MODE_INDEX);

    OP_TILING_CHECK(
        (strnlen(groupPtr, MAX_GROUP_NAME_LENGTH) == 0) ||
            (strnlen(groupPtr, MAX_GROUP_NAME_LENGTH) == MAX_GROUP_NAME_LENGTH),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            nodeName, "group", std::to_string(strnlen(groupPtr, MAX_GROUP_NAME_LENGTH)).c_str(),
            (std::string("The length of group must be in (0, ") + std::to_string(MAX_GROUP_NAME_LENGTH) + ")").c_str()),
        return ge::GRAPH_FAILED);

    OP_TILING_CHECK(
        (*worldSizePtr < MIN_WORLD_SIZE),
        OP_LOGE_FOR_INVALID_VALUE(nodeName, "worldSize", std::to_string(*worldSizePtr).c_str(), "a positive value"),
        return ge::GRAPH_FAILED);

    OP_TILING_CHECK((*maxBsPtr <= 0),
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "maxBs", std::to_string(*maxBsPtr).c_str(), "a positive value"),
                    return ge::GRAPH_FAILED);

    OP_TILING_CHECK((*modePtr < 0) || (*modePtr > 5),
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "mode", std::to_string(*modePtr).c_str(), "0, 1, 2, 3, 4 or 5"),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// Check communication attributes and fill the TilingData
static ge::graphStatus CheckCommAttributes(gert::TilingContext* context, const char* nodeName,
                                           BandwidthTestTilingData& tilingData)
{
    auto attrs = context->GetAttrs();
    auto commAlg = attrs->GetAttrPointer<char>(ATTR_COMM_ALG_INDEX);
    OP_TILING_CHECK(commAlg == nullptr || (std::strcmp(commAlg, "") != 0 && std::strcmp(commAlg, "mte") != 0 &&
                                           std::strcmp(commAlg, "urma") != 0),
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(nodeName, "comm_alg", commAlg == nullptr ? "null" : commAlg,
                                                          "Only \"\" (auto), \"mte\" or \"urma\" is supported."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(tilingData.mode >= 3 && tilingData.mode <= 4 && !IsUrma(context),
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        nodeName, "mode, comm_alg",
                        (std::to_string(tilingData.mode) + ", " + (commAlg == nullptr ? "null" : commAlg)).c_str(),
                        "mode 3/4 requires comm_alg=urma."),
                    return ge::GRAPH_FAILED);

    auto shared = attrs->GetAttrPointer<bool>(ATTR_SHARED_JETTY_INDEX);
    auto jettyNum = attrs->GetAttrPointer<int64_t>(ATTR_SHARED_JETTY_NUM_INDEX);
    auto peers = attrs->GetAttrPointer<int64_t>(ATTR_PEERS_PER_JETTY_INDEX);
    OP_TILING_CHECK(shared == nullptr || jettyNum == nullptr || peers == nullptr,
                    OP_LOGE_WITH_INVALID_INPUT(nodeName, "shared_jetty, shared_jetty_num, peers_per_jetty"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        *jettyNum < 1 || *jettyNum > URMA_MAX_SHARED_JETTYS,
        OP_LOGE_FOR_INVALID_VALUE(nodeName, "shared_jetty_num", std::to_string(*jettyNum).c_str(),
                                  (std::string("in [1, ") + std::to_string(URMA_MAX_SHARED_JETTYS) + "]").c_str()),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(*shared && std::strcmp(commAlg, "urma") != 0,
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        nodeName, "shared_jetty, comm_alg",
                        (std::string("true, ") + (commAlg == nullptr ? "null" : commAlg)).c_str(),
                        "shared_jetty requires comm_alg=urma."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(tilingData.mode == 5 && *shared,
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        nodeName, "mode, shared_jetty",
                        (std::to_string(tilingData.mode) + ", " + (*shared ? "true" : "false")).c_str(),
                        "mode=5 (RTT latency) does not support shared jetty."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(tilingData.mode == 5 && tilingData.worldSize <= 1,
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        nodeName, "mode, world_size",
                        (std::to_string(tilingData.mode) + ", " + std::to_string(tilingData.worldSize)).c_str(),
                        "mode=5 (RTT latency) requires world_size > 1."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(tilingData.mode >= 3 && tilingData.mode <= 4 && !*shared,
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        nodeName, "mode, shared_jetty",
                        (std::to_string(tilingData.mode) + ", " + (*shared ? "true" : "false")).c_str(),
                        "mode 3/4 requires shared_jetty=true."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(tilingData.mode == 3 && tilingData.worldSize <= 1,
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        nodeName, "mode, world_size",
                        (std::to_string(tilingData.mode) + ", " + std::to_string(tilingData.worldSize)).c_str(),
                        "mode=3 requires world_size > 1."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(tilingData.mode == 4 && (tilingData.worldSize <= 1 || *jettyNum != tilingData.worldSize - 1),
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        nodeName, "mode, shared_jetty_num, world_size",
                        (std::to_string(tilingData.mode) + ", " + std::to_string(*jettyNum) + ", " +
                         std::to_string(tilingData.worldSize))
                            .c_str(),
                        "mode=4 requires world_size > 1 and shared_jetty_num == world_size - 1."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(*peers != 0 && (tilingData.mode != 3 || !*shared || *peers < 1 || *peers >= tilingData.worldSize),
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        nodeName, "peers_per_jetty, mode, shared_jetty, world_size",
                        (std::to_string(*peers) + ", " + std::to_string(tilingData.mode) + ", " +
                         (*shared ? "true" : "false") + ", " + std::to_string(tilingData.worldSize))
                            .c_str(),
                        "peers_per_jetty requires shared URMA mode 3 and must be in [1, world_size); "
                        "0 means all peers."),
                    return ge::GRAPH_FAILED);
    tilingData.sharedJettyNum = static_cast<int32_t>(*jettyNum);
    tilingData.peersPerJetty =
        *peers == 0 ? static_cast<uint32_t>(tilingData.worldSize - 1) : static_cast<uint32_t>(*peers);

    auto batch = attrs->GetAttrPointer<int64_t>(ATTR_BATCH_TOKENS_INDEX);
    auto drain = attrs->GetAttrPointer<int64_t>(ATTR_DRAIN_THRESHOLD_INDEX);
    OP_TILING_CHECK(
        batch == nullptr || *batch < 0,
        OP_LOGE_FOR_INVALID_VALUE(nodeName, "batch_tokens", batch == nullptr ? "null" : std::to_string(*batch).c_str(),
                                  "0 (auto) or a positive value"),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(!IsUrma(context) && *batch != 0,
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        nodeName, "comm_alg, batch_tokens",
                        (std::string(commAlg == nullptr ? "null" : commAlg) + ", " + std::to_string(*batch)).c_str(),
                        "batch_tokens must be 0 (auto) when comm_alg is mte."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(drain == nullptr || *drain <= 0 || *drain > UINT32_MAX,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "drain_threshold",
                                              drain == nullptr ? "null" : std::to_string(*drain).c_str(),
                                              (std::string("in [1, ") + std::to_string(UINT32_MAX) + "]").c_str()),
                    return ge::GRAPH_FAILED);
    tilingData.drainThreshold = static_cast<uint32_t>(*drain);
    return ge::GRAPH_SUCCESS;
}

// Get attributes and fill the TilingData
static ge::graphStatus GetAttrAndSetTilingData(gert::TilingContext* context, const char* nodeName,
                                               BandwidthTestTilingData& tilingData, std::string& group)
{
    auto attrs = context->GetAttrs();
    OP_TILING_CHECK(attrs == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "attrs"), return ge::GRAPH_FAILED);

    OP_TILING_CHECK(CheckAttrPointersNotNull(context, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "attr pointers", "null", "not null"), return ge::GRAPH_FAILED);

    OP_TILING_CHECK(CheckAttrValuesValid(context, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "Check attr values valid failed."), return ge::GRAPH_FAILED);

    auto groupPtr = attrs->GetAttrPointer<char>(static_cast<int>(ATTR_GROUP_INDEX));
    auto worldSizePtr = attrs->GetAttrPointer<int64_t>(ATTR_WORLD_SIZE_INDEX);
    auto maxBsPtr = attrs->GetAttrPointer<int64_t>(ATTR_MAX_BS_INDEX);
    auto modePtr = attrs->GetAttrPointer<int64_t>(ATTR_MODE_INDEX);

    group = std::string(groupPtr);
    tilingData.worldSize = static_cast<int32_t>(*worldSizePtr);
    tilingData.maxBs = static_cast<int32_t>(*maxBsPtr);
    tilingData.mode = static_cast<int32_t>(*modePtr);

    OP_TILING_CHECK(CheckCommAttributes(context, nodeName, tilingData) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "Check communication attributes failed."),
                    return ge::GRAPH_FAILED);

    OP_LOGD(nodeName, "group = %s", groupPtr);
    OP_LOGD(nodeName, "worldSize = %ld", *worldSizePtr);
    OP_LOGD(nodeName, "maxBs = %ld", *maxBsPtr);
    OP_LOGD(nodeName, "mode = %ld", *modePtr);

    return ge::GRAPH_SUCCESS;
}

// Check the input tensor shapes
// x: [bs, data_size], dst_rank_id: [bs]
static ge::graphStatus CheckInputTensorShape(gert::TilingContext* context, const char* nodeName,
                                             BandwidthTestTilingData& tilingData)
{
    const gert::StorageShape* xStorageShape = context->GetInputShape(INPUT_X_INDEX);
    OP_TILING_CHECK(xStorageShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "x"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        xStorageShape->GetStorageShape().GetDimNum() != TWO_DIMS,
        OP_LOGE_FOR_INVALID_SHAPEDIM(
            nodeName, "x", (std::to_string(xStorageShape->GetStorageShape().GetDimNum()) + "D").c_str(), "2D"),
        return ge::GRAPH_FAILED);

    const int64_t xDim0 = xStorageShape->GetStorageShape().GetDim(0);
    const int64_t xDim1 = xStorageShape->GetStorageShape().GetDim(1);

    OP_TILING_CHECK(xDim0 <= 0,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "x dim0 (bs)", std::to_string(xDim0).c_str(), "positive"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        xDim1 <= 0,
        OP_LOGE_FOR_INVALID_VALUE(nodeName, "x dim1 (data_size)", std::to_string(xDim1).c_str(), "positive"),
        return ge::GRAPH_FAILED);

    // The 32B-aligned per-row hidden byte count must not exceed the kernel-side DataCopyParams.blockLen
    // (uint16_t) limit, avoiding copy-length truncation
    const gert::CompileTimeTensorDesc* xDesc = context->GetInputDesc(static_cast<size_t>(INPUT_X_INDEX));
    OP_TILING_CHECK(xDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "x"), return ge::GRAPH_FAILED);
    const int64_t xDtypeSize = static_cast<int64_t>(ge::GetSizeByDataType(xDesc->GetDataType()));
    const int64_t hAlignBytes = ((xDim1 * xDtypeSize + UB_ALIGN_BYTES - 1) / UB_ALIGN_BYTES) * UB_ALIGN_BYTES;
    OP_TILING_CHECK(hAlignBytes > MAX_BLOCK_LEN_BYTES,
                    OP_LOGE_FOR_INVALID_VALUE(
                        nodeName, "x dim1 (data_size)", std::to_string(xDim1).c_str(),
                        (std::string("row bytes(32B aligned) <= ") + std::to_string(MAX_BLOCK_LEN_BYTES)).c_str()),
                    return ge::GRAPH_FAILED);

    // Both algorithms walk tokens by max_bs (the kernel maps axisBS_ from max_bs), so x and dst_rank_id
    // must hold exactly max_bs rows; fewer rows would make the kernel read past their end
    OP_TILING_CHECK(
        xDim0 != tilingData.maxBs,
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            nodeName, "x dim0 (bs), max_bs", (std::to_string(xDim0) + ", " + std::to_string(tilingData.maxBs)).c_str(),
            "The input row count (bs) must equal max_bs."),
        return ge::GRAPH_FAILED);
    // The URMA path additionally requires hidden to be a multiple of URMA_HIDDEN_ALIGN below URMA_MAX_HIDDEN
    if (IsUrma(context)) {
        OP_TILING_CHECK(
            xDim1 >= BandwidthTestTiling::URMA_MAX_HIDDEN || xDim1 % BandwidthTestTiling::URMA_HIDDEN_ALIGN != 0,
            OP_LOGE_FOR_INVALID_VALUE(nodeName, "x dim1 (hidden)", std::to_string(xDim1).c_str(),
                                      "in [16, 32768) and divisible by 16"),
            return ge::GRAPH_FAILED);
    }

    tilingData.dataSize = static_cast<int32_t>(xDim1);

    const gert::StorageShape* dstRankIdStorageShape = context->GetInputShape(INPUT_DST_RANK_ID_INDEX);
    OP_TILING_CHECK(dstRankIdStorageShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "dst_rank_id"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(dstRankIdStorageShape->GetStorageShape().GetDimNum() != ONE_DIM,
                    OP_LOGE_FOR_INVALID_SHAPEDIM(
                        nodeName, "dst_rank_id",
                        (std::to_string(dstRankIdStorageShape->GetStorageShape().GetDimNum()) + "D").c_str(), "1D"),
                    return ge::GRAPH_FAILED);

    const int64_t dstRankIdDim0 = dstRankIdStorageShape->GetStorageShape().GetDim(0);
    OP_TILING_CHECK(
        dstRankIdDim0 != xDim0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(nodeName, "dst_rank_id", std::to_string(dstRankIdDim0).c_str(),
                                              "The dim0 of dst_rank_id must be the same as that of x"),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// Check the output tensor shapes
// y: [maxBs * worldSize, dataSize], receive_cnt: [worldSize]
static ge::graphStatus CheckOutputTensorShape(gert::TilingContext* context, const char* nodeName,
                                              BandwidthTestTilingData& tilingData)
{
    int64_t worldSize = static_cast<int64_t>(tilingData.worldSize);
    int64_t maxBs = static_cast<int64_t>(tilingData.maxBs);
    int64_t dataSize = static_cast<int64_t>(tilingData.dataSize);

    const gert::StorageShape* yStorageShape = context->GetOutputShape(OUTPUT_Y_INDEX);
    OP_TILING_CHECK(yStorageShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "y"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        yStorageShape->GetStorageShape().GetDimNum() != TWO_DIMS,
        OP_LOGE_FOR_INVALID_SHAPEDIM(
            nodeName, "y", (std::to_string(yStorageShape->GetStorageShape().GetDimNum()) + "D").c_str(), "2D"),
        return ge::GRAPH_FAILED);

    const int64_t yDim0 = yStorageShape->GetStorageShape().GetDim(0);
    const int64_t yDim1 = yStorageShape->GetStorageShape().GetDim(1);
    const int64_t expectedYDim0 = maxBs * worldSize;

    OP_TILING_CHECK(yDim0 < expectedYDim0,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "y dim0", std::to_string(yDim0).c_str(),
                                              (std::string(">= ") + std::to_string(expectedYDim0)).c_str()),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(yDim1 != dataSize,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "y dim1", std::to_string(yDim1).c_str(),
                                              ("=" + std::to_string(dataSize)).c_str()),
                    return ge::GRAPH_FAILED);

    // mode 5: RTT results reuse the first 12 bytes of y as 3 uint32; enforce the documented minimum
    // first-row size (H * dtypeSize >= 16 bytes) so the write stays within y's actual storage
    if (tilingData.mode == 5) {
        const gert::CompileTimeTensorDesc* yDesc = context->GetOutputDesc(static_cast<size_t>(OUTPUT_Y_INDEX));
        OP_TILING_CHECK(yDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "y"), return ge::GRAPH_FAILED);
        const int64_t firstRowBytes = dataSize * static_cast<int64_t>(ge::GetSizeByDataType(yDesc->GetDataType()));
        OP_TILING_CHECK(firstRowBytes < 16,
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                            nodeName, "y", std::to_string(firstRowBytes).c_str(),
                            "mode 5 reuses the first 12 bytes of y as RTT results, requiring first row bytes "
                            "(data_size * dtypeSize) >= 16."),
                        return ge::GRAPH_FAILED);
    }

    const gert::StorageShape* receiveCntStorageShape = context->GetOutputShape(OUTPUT_RECEIVE_CNT_INDEX);
    OP_TILING_CHECK(receiveCntStorageShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "receive_cnt"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(receiveCntStorageShape->GetStorageShape().GetDimNum() != ONE_DIM,
                    OP_LOGE_FOR_INVALID_SHAPEDIM(
                        nodeName, "receive_cnt",
                        (std::to_string(receiveCntStorageShape->GetStorageShape().GetDimNum()) + "D").c_str(), "1D"),
                    return ge::GRAPH_FAILED);

    const int64_t receiveCntDim0 = receiveCntStorageShape->GetStorageShape().GetDim(0);
    OP_TILING_CHECK(
        receiveCntDim0 != worldSize,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(nodeName, "receive_cnt", std::to_string(receiveCntDim0).c_str(),
                                              "The dim0 of receive_cnt must be the same as worldSize"),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckContextTensorShape(const gert::TilingContext* context, const char* nodeName)
{
    const auto* contextShape = context->GetInputShape(INPUT_CONTEXT_INDEX);
    const auto* contextDesc = context->GetInputDesc(INPUT_CONTEXT_INDEX);
    OP_TILING_CHECK(contextShape == nullptr || contextDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "context"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        contextDesc->GetDataType() != ge::DT_INT32 || contextShape->GetStorageShape().GetDimNum() != ONE_DIM ||
            contextShape->GetStorageShape().GetDim(0) < MIN_CONTEXT_INT32_SIZE,
        OP_LOGE(nodeName, "context must be a 1D int32 tensor with at least %ld elements.", MIN_CONTEXT_INT32_SIZE),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckTensorShape(gert::TilingContext* context, const char* nodeName,
                                        BandwidthTestTilingData& tilingData)
{
    OP_TILING_CHECK(CheckContextTensorShape(context, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE(nodeName, "Check context tensor shape failed."), return ge::GRAPH_FAILED);

    OP_TILING_CHECK(
        CheckInputTensorShape(context, nodeName, tilingData) != ge::GRAPH_SUCCESS,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(nodeName, "input tensors", "The shape of an input tensor is invalid"),
        return ge::GRAPH_FAILED);

    OP_TILING_CHECK(CheckOutputTensorShape(context, nodeName, tilingData) != ge::GRAPH_SUCCESS,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(nodeName, "output tensors",
                                                             "The shape of an output tensor is invalid"),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// Compute the TilingKey from the NPU architecture and communication algorithm
static uint64_t CalTilingKey(const gert::TilingContext* context)
{
    uint64_t archTag = TILING_KEY_BASE_A5;
    uint64_t commMode = IsUrma(context) ? TILINGKEY_TPL_URMA : TILINGKEY_TPL_MTE;
    uint64_t tilingKey = GET_TPL_TILING_KEY(archTag, commMode, IsSharedJetty(context) ? 1 : 0);
    return tilingKey;
}

// Set the workspace size
static ge::graphStatus SetWorkSpace(gert::TilingContext* context, BandwidthTestTilingData* tilingData,
                                    const char* nodeName)
{
    size_t* workSpaces = context->GetWorkspaceSizes(1);
    OP_TILING_CHECK(workSpaces == nullptr,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{nodeName, "workSpaces is nullptr."})),
                    return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    workSpaces[0] = SYSTEM_NEED_WORKSPACE;
    if (IsUrma(context)) {
        // URMA streaming modes use no workspace; mode 0/1 keeps the cross-core count matrix layout
        if (!IsWinStreamMode(tilingData->mode)) {
            if (IsSharedJetty(context)) {
                // Shared jetty: each sending core writes one row of world_size destination token counts
                uint64_t countStride = (static_cast<uint64_t>(tilingData->worldSize) + RANK_ALIGN_COUNT - 1) /
                                       RANK_ALIGN_COUNT * RANK_ALIGN_COUNT;
                workSpaces[0] += static_cast<uint64_t>(tilingData->sharedJettyNum) * countStride * sizeof(uint32_t);
            } else {
                workSpaces[0] += static_cast<size_t>(WORKSPACE_ELEMENT_OFFSET * aivNum * aivNum);
            }
        }
        return ge::GRAPH_SUCCESS;
    }

    const uint64_t wsRowPitchInts = (static_cast<uint64_t>(tilingData->worldSize) + 7UL) / 8UL * 8UL;
    const uint64_t slotMatrixBytes = static_cast<uint64_t>(aivNum) * wsRowPitchInts * sizeof(int32_t);
    workSpaces[0] +=
        static_cast<size_t>(WORKSPACE_ELEMENT_OFFSET * aivNum * aivNum) + static_cast<size_t>(slotMatrixBytes);

    return ge::GRAPH_SUCCESS;
}

// MTE routed modes (0/1) fixed-UB check: mirrors the kernel-side Init buffer layout (keep in sync with
// op_kernel/bandwidth_test.h). Modes 2/5 allocate none of the routing buffers, so only 0/1 are checked.
static ge::graphStatus CheckMteBufferCapacity(const char* nodeName, const BandwidthTestTilingData& data,
                                              uint32_t aivNum)
{
    // Mirror of the kernel budget cap: min(totalUbSize, MAX_UB_SIZE) with MAX_UB_SIZE = 170KB
    // (moe_distribute_v2_constant.h); the platform UB is never below this on the supported SoC
    constexpr uint64_t MTE_UB_BUDGET = 170ULL * 1024ULL;
    auto alignTo = [](uint64_t value, uint64_t align) { return (value + align - 1) / align * align; };
    const uint64_t bs = static_cast<uint64_t>(data.maxBs);
    const uint64_t ws = static_cast<uint64_t>(data.worldSize);
    const uint64_t wsRowPitch = alignTo(ws, RANK_ALIGN_COUNT);
    // dataState row + status buffer + dst_rank_id cache + slot-calc regions + matrix read-back + one send row
    // (status mirrors the kernel's statusBufCntAlign * UB_ALIGN: 8-aligned waited-rank count times 32B)
    uint64_t required =
        32 + alignTo((ws + aivNum - 1) / aivNum, RANK_ALIGN_COUNT) * static_cast<uint64_t>(UB_ALIGN_BYTES);
    required += std::max(alignTo(bs * 4, 32), alignTo(bs * 2, 256));
    required += alignTo(3 * wsRowPitch * 4, 32);
    required += std::max(wsRowPitch * 4, uint64_t(4096));
    required += alignTo(static_cast<uint64_t>(data.dataSize) * 2, 32);
    OP_TILING_CHECK(
        required > MTE_UB_BUDGET,
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{nodeName, CreateErrorMsg("MTE routed modes (0/1) need %lu B of fixed "
                                                               "UB buffers (bs=%lu, world_size=%lu), exceeding the "
                                                               "%lu B budget.",
                                                               required, bs, ws, MTE_UB_BUDGET)
                                                    .data()})),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// URMA uses the communication window registered by the context (state area + double-buffered data receive
// area; ordinary URMA stages no data in the Win, shared-jetty mode 0/1 stages one max_bs area per half)
static ge::graphStatus CheckUrmaWinSize(const gert::TilingContext* context, BandwidthTestTilingData* tilingData,
                                        const char* nodeName)
{
    auto bufferSize = context->GetAttrs()->GetAttrPointer<int64_t>(ATTR_CCL_BUFFER_SIZE_INDEX);
    OP_TILING_CHECK(bufferSize == nullptr || *bufferSize <= 0,
                    OP_LOGE(nodeName, "ccl_buffer_size must describe the context-owned Win."), return ge::GRAPH_FAILED);
    uint64_t rowBytes = (static_cast<uint64_t>(tilingData->dataSize) * 2 + WIN_ADDR_ALIGN_BYTES - 1) /
                        WIN_ADDR_ALIGN_BYTES * WIN_ADDR_ALIGN_BYTES;
    uint64_t rankBytes = static_cast<uint64_t>(tilingData->maxBs) * rowBytes;
    uint64_t worldSize = tilingData->worldSize;
    uint64_t rankBlocksPerHalf = IsSharedJetty(context) ? (worldSize + 1) : worldSize;
    uint64_t required = MB_SIZE + 2 * rankBlocksPerHalf * rankBytes;
    uint64_t tokenBytes = static_cast<uint64_t>(tilingData->dataSize) * 2;
    uint64_t sourceBytes = static_cast<uint64_t>(tilingData->maxBs) * tokenBytes;
    if (IsWinStreamMode(tilingData->mode)) {
        // One read-only BS source area and one BS receive area shared by all senders
        required = MB_SIZE + 2 * sourceBytes;
    }
    OP_TILING_CHECK(static_cast<uint64_t>(*bufferSize) < required,
                    OP_LOGE(nodeName, "Context Win too small: need %lu bytes, got %ld.", required, *bufferSize),
                    return ge::GRAPH_FAILED);
    tilingData->totalWinSize = static_cast<uint64_t>(*bufferSize) - MB_SIZE;
    OP_LOGD(nodeName, "WindowSize = %lu", tilingData->totalWinSize);
    return ge::GRAPH_SUCCESS;
}

// Check whether the HCCL window size satisfies communication needs
// Required data area: 2 * (world_size + 1) * max_bs * align512(data_size * dtypeSize)
// (double-buffered halves, one max_bs staging area per half, 512B-aligned rows)
static ge::graphStatus CheckWinSize(const gert::TilingContext* context, BandwidthTestTilingData* tilingData,
                                    const char* nodeName)
{
    if (IsUrma(context)) {
        return CheckUrmaWinSize(context, tilingData, nodeName);
    }
    uint64_t hcclBufferSize = 0;
    uint64_t maxWindowSize = 0;

    OP_TILING_CHECK(mc2tiling::GetEpWinSize(context, nodeName, hcclBufferSize, maxWindowSize, ATTR_GROUP_INDEX,
                                            false) != ge::GRAPH_SUCCESS,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(nodeName, "winSize", "invalid", "Get WinSize failed"),
                    return ge::GRAPH_FAILED);

    uint64_t dataSize = static_cast<uint64_t>(tilingData->dataSize);
    uint64_t worldSize = static_cast<uint64_t>(tilingData->worldSize);
    uint64_t maxBs = static_cast<uint64_t>(tilingData->maxBs);
    uint64_t rowBytes = (dataSize * 2 + WIN_ADDR_ALIGN_BYTES - 1) / WIN_ADDR_ALIGN_BYTES * WIN_ADDR_ALIGN_BYTES;
    uint64_t rankBytes = maxBs * rowBytes;
    uint64_t actualSize = 2 * (worldSize + 1) * rankBytes;

    if (actualSize > maxWindowSize) {
        OP_LOGE_WITHOUT_REPORT(nodeName,
                               "HCCL_BUFFSIZE is too SMALL, maxBs=%lu, dataSize=%lu, worldSize=%lu, "
                               "actualSize=%luMB, HCCL_BUFFSIZE=%luMB.",
                               maxBs, dataSize, worldSize, actualSize / MB_SIZE + 1UL, hcclBufferSize / MB_SIZE);
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{
                nodeName,
                CreateErrorMsg("HCCL_BUFFSIZE is too SMALL, maxBs=%lu, dataSize=%lu, worldSize=%lu, "
                               "actualSize=%luMB, HCCL_BUFFSIZE=%luMB.",
                               maxBs, dataSize, worldSize, actualSize / MB_SIZE + 1UL, hcclBufferSize / MB_SIZE)
                    .data()}));
        return ge::GRAPH_FAILED;
    }

    tilingData->totalWinSize = maxWindowSize;
    OP_LOGD(nodeName, "WindowSize = %lu", maxWindowSize);

    return ge::GRAPH_SUCCESS;
}

// Tiling check entry function
static ge::graphStatus BandwidthTestTilingCheckAttr(gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();
    BandwidthTestTilingData* tilingData = context->GetTilingData<BandwidthTestTilingData>();
    std::string group = "";

    OP_TILING_CHECK(
        GetAttrAndSetTilingData(context, nodeName, *tilingData, group) != ge::GRAPH_SUCCESS,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(nodeName, "operator attributes", "An operator attribute is invalid"),
        return ge::GRAPH_FAILED);

    OP_TILING_CHECK(
        CheckTensorShape(context, nodeName, *tilingData) != ge::GRAPH_SUCCESS,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(nodeName, "input tensors and output tensors",
                                                 "The shape of an input tensor or output tensor is invalid"),
        return ge::GRAPH_FAILED);

    OP_TILING_CHECK(CheckWinSize(context, tilingData, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "Tiling check winsize failed."), return ge::GRAPH_FAILED);

    OP_TILING_CHECK(SetWorkSpace(context, tilingData, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "Tiling set workspace failed."), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// URMA batch planning
static uint64_t AlignUb(uint64_t value)
{
    const uint64_t align = static_cast<uint64_t>(UB_ALIGN_BYTES);
    return (value + align - 1) / align * align;
}

static ge::graphStatus SelectBatchTokens(const char* nodeName, BandwidthTestTilingData& data, int64_t requested,
                                         uint64_t maximum)
{
    uint64_t selected = 0;
    if (data.mode == 3) {
        // mode 3 ignores the batch_tokens request and takes the largest batch the UB allows, capped by BS
        selected = std::min(static_cast<uint64_t>(data.maxBs), maximum);
    } else if (data.mode == 4) {
        // In mode 4, 0 means the full BS, further capped by the tiling maximum batch
        uint64_t wanted = requested == 0 ?
                              static_cast<uint64_t>(data.maxBs) :
                              std::min(static_cast<uint64_t>(requested), static_cast<uint64_t>(data.maxBs));
        selected = std::min(wanted, maximum);
    } else {
        OP_TILING_CHECK(static_cast<uint64_t>(requested) > maximum,
                        OP_LOGE(nodeName, "batch_tokens=%ld exceeds maximum=%lu.", requested, maximum),
                        return ge::GRAPH_FAILED);
        selected = requested == 0 ? maximum : static_cast<uint64_t>(requested);
    }
    data.batchTokens = static_cast<uint32_t>(std::min(selected, static_cast<uint64_t>(data.drainThreshold)));
    OP_LOGI(nodeName, "Communication batch_tokens: requested=%ld, selected=%u, maximum=%lu%s.", requested,
            data.batchTokens, maximum, data.mode == 3 ? " (mode 3 ignores the request)" : "");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus PlanBatchUb(const gert::TilingContext* context, const char* nodeName,
                                   BandwidthTestTilingData& data, uint64_t statusBytes, int64_t requested,
                                   uint64_t ubSize, uint64_t& requiredUb)
{
    bool directWin = IsWinStreamMode(data.mode);
    uint64_t rowBytes = static_cast<uint64_t>(data.dataSize) * 2;
    constexpr uint64_t wqeBytes = BandwidthTestTiling::URMA_WQE_BYTES;
    // The shared-jetty send stage additionally needs a world_size int32 destination-token-count buffer
    uint64_t countBytes = IsSharedJetty(context) ? AlignUb(static_cast<uint64_t>(data.worldSize) * 4) : 0;
    // Fixed send-stage UB: double-buffer bit (32B) + status area + one token staging row + ID chunk buffer
    // (+ count buffer)
    uint64_t fixedBytes = directWin ? 0 : 32 + statusBytes + rowBytes + countBytes;
    uint64_t idBytes = directWin ? 0 : sizeof(int32_t);
    OP_TILING_CHECK(
        fixedBytes > ubSize || ubSize - fixedBytes < 32 + wqeBytes,
        OP_LOGE(nodeName, "Insufficient UB for communication batch: fixed=%lu, usable=%lu.", fixedBytes, ubSize),
        return ge::GRAPH_FAILED);
    uint64_t maximum = (ubSize - fixedBytes) / (wqeBytes + idBytes);
    if (maximum * wqeBytes + AlignUb(maximum * idBytes) > ubSize - fixedBytes) {
        --maximum;
    }
    // Shared-jetty mode 3 streams the full BS, so a single batch is not bound by the 2048 software limit
    if (!(IsSharedJetty(context) && data.mode == 3)) {
        maximum = std::min(maximum, static_cast<uint64_t>(BandwidthTestTiling::URMA_MAX_BATCH_TOKENS));
    }
    OP_TILING_CHECK(SelectBatchTokens(nodeName, data, requested, maximum) != ge::GRAPH_SUCCESS,
                    OP_LOGE(nodeName, "Invalid batch capacity."), return ge::GRAPH_FAILED);
    data.batchBufferBytes = data.batchTokens * wqeBytes;
    requiredUb = fixedBytes + data.batchBufferBytes + AlignUb(data.batchTokens * idBytes);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckUrmaBufferCapacity(gert::TilingContext* context, const char* nodeName,
                                               BandwidthTestTilingData& data, uint32_t aivNum, uint64_t ubSize)
{
    auto attrs = context->GetAttrs();
    auto batch = attrs->GetAttrPointer<int64_t>(ATTR_BATCH_TOKENS_INDEX);
    OP_TILING_CHECK(batch == nullptr, OP_LOGE(nodeName, "batch_tokens attr is nullptr."), return ge::GRAPH_FAILED);
    int64_t requested = *batch;

    uint64_t waitRanks = (static_cast<uint64_t>(data.worldSize) + aivNum - 1) / aivNum;
    // The shared-jetty status area splits waited ranks across sharedJettyNum sending cores
    uint64_t statusCores =
        IsSharedJetty(context) ? static_cast<uint64_t>(data.sharedJettyNum) : static_cast<uint64_t>(aivNum);
    uint64_t statusRanks = (static_cast<uint64_t>(data.worldSize) + statusCores - 1) / statusCores;
    uint64_t statusBytes = ((statusRanks + RANK_ALIGN_COUNT - 1) / RANK_ALIGN_COUNT * RANK_ALIGN_COUNT) *
                           static_cast<uint64_t>(UB_ALIGN_BYTES);
    uint64_t rowBytes = static_cast<uint64_t>(data.dataSize) * 2;
    uint64_t requiredUb = 0;
    data.batchTokens = 0;
    data.batchBufferBytes = 0;
    OP_TILING_CHECK(
        PlanBatchUb(context, nodeName, data, statusBytes, requested, ubSize, requiredUb) != ge::GRAPH_SUCCESS,
        OP_LOGE(nodeName, "Batch UB planning failed."), return ge::GRAPH_FAILED);
    uint64_t waitBytes = std::max(((waitRanks + RANK_ALIGN_COUNT - 1) / RANK_ALIGN_COUNT * RANK_ALIGN_COUNT) *
                                      static_cast<uint64_t>(UB_ALIGN_BYTES),
                                  uint64_t(256));
    uint64_t gatherBytes = AlignUb(std::max(static_cast<uint64_t>(data.worldSize) * 4, AlignUb(waitRanks * 4)));
    uint64_t receiveBytes = waitBytes + gatherBytes + 64 + static_cast<uint64_t>(data.worldSize) * 32;
    OP_TILING_CHECK(requiredUb > ubSize || (!IsWinStreamMode(data.mode) && receiveBytes + rowBytes * 2 > ubSize),
                    OP_LOGE(nodeName, "Insufficient UB for BandwidthTest send or receive buffers."),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// Tiling main entry
// Flow: attribute checks -> window check -> communication setup -> fill the TilingData
static ge::graphStatus BandwidthTestTilingFuncImpl(gert::TilingContext* context)
{
    uint32_t batchMode = 1U;
    context->SetScheduleMode(batchMode);

    const char* nodeName = context->GetNodeName();
    BandwidthTestTilingData* tilingData = context->GetTilingData<BandwidthTestTilingData>();
    OP_TILING_CHECK(tilingData == nullptr,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{nodeName, "tilingData is nullptr."})),
                    return ge::GRAPH_FAILED);
    OP_LOGI(nodeName, "Enter BandwidthTest tiling check func.");

    OP_TILING_CHECK(BandwidthTestTilingCheckAttr(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "BandwidthTest tiling check failed."), return ge::GRAPH_FAILED);

    uint64_t tilingKey = CalTilingKey(context);
    OP_LOGD(nodeName, "tilingKey is %lu", tilingKey);
    context->SetTilingKey(tilingKey);

    uint32_t numBlocks = 1U;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t platformAivNum = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSize = 0UL;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    auto attrs = context->GetAttrs();
    OP_TILING_CHECK(attrs == nullptr,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{nodeName, "attrs is nullptr."})),
                    return ge::GRAPH_FAILED);
    auto aivNumPtr = attrs->GetAttrPointer<int64_t>(ATTR_AIV_NUM_INDEX);
    uint32_t aivNum = platformAivNum;
    if (aivNumPtr != nullptr && *aivNumPtr > 0 && *aivNumPtr <= platformAivNum) {
        aivNum = static_cast<uint32_t>(*aivNumPtr);
    }
    OP_TILING_CHECK(aivNum == 0 || (IsSharedJetty(context) && tilingData->sharedJettyNum > aivNum),
                    OP_LOGE(nodeName, "Invalid AIV count or shared_jetty_num exceeds aiv_num."),
                    return ge::GRAPH_FAILED);

    if (IsUrma(context)) {
        // URMA batch and send/receive buffers are planned against the usable UB budget after system reservation
        OP_TILING_CHECK(
            CheckUrmaBufferCapacity(context, nodeName, *tilingData, aivNum, URMA_USABLE_UB_SIZE) != ge::GRAPH_SUCCESS,
            OP_LOGE(nodeName, "URMA buffer capacity check failed."), return ge::GRAPH_FAILED);
        ubSize = URMA_USABLE_UB_SIZE;
    } else if (tilingData->mode != 2 && tilingData->mode != 5) {
        // Routed MTE modes (0/1) allocate the full routing buffers; modes 2/5 skip them (kernel Init mirrors
        // this) and always fit, so only 0/1 need the fixed-UB capacity check
        OP_TILING_CHECK(CheckMteBufferCapacity(nodeName, *tilingData, aivNum) != ge::GRAPH_SUCCESS,
                        OP_LOGE_WITHOUT_REPORT(nodeName, "MTE buffer capacity check failed."), return ge::GRAPH_FAILED);
    }

    numBlocks = ascendcPlatform.CalcTschBlockDim(aivNum, 0, aivNum);

    context->SetBlockDim(numBlocks);
    tilingData->totalUbSize = ubSize;
    tilingData->aivNum = aivNum;

    OP_LOGD(nodeName, "numBlocks = %u, aivNum = %u, ubSize = %lu", numBlocks, aivNum, ubSize);
    PrintTilingDataInfo(nodeName, *tilingData);

    return ge::GRAPH_SUCCESS;
}

struct BandwidthTestCompileInfo {};

static ge::graphStatus TilingParseForBandwidthTest(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(BandwidthTest)
    .Tiling(BandwidthTestTilingFuncImpl)
    .TilingParse<BandwidthTestCompileInfo>(TilingParseForBandwidthTest);

} // namespace optiling
