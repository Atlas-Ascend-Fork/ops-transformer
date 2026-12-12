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
 * \file engram_fetch_tiling.cpp
 * \brief host侧tiling实现
 */

#include <string>
#include <climits>
#include <cstdint>
#include <algorithm>
#include "mc2_log.h"
#include "../../../../common/op_kernel/engram_window.h"
#include "graph/utils/type_utils.h"
#include "register/op_def_registry.h"
#include "../../../op_kernel/engram_fetch_tiling_data.h"
#include "../../../op_kernel/engram_fetch_tiling_key.h"
#include "../../../../engram_fetch_grad/op_kernel/engram_fetch_grad_tiling_data.h"

using namespace AscendC;
using namespace ge;

namespace Mc2Tiling {
// rail 窗口布局常量（host tiling 侧；与 kernel 侧 Mc2Kernel 常量口径一致）
// 输入 / 输出 / attr 下标（全文件唯一一套；分轨段与老模板段共用）
constexpr uint32_t IN_COMM_CONTEXT = 0U;
constexpr uint32_t IN_INDICES = 1U;
constexpr uint32_t IN_LOCAL_STORAGE_ADDR = 2U;
constexpr uint32_t IN_SF_TABLE = 3U;
constexpr uint32_t OUT_FETCHED = 0U;
constexpr uint32_t OUT_PERM = 1U;
constexpr uint32_t OUT_SEND_COUNTS = 2U;
constexpr uint32_t OUT_RECV_COUNTS = 3U;
constexpr uint32_t OUT_RECV_LOCAL_ENTRY = 4U;
constexpr uint32_t OUT_NUM_RECV = 5U;
constexpr uint32_t OUT_FETCHED_SF = 6U;

constexpr uint32_t ATTR_HIDDEN_SIZE = 0U;
constexpr uint32_t ATTR_NUM_ENTRIES_PER_RANK = 1U;
constexpr uint32_t ATTR_NUM_MAX_TOKENS_PER_RANK = 2U;
constexpr uint32_t ATTR_COMM_BUFFER_SIZE = 3U;
constexpr uint32_t ATTR_WITH_GRAD = 4U;
constexpr uint32_t ATTR_HYBRID_MODE = 5U;
// 拓扑感知 attr（host HCCL 感知自动透传；索引与 def 声明顺序一致——append-only 尾部）
constexpr uint32_t ATTR_RANKS_PER_SUPERNODE = 6U; // 每超节点卡数（非用户输入；hybrid_mode 占 5）
constexpr int64_t RAIL_MODE_ALIGNED = 1;

constexpr uint32_t DIM_ONE = 1U;
constexpr uint32_t DIM_TWO = 2U;
constexpr uint32_t SYSTEM_NEED_WORKSPACE = 16U * 1024 * 1024;

constexpr int64_t UB_ALIGN = 32;
constexpr uint32_t SEND_COUNTS_ALIGN_FACTOR = 8U; // send_counts_out 每项 32B 槽距（world = dim0/8）
constexpr int64_t TILE_BYTES_INFER_MAX = 24 * 1024;
constexpr int64_t WORKSPACE_ALIGN_2MB = 2 * 1024 * 1024;
constexpr int64_t SIMT_DCACHE_SIZE = 64 * 1024LL; // SortLib SIMT dcache 预留
// SortLib numTileData 下界（train 侧）：sortlib 内部 histUb/histCumsumUb 队列按 256 bin × uint16 = 512B 使用，
// 而 outValueQueue_ 仅按 numTileData 字节分配，故下界为 512；grad 侧下界为 64（见 engram_fetch_grad_tiling.cpp）
constexpr uint64_t SORT_MIN_TILE_ELEMS = 512U;

static int64_t CeilDiv(int64_t x, int64_t y)
{
    return (x + y - 1) / y;
}

static int64_t AlignTo(int64_t x, int64_t y)
{
    return CeilDiv(x, y) * y;
}

static const std::vector<ge::DataType> OUTPUT_DTYPE_LIST = {ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT,
                                                            ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2};

static bool IsContains(const std::vector<ge::DataType>& list, ge::DataType value)
{
    return std::find(list.begin(), list.end(), value) != list.end();
}

/**
 * @brief 打印tiling数据
 */
static void PrintEngramFetchTilingData(const EngramFetchTilingData* tilingData, const char* nodeName)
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

/**
 * @brief 校验tensor指针非空
 */
static ge::graphStatus CheckTensorPtrNullptr(const gert::TilingContext* context)
{
    auto commContextDesc = context->GetInputDesc(IN_COMM_CONTEXT);
    auto indicesDesc = context->GetInputDesc(IN_INDICES);
    auto fetchedDesc = context->GetOutputDesc(OUT_FETCHED);

    OP_CHECK_NULL_WITH_CONTEXT(context, commContextDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, fetchedDesc);

    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 校验tensor数据类型
 */
static ge::graphStatus CheckTensorDataType(const gert::TilingContext* context)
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
        !IsContains(OUTPUT_DTYPE_LIST, fetchedDtype),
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

/**
 * @brief 校验tensor维度
 */
static ge::graphStatus CheckCommContextDim(const gert::TilingContext* context)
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

static ge::graphStatus CheckIndicesDim(const gert::TilingContext* context, int64_t& numTokens)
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

static ge::graphStatus CheckFetchedDim(const gert::TilingContext* context, int64_t numTokens)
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

static ge::graphStatus CheckLocalStorageAddrDim(const gert::TilingContext* context)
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

static ge::graphStatus CheckTensorDim(const gert::TilingContext* context, int64_t& numTokens)
{
    const char* nodeName = context->GetNodeName();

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

/**
 * @brief 校验tensor格式
 */
static ge::graphStatus CheckTensorFormat(const gert::TilingContext* context)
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

/**
 * @brief 校验所有tensor（指针、数据类型、维度、格式）
 */
static ge::graphStatus TilingCheckEngramFetch(const gert::TilingContext* context, int64_t& numTokens)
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

/**
 * @brief 校验属性指针非空
 */
static ge::graphStatus CheckAttrPtrNullptr(const gert::TilingContext* context)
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

/**
 * @brief 校验属性参数值
 */
static ge::graphStatus CheckAttrParams(const gert::TilingContext* context)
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

/**
 * @brief 校验训练场景的额外属性和输出shape
 */
static ge::graphStatus CheckTrainingAttrs(const gert::TilingContext* context, int64_t numTokens)
{
    const char* nodeName = context->GetNodeName();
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

static ge::graphStatus CheckPermOutDim(const gert::TilingContext* context, int64_t numTokens)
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
    OP_TILING_CHECK(permOutShape->GetStorageShape().GetDim(0) != numTokens,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        nodeName, "permOut",
                        (std::string("dim0=") + std::to_string(permOutShape->GetStorageShape().GetDim(0))).c_str(),
                        (std::string("dim0 must equal numTokens=") + std::to_string(numTokens)).c_str()),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckSendCountsOutDim(const gert::TilingContext* context)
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

static ge::graphStatus CheckRecvCountsOutDim(const gert::TilingContext* context)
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

static ge::graphStatus CheckRecvLocalEntryOutDim(const gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();
    const gert::StorageShape* recvLocalEntryOutShape = context->GetOutputShape(OUT_RECV_LOCAL_ENTRY);
    OP_TILING_CHECK(recvLocalEntryOutShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "recvLocalEntryOut"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(recvLocalEntryOutShape->GetStorageShape().GetDimNum() != DIM_ONE,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        nodeName, "recvLocalEntryOut",
                        (std::to_string(recvLocalEntryOutShape->GetStorageShape().GetDimNum()) + "D").c_str(),
                        "The shape dim of recvLocalEntryOut must be 1D."),
                    return ge::GRAPH_FAILED);
    int64_t recvLocalEntryDim0 = recvLocalEntryOutShape->GetStorageShape().GetDim(0);
    OP_TILING_CHECK(
        recvLocalEntryDim0 < 0,
        OP_LOGE_FOR_INVALID_VALUE(nodeName, "recvLocalEntryOut",
                                  (std::string("dim0=") + std::to_string(recvLocalEntryDim0)).c_str(), ">= 0"),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckNumRecvOutDim(const gert::TilingContext* context)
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

static ge::graphStatus CheckTrainingParams(const gert::TilingContext* context, int64_t numTokens)
{
    const char* nodeName = context->GetNodeName();

    OP_TILING_CHECK(CheckTrainingAttrs(context, numTokens) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckTrainingAttrs failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckPermOutDim(context, numTokens) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckPermOutDim failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckSendCountsOutDim(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckSendCountsOutDim failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRecvCountsOutDim(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckRecvCountsOutDim failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRecvLocalEntryOutDim(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckRecvLocalEntryOutDim failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckNumRecvOutDim(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckNumRecvOutDim failed."), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 校验所有属性
 */
static ge::graphStatus CheckAttrs(const gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();

    OP_TILING_CHECK(CheckAttrPtrNullptr(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "attr params check nullptr failed."), return ge::GRAPH_FAILED);

    OP_TILING_CHECK(CheckAttrParams(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "check attr params failed."), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static bool IsEmptySfPlaceholder(const gert::CompileTimeTensorDesc* desc, const gert::StorageShape* shape)
{
    if (desc == nullptr || shape == nullptr) {
        return true;
    }
    const auto& storageShape = shape->GetStorageShape();
    return storageShape.GetDimNum() == DIM_ONE && storageShape.GetDim(0) == 0;
}

static bool IsSfValueDtype(ge::DataType dtype)
{
    return dtype == ge::DT_FLOAT || dtype == ge::DT_FLOAT8_E8M0;
}

static ge::graphStatus CheckFetchedSf(const char* nodeName, const gert::CompileTimeTensorDesc* desc,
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

static ge::graphStatus CheckTrainingSfTable(const char* nodeName, const gert::CompileTimeTensorDesc* desc,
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

static ge::graphStatus CheckInferenceSfTable(const char* nodeName, const gert::CompileTimeTensorDesc* desc,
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
    // Kernel 根据设备通信上下文中的 rank 数校验 SF 表是否覆盖全量词表。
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

static ge::graphStatus CheckSfTensors(const gert::TilingContext* context, bool isTraining, int64_t numTokens,
                                      int64_t numEntriesPerRank)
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

/**
 * @brief 设置平台信息
 */
static ge::graphStatus SetPlatformInfo(gert::TilingContext* context, EngramFetchTilingData& tilingData, bool isTraining)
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

/**
 * @brief 公共字段复位与 hiddenDim/hiddenBytes 落表
 */
static ge::graphStatus SetCommonTilingData(const gert::TilingContext* context, EngramFetchTilingData& tilingData,
                                           int64_t numTokens)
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

/**
 * @brief SF 行宽探测：fetchedSf 形状（numSfPacks）与 dtype（sfElemSize）
 */
static ge::graphStatus SetSfPacksTilingData(const gert::TilingContext* context, EngramFetchTilingData& tilingData)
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

/**
 * @brief SF 行宽数值守卫（推理走 relay tile 预算、训练走 UINT32 对齐预算）
 */
static ge::graphStatus CheckSfRowSize(const gert::TilingContext* context, const EngramFetchTilingData& tilingData,
                                      bool isTraining)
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
            // 训练分支: kernel侧行宽按uint32参与对齐与容量守卫, 对齐后之和超UINT32_MAX将在kernel内回绕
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

/**
 * @brief 平台 UB 容量落表（训练态扣除 SortLib SIMT dcache 预留）
 */
static ge::graphStatus SetUbSizeTilingData(const gert::TilingContext* context, EngramFetchTilingData& tilingData,
                                           bool isTraining)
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

/**
 * @brief 训练态规模字段：rankSize/totalRecv/numMaxTokensPerRank/commBufferSize + WIN fixedSize 下限
 */
static ge::graphStatus SetTrainingTilingData(const gert::TilingContext* context, EngramFetchTilingData& tilingData)
{
    const char* nodeName = context->GetNodeName();
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    const auto* recvCountsShape = context->GetOutputShape(OUT_RECV_COUNTS);
    OP_CHECK_NULL_WITH_CONTEXT(context, recvCountsShape);
    tilingData.rankSize = static_cast<uint32_t>(recvCountsShape->GetStorageShape().GetDim(0));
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
    // 运行时通道数可能使分组数减小，每档分组都需按对应布局计算索引区取整。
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
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 训练态 SortLib 参数：numTileData/tileCount/tmpUbSize（UB 预算内取整）
 */
static ge::graphStatus SetTrainingSortLibTilingData(const gert::TilingContext* context,
                                                    EngramFetchTilingData& tilingData)
{
    const char* nodeName = context->GetNodeName();

    // SortLib 参数：请求方对输入 indices 全局排序（key = entry id，规模 numTokens）
    constexpr uint64_t kSortLibFixedBytes = Mc2Kernel::SORT_LIB_FIXED_BYTES;
    // sortlib 内部 histUb/histCumsumUb 队列按 256 bin × uint16 = 512B 使用
    // 而 outValueQueue_ 仅按 numTileData 字节分配，故 numTileData 下界为 512
    constexpr uint64_t kMinTileElems = SORT_MIN_TILE_ELEMS;
    constexpr uint64_t kBytesPerElem = Mc2Kernel::SORT_BYTES_PER_ELEM;
    uint64_t budget = tilingData.ubSize;
    OP_TILING_CHECK(
        budget < kSortLibFixedBytes + kMinTileElems * kBytesPerElem,
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{nodeName, CreateErrorMsg("SortLib UB budget too small: ubSize=%llu, need>=%llu",
                                                               static_cast<unsigned long long>(budget),
                                                               static_cast<unsigned long long>(
                                                                   kSortLibFixedBytes + kMinTileElems * kBytesPerElem))
                                                    .data()})),
        return ge::GRAPH_FAILED);
    int64_t numTokensI64 = tilingData.numTokens;
    int64_t aivNumI64 = static_cast<int64_t>(tilingData.aivNum);
    uint32_t numTile = static_cast<uint32_t>((numTokensI64 + aivNumI64 - 1) / aivNumI64);
    uint32_t ubCap = static_cast<uint32_t>((budget - kSortLibFixedBytes) / kBytesPerElem);
    if (numTile < kMinTileElems) {
        numTile = kMinTileElems;
    }
    if (numTile > ubCap) {
        numTile = ubCap;
    }
    tilingData.sortNumTileData = numTile;
    tilingData.sortTileCount =
        static_cast<uint32_t>((numTokensI64 + static_cast<int64_t>(numTile) - 1) / static_cast<int64_t>(numTile));
    constexpr uint32_t kSortTmpHeadBytes = Mc2Kernel::SORT_TMP_HEAD_BYTES;
    constexpr uint32_t kSortTmpTailBytes = Mc2Kernel::SORT_TMP_TAIL_BYTES;
    constexpr uint32_t kSortTmpBytesPerGroup = Mc2Kernel::SORT_TMP_BYTES_PER_GROUP;
    constexpr uint32_t kSortTmpGroupTiles = Mc2Kernel::SORT_TMP_GROUP_TILES;
    uint32_t roundTile = (numTile + kSortTmpGroupTiles - 1U) / kSortTmpGroupTiles * kSortTmpGroupTiles;
    tilingData.sortTmpUbSize = kSortTmpHeadBytes + kSortTmpBytesPerGroup * roundTile + kSortTmpTailBytes;
    OP_LOGD(nodeName, "SortLib params: numTile=%u tileCount=%u tmpUb=%u budget=%llu", tilingData.sortNumTileData,
            tilingData.sortTileCount, tilingData.sortTmpUbSize, static_cast<unsigned long long>(budget));

    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 设置tiling数据
 */
static ge::graphStatus SetTilingData(const gert::TilingContext* context, EngramFetchTilingData& tilingData,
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
        OP_TILING_CHECK(SetTrainingSortLibTilingData(context, tilingData) != ge::GRAPH_SUCCESS,
                        OP_LOGE_WITHOUT_REPORT(nodeName, "SetTrainingSortLibTilingData failed."),
                        return ge::GRAPH_FAILED);
    }

    OP_LOGD(nodeName,
            "SetTilingData: numTokens=%ld, hiddenDim=%ld, numEntriesPerRank=%d, hiddenBytes=%ld, ubSize=%lu, "
            "rankSize=%u, numMaxTokensPerRank=%ld, totalRecv=%ld, commBufferSize=%ld, isTraining=%d",
            tilingData.numTokens, tilingData.hiddenDim, tilingData.numEntriesPerRank, tilingData.hiddenBytes,
            tilingData.ubSize, tilingData.rankSize, tilingData.numMaxTokensPerRank, tilingData.totalRecv,
            tilingData.commBufferSize, isTraining);
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 设置tiling key
 */
static void SetTilingKey(gert::TilingContext* context, bool isTraining, int64_t hybridMode)
{
    const char* nodeName = context->GetNodeName();
    bool hasSf = false;
    auto sfTableDesc = context->GetInputDesc(IN_SF_TABLE);
    auto sfTableShape = context->GetInputShape(IN_SF_TABLE);
    auto fetchedSfDesc = context->GetOutputDesc(OUT_FETCHED_SF);
    auto fetchedSfShape = context->GetOutputShape(OUT_FETCHED_SF);
    // hasSf 训练/推理统一判定: sf_table 与 fetched_sf 成对提供时为真。
    // 无 SF 时两者均为空占位 (1-D), fetched_sf 非 2D 使 hasSf 恒为假;
    // 训练的 sf_table 为本卡 SF 表地址 (1元 int64 张量), 推理为全量 SF 表。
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

/**
 * @brief 训练态 staging 段 workspace：displs/桶/计数/行暂存，并做数值安全防护
 */
static ge::graphStatus CalcTrainingStagingWorkSpace(const gert::TilingContext* context,
                                                    const EngramFetchTilingData& tilingData, int64_t& wsBeforeSort)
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
    // 数值安全防护：sf 分量非负、乘法不溢出，numSfPacks=0 为无 sf 合法场景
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
    OP_TILING_CHECK(tilingData.totalRecv < 0 || rowStride <= 0 || tilingData.totalRecv > INT64_MAX / rowStride,
                    REPORT_PREDEFINED_ERR_MSG(
                        "EZ1008", (std::vector<const char*>{"opName", "reason"}),
                        (std::vector<const char*>{
                            nodeName, CreateErrorMsg("token staging size overflow: totalRecv=%ld, rowStride=%ld",
                                                     tilingData.totalRecv, rowStride)
                                          .data()})),
                    return ge::GRAPH_FAILED);
    int64_t wsTokenStaging = tilingData.totalRecv * rowStride;
    OP_LOGD(nodeName, "token staging bytes = %ld, totalRecv=%ld, rowStride=%ld", wsTokenStaging, tilingData.totalRecv,
            rowStride);

    wsBeforeSort = wsSdispls + wsRdispls + wsSortedIndices + wsCounterScratch + wsPartialCounts + wsIndicesReadyFlag +
                   wsTokenStaging;

    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 训练态 SortLib 六段 workspace（与 kernel 侧 InitWorkspaceLayout 逐段一致）
 * @note 前段尺寸不保证 32B 对齐，与 kernel 一致在排序区前插入对齐 padding
 */
static ge::graphStatus CalcTrainingSortWorkSpace(const gert::TilingContext* context,
                                                 const EngramFetchTilingData& tilingData, int64_t wsBeforeSort,
                                                 int64_t& wsSortTotal)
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
    // radix 常量：workspace 契约，与 kernel / grad 侧同源（engram_rail_route.h）
    constexpr int64_t kRadixRounds = Mc2Kernel::SORT_RADIX_ROUNDS;
    constexpr int64_t kRadixBinNum = Mc2Kernel::SORT_RADIX_BIN_NUM;
    constexpr int64_t kRadixCountBytes = Mc2Kernel::SORT_RADIX_COUNT_BYTES;
    constexpr int64_t kRadixHistArrayNum = Mc2Kernel::SORT_RADIX_HIST_ARRAY_NUM;
    constexpr int64_t kRadixHistElemBytes = Mc2Kernel::SORT_RADIX_HIST_ELEM_BYTES;
    int64_t slSeg0 = AlignTo(kRadixBinNum * kRadixRounds * kRadixCountBytes, UB_ALIGN);
    int64_t slSeg1 = AlignTo(
        static_cast<int64_t>(tilingData.sortTileCount) * kRadixBinNum * kRadixRounds * kRadixCountBytes, UB_ALIGN);
    int64_t slSeg2 = AlignTo(numTokensI64 * kRadixCountBytes, UB_ALIGN);
    int64_t slSeg3 =
        kRadixHistArrayNum *
        AlignTo(static_cast<int64_t>(tilingData.sortTileCount) * kRadixBinNum * kRadixHistElemBytes, UB_ALIGN);
    int64_t slSeg4 = AlignTo(static_cast<int64_t>(tilingData.sortTileCount) * tilingData.sortNumTileData, UB_ALIGN);
    int64_t slSeg5 = AlignTo(numTokensI64 * kRadixCountBytes, UB_ALIGN);
    wsSortTotal = wsSortPad + slSeg0 + slSeg1 + slSeg2 + slSeg3 + slSeg4 + slSeg5;

    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 设置workspace大小
 */
static ge::graphStatus SetWorkSpace(gert::TilingContext* context, const EngramFetchTilingData& tilingData,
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
        wsTotal = ((wsTotal + WORKSPACE_ALIGN_2MB - 1) / WORKSPACE_ALIGN_2MB) * WORKSPACE_ALIGN_2MB;
        wsTotal += SYSTEM_NEED_WORKSPACE;
        workSpaces[0] = static_cast<size_t>(wsTotal);
    } else {
        workSpaces[0] = SYSTEM_NEED_WORKSPACE;
    }
    return ge::GRAPH_SUCCESS;
}

/*!
 * \brief host侧tiling实现 — EngramFetch 分轨模型
 */

// 分轨段：由老 tiling 入口 EngramFetchTilingFunc 转调（同文件下方）。

constexpr int64_t BUFFER_ALIGNMENT = 2 * 1024 * 1024;
// 分轨最少 v 核数。S/F/O 三组各 ≥1 只需 3；要求 ≥4 是为读池 / 生产者留 1 核余量（aiv=3 的 1/1/1 配置未验证）。
constexpr uint32_t MIN_AIV_NUM = 4U;

static const std::vector<ge::DataType> FETCH_DTYPE_LIST = {ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT,
                                                           ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2};

struct RailTopology {
    uint32_t ranksPerSupernode{0}; // 每超节点卡数（感知 attr）
    uint32_t supernodeCnt{0};      // 超节点数 = world/ranksPerSupernode（推导，含自己）
    uint32_t railCnt{0};           // 轨道对端数 = world/ranksPerSupernode − 1（推导）
    uint64_t winHead{0}; // (W+1)×32；W = ranksPerSupernode + world/ranksPerSupernode（写者槽 + epoch 槽）
    uint64_t areas{0};   // W = rail 格 world/ranksPerSupernode + owner 格 ranksPerSupernode（每族同构）
};

/// @brief 集群规模运行期推导：由感知数与 world 推导超节点数/轨道对端数/写者槽 W
/// @return RailTopology（与 kernel 侧 MakeRailTopo 同公式，零字面量）
static RailTopology DeriveRailTopology(uint32_t ranksPerSupernode, uint32_t world)
{
    RailTopology topo;
    topo.ranksPerSupernode = ranksPerSupernode;
    topo.supernodeCnt = (ranksPerSupernode > 0U) ? world / ranksPerSupernode : 0U;
    topo.railCnt = (topo.supernodeCnt > 0U) ? topo.supernodeCnt - 1U : 0U;
    topo.areas = static_cast<uint64_t>(topo.supernodeCnt) + ranksPerSupernode;
    topo.winHead = (topo.areas + 1ULL) * static_cast<uint64_t>(Mc2Kernel::STATE_OFFSET);
    return topo;
}

/// @brief commContext dtype/format/平铺元素数校验（分轨硬校验：头部标量 + node 表两张）
static ge::graphStatus CheckRailCommDtype(const gert::TilingContext* context)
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
    // 分轨硬校验：平铺 rail ctx（头部标量 + node 表两张，CTX_RAIL_ELEMS int32）——分发入口已查，此处兜底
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

/// @brief indices dtype 校验（int32）
static ge::graphStatus CheckRailIndicesDtype(const gert::TilingContext* context)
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

/// @brief localStorageAddr dtype 校验（1 元 int64 地址张量）
static ge::graphStatus CheckRailLocalStorageDtype(const gert::TilingContext* context)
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

/// @brief fetched dtype 校验（BF16/FP16/FLOAT/FLOAT8 族）
static ge::graphStatus CheckRailFetchedDtype(const gert::TilingContext* context)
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

/// @brief 四件计数输出 + num_recv 的 dtype 校验（全部 int32 ND）
static ge::graphStatus CheckRailInt32OutputDtype(const gert::TilingContext* context)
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

/// @brief 分轨段输入/输出 dtype/format 校验（commContext 平铺 rail int32、计数输出 int32 等）
static ge::graphStatus CheckRailTensorDataType(const gert::TilingContext* context)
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

/// @brief indices 维度校验并提取 numTokens
static ge::graphStatus CheckRailIndicesDim(const gert::TilingContext* context, int64_t& numTokens)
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

/// @brief fetched 维度校验并提取 hiddenDim
static ge::graphStatus CheckRailFetchedDim(const gert::TilingContext* context, int64_t numTokens, int64_t& hiddenDim)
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

/// @brief permOut 维度校验（dim0 == numTokens）
static ge::graphStatus CheckRailPermOutDim(const gert::TilingContext* context, int64_t numTokens)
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

/// @brief 分轨世界规则：world = send_counts_out.dim0/8（32B 槽距；反向读同一张张量同口径）
static ge::graphStatus CheckRailWorldFromSendCounts(const gert::TilingContext* context, uint32_t& worldSize,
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

/// @brief recvCountsOut 维度校验（dim0 == world）
static ge::graphStatus CheckRailRecvCountsDim(const gert::TilingContext* context, int64_t world)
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

/// @brief recvLocalEntryOut 维度校验并提取 totalRecv
static ge::graphStatus CheckRailRecvLocalEntryDim(const gert::TilingContext* context, int64_t& totalRecv)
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
    OP_TILING_CHECK(totalRecv < 0,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "recvLocalEntryOut",
                                              (std::string("dim0=") + std::to_string(totalRecv)).c_str(), ">= 0"),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

/// @brief numRecvOut 维度校验（1D 单元素）
static ge::graphStatus CheckRailNumRecvDim(const gert::TilingContext* context)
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

/// @brief SF 成对校验：fetchedSf 2D (T, sfPacks) 与 sfTable 1 元 int64 地址张量成对出现
static ge::graphStatus CheckRailSfPairDim(const gert::TilingContext* context, int64_t numTokens, int64_t& numSfPacks)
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

/// @brief 分轨段 shape 校验并提取关键规模（numTokens/worldSize/totalRecv/hiddenDim/numSfPacks）
static ge::graphStatus CheckRailTensorDim(const gert::TilingContext* context, int64_t& numTokens, uint32_t& worldSize,
                                          int64_t& totalRecv, int64_t& hiddenDim, int64_t& numSfPacks)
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
    OP_TILING_CHECK(CheckRailRecvLocalEntryDim(context, totalRecv) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckRailRecvLocalEntryDim failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRailNumRecvDim(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckRailNumRecvDim failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRailSfPairDim(context, numTokens, numSfPacks) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckRailSfPairDim failed."), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

/// @brief 分轨段基础 attr 校验：entry 空间、commBufferSize、with_grad
static ge::graphStatus CheckRailBasicAttrs(const gert::TilingContext* context)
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

/// @brief 感知 attr ranks_per_supernode 校验（host HCCL topo 感知自动填入，非用户输入）
/// @note 分轨模型唯一拓扑事实——超节点数=world÷ranksPerSupernode、轨道对端数=world÷ranksPerSupernode−1 全推导
static ge::graphStatus CheckRailRanksPerSupernode(const gert::TilingContext* context, int64_t& ranksPerSupernode)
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

/// @brief world（send_counts_out.dim0/8）与 ranks_per_supernode 一致性校验并推导拓扑
static ge::graphStatus CheckRailWorldTopology(const gert::TilingContext* context, int64_t ranksPerSupernode,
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
    // rail ctx node 表轨道段容量上限：超节点数 world/ranksPerSupernode ≤ MAX_SN_DOMAIN
    OP_TILING_CHECK(
        static_cast<int64_t>(worldFromShape) / ranksPerSupernode > static_cast<int64_t>(Mc2Kernel::MAX_SN_DOMAIN),
        OP_LOGE_FOR_INVALID_VALUE(nodeName, "supernode_count",
                                  std::to_string(static_cast<int64_t>(worldFromShape) / ranksPerSupernode).c_str(),
                                  (std::string("(0, ") + std::to_string(Mc2Kernel::MAX_SN_DOMAIN) +
                                   "] (rail ctx node table rail-segment limit)")
                                      .c_str()),
        return ge::GRAPH_FAILED);
    // 判据：world ≥ ranksPerSupernode（world == ranksPerSupernode 单超节点全直连走老模板；
    // world < ranksPerSupernode 是 attr/shape 不一致）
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

/// @brief 分轨段 attr 校验并推导拓扑
/// @note with_grad 必须为 1；ranks_per_supernode 须 (0, 1024] 且整除 world；超节点数须 <= 2048
static ge::graphStatus CheckRailAttrs(const gert::TilingContext* context, RailTopology& topoAttr)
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

// ─────────────────────── 平台信息 ───────────────────────

/// @brief 平台信息落表：AIV 核数、blockDim、UB 预算（分轨要求 AIV >= 4，三组各 >= 1）
static ge::graphStatus SetRailPlatformInfo(gert::TilingContext* context, EngramFetchTilingData& tilingData)
{
    const char* nodeName = context->GetNodeName();

    auto platformInfo = context->GetPlatformInfo();
    OPS_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    // 分轨硬要求：三组并发（S/F/O 常驻消费），至少 4 个 v 核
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

    // 训练模式 kernel 内借用 SortLib（SIMT）做输入排序，须预留 SIMT dcache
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

/// @brief 分轨 tilingData 计算中间量（拓扑/行距/WIN 预算/UB 分段）
struct RailTilingCtx {
    RailTopology topo;
    int64_t sfBytes{0};
    int64_t rowStrideReq{0};
    int64_t rowStrideResp{0};
    int64_t headBudget{0};
    int64_t perDestBytes{0};
    int64_t nFit{0};
    uint32_t rowBlockBytes{0};
    uint32_t statusBytes{0};
    uint32_t tempBytes{0};
    uint32_t indicesBytes{0};
    uint32_t flowBytes{0};
};

/// @brief 基础规模字段落表 + entry id 空间校验 + hiddenBytes
static ge::graphStatus SetRailBaseTilingData(const gert::TilingContext* context, EngramFetchTilingData& tilingData,
                                             int64_t numTokens, uint32_t worldSize, int64_t totalRecv,
                                             int64_t hiddenDim, int64_t numSfPacks)
{
    const char* nodeName = context->GetNodeName();
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    tilingData.numTokens = numTokens;
    tilingData.rankSize = worldSize; // 分轨语义：world
    tilingData.totalRecv = totalRecv;
    tilingData.hiddenDim = hiddenDim;
    // 全局单卡请求数上限（流式生产池 cat 区上界；缺省退化为 cap，与 kernel 同式）
    auto numMaxTokensPerRankPtr = attrs->GetAttrPointer<int64_t>(ATTR_NUM_MAX_TOKENS_PER_RANK);
    tilingData.numMaxTokensPerRank =
        (numMaxTokensPerRankPtr != nullptr && *numMaxTokensPerRankPtr > 0) ? *numMaxTokensPerRankPtr : totalRecv;
    tilingData.sfTableRows = 0;
    tilingData.numSfPacks = numSfPacks;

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

/// @brief SF 行宽与 commBufferSize 落表 + 分轨拓扑
static ge::graphStatus SetRailSfTilingData(const gert::TilingContext* context, EngramFetchTilingData& tilingData,
                                           int64_t numSfPacks, const RailTopology& topo)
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

/// @brief 行距：req 族恒 32B，resp 族按 hiddenBytes+sf 对齐到 32B
static ge::graphStatus CalcRailRowStride(const gert::TilingContext* context, const EngramFetchTilingData& tilingData,
                                         int64_t numSfPacks, RailTilingCtx& ctx)
{
    const char* nodeName = context->GetNodeName();

    // sfOff 对齐保证 S 拼块 UB 侧恒 32B 对齐
    ctx.sfBytes = numSfPacks * tilingData.sfElemSize;
    const int64_t sfOff = AlignTo(tilingData.hiddenBytes, Mc2Kernel::UB_ALIGN);
    ctx.rowStrideReq = Mc2Kernel::UB_ALIGN; // P_req = 32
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

/// @brief WIN 预算：头部预算 + 每目的字节数 + N 反解（commBufferSize 分满）
static ge::graphStatus CheckRailWinBudget(const gert::TilingContext* context, const EngramFetchTilingData& tilingData,
                                          RailTilingCtx& ctx)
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

/// @brief 批行数(族)：blockLen 为 uint16，满批 65536B 会截断为 0，故按 MAX_BLOCK_LEN_BYTES 预算拆分
static ge::graphStatus SetRailBatchRows(const gert::TilingContext* context, EngramFetchTilingData& tilingData,
                                        const RailTilingCtx& ctx)
{
    const char* nodeName = context->GetNodeName();

    // 批行数(族) = min(MAX_BLOCK_LEN_BYTES÷P(族), N÷2)；块预算与 kernel 同源（engram_rail_route.h）
    constexpr int64_t BATCH_BLOCK_BYTES = static_cast<int64_t>(Mc2Kernel::MAX_BLOCK_LEN_BYTES);
    // 硬拒绝超批块预算的行距（单行超预算无法按批块搬运）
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

/// @brief 常驻 UB 分段字节数（行块/状态/临时/索引/流状态）
static void CalcRailUbSegments(const EngramFetchTilingData& tilingData, RailTilingCtx& ctx)
{
    ctx.rowBlockBytes =
        static_cast<uint32_t>(std::max<uint64_t>(static_cast<uint64_t>(tilingData.batchRowsReq) * ctx.rowStrideReq,
                                                 static_cast<uint64_t>(tilingData.batchRowsResp) * ctx.rowStrideResp));
    ctx.statusBytes = static_cast<uint32_t>(
        AlignTo(Mc2Kernel::RAIL_STATUS_SLOT_NUM * Mc2Kernel::STATE_OFFSET +
                    static_cast<int64_t>(tilingData.aivNum) * Mc2Kernel::RAIL_STATUS_PER_CORE_BYTES,
                Mc2Kernel::UB_ALIGN));
    uint32_t coreArrayBytes = static_cast<uint32_t>(
        AlignTo(AlignTo(static_cast<int64_t>(tilingData.aivNum) * sizeof(int32_t), Mc2Kernel::UB_ALIGN) +
                    static_cast<int64_t>(tilingData.aivNum) * sizeof(int32_t),
                Mc2Kernel::UB_ALIGN));
    ctx.tempBytes = ctx.statusBytes;
    if (ctx.tempBytes < Mc2Kernel::ENTRY_BATCH_CAP * sizeof(int32_t)) {
        ctx.tempBytes = Mc2Kernel::ENTRY_BATCH_CAP * sizeof(int32_t);
    }
    if (ctx.tempBytes < coreArrayBytes) {
        ctx.tempBytes = coreArrayBytes;
    }
    ctx.indicesBytes = Mc2Kernel::IDX_BUF_BYTES;
    // F 组流状态：每槽滚动 staged + 已发布 published（各 ranksPerSupernode 个 int32）；
    // S 组流状态：7×名下目的 + 2×名下目的×fCoreCnt（drainedLocal/ackedLocal 双块）int32
    ctx.flowBytes = static_cast<uint32_t>(
        AlignTo(2LL * static_cast<int64_t>(ctx.topo.ranksPerSupernode) * sizeof(int32_t), Mc2Kernel::UB_ALIGN));
}

/// @brief 常驻 UB 预算账本校验（WinLocalCopy ping/pong 与 SortLib 分时复用，由 ubSize 总量兜底）
static ge::graphStatus CheckRailUbBudget(const gert::TilingContext* context, const EngramFetchTilingData& tilingData,
                                         const RailTilingCtx& ctx)
{
    const char* nodeName = context->GetNodeName();

    uint32_t sDests = ctx.topo.ranksPerSupernode + ctx.topo.supernodeCnt;
    uint32_t sCnt = (tilingData.sendCoreCnt > 0U) ? tilingData.sendCoreCnt : 1U;
    uint32_t fCnt = (tilingData.fwdCoreCnt > 0U) ? tilingData.fwdCoreCnt : 1U;
    uint32_t myDests = (sDests + sCnt - 1U) / sCnt;
    uint64_t sFlowInts = (SFLOW_SEG_LOCAL_CNT + 1ULL) * myDests + SFLOW_SEG_DOUBLED_BLOCKS * myDests * fCnt;
    uint32_t sFlowBytes =
        static_cast<uint32_t>(AlignTo(static_cast<int64_t>(sFlowInts) * sizeof(int32_t), Mc2Kernel::UB_ALIGN));
    const uint64_t creditSpinBytes = Mc2Kernel::UB_ALIGN;  // 信用读自旋格
    const uint64_t cursorBytes = 2U * Mc2Kernel::UB_ALIGN; // 游标
    constexpr uint64_t producerBufBytes = 8U * 1024U;      // 流式生产者 bank（kernel producerBuf_）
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

/// @brief SortLib 参数：numTileData/tileCount/tmpUbSize（UB 预算内取整）
static ge::graphStatus SetRailSortLibTilingData(const gert::TilingContext* context, EngramFetchTilingData& tilingData)
{
    const char* nodeName = context->GetNodeName();

    constexpr uint64_t kSortLibFixedBytes = Mc2Kernel::SORT_LIB_FIXED_BYTES;
    constexpr uint64_t kMinTileElems = SORT_MIN_TILE_ELEMS;
    constexpr uint64_t kBytesPerElem = Mc2Kernel::SORT_BYTES_PER_ELEM;
    uint64_t budget = tilingData.ubSize;
    OP_TILING_CHECK(
        budget < kSortLibFixedBytes + kMinTileElems * kBytesPerElem,
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{
                nodeName, CreateErrorMsg("SortLib UB budget too small: ubSize=%llu, need>=%llu", tilingData.ubSize,
                                         kSortLibFixedBytes + kMinTileElems * kBytesPerElem)
                              .data()})),
        return ge::GRAPH_FAILED);
    int64_t numTokensI64 = tilingData.numTokens;
    int64_t aivNumI64 = static_cast<int64_t>(tilingData.aivNum);
    uint32_t numTile = static_cast<uint32_t>((numTokensI64 + aivNumI64 - 1) / aivNumI64);
    uint32_t ubCap = static_cast<uint32_t>((budget - kSortLibFixedBytes) / kBytesPerElem);
    if (numTile < kMinTileElems) {
        numTile = kMinTileElems;
    }
    if (numTile > ubCap) {
        numTile = ubCap;
    }
    tilingData.sortNumTileData = numTile;
    tilingData.sortTileCount =
        static_cast<uint32_t>((numTokensI64 + static_cast<int64_t>(numTile) - 1) / static_cast<int64_t>(numTile));
    constexpr uint32_t kSortTmpHeadBytes = Mc2Kernel::SORT_TMP_HEAD_BYTES;
    constexpr uint32_t kSortTmpTailBytes = Mc2Kernel::SORT_TMP_TAIL_BYTES;
    constexpr uint32_t kSortTmpBytesPerGroup = Mc2Kernel::SORT_TMP_BYTES_PER_GROUP;
    constexpr uint32_t kSortTmpGroupTiles = Mc2Kernel::SORT_TMP_GROUP_TILES;
    uint32_t roundTile = (numTile + kSortTmpGroupTiles - 1U) / kSortTmpGroupTiles * kSortTmpGroupTiles;
    tilingData.sortTmpUbSize = kSortTmpHeadBytes + kSortTmpBytesPerGroup * roundTile + kSortTmpTailBytes;

    return ge::GRAPH_SUCCESS;
}

/// @brief F 暂存环容量倍率：S 惰性 drain/ack 的在途深度（未 ack 行数 ≤ mult×批行数）。
///       总量预算内取大（mult 越大 drain 摊得越薄）；上限 4、下限 2——
///       fCoreCnt×slots×mult×ringStride 超 512MB 预算逐级降到 2
static void SetRailRelayRingMult(EngramFetchTilingData& tilingData, const RailTilingCtx& ctx)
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

/// @brief 分轨 tilingData 落表：拓扑、行距、N 反解、批行数、SortLib 参数、UB 预算校验
/// @note 行距：req 族恒 32B，resp 族按 hiddenBytes+sf 对齐到 32B；
///       N 反解把 commBufferSize 分满，批行数按 MAX_BLOCK_LEN_BYTES 预算（blockLen 为 uint16）
static ge::graphStatus SetRailTilingData(const gert::TilingContext* context, EngramFetchTilingData& tilingData,
                                         const RailTopology& topoArg, int64_t numTokens, uint32_t worldSize,
                                         int64_t totalRecv, int64_t hiddenDim, int64_t numSfPacks)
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
    OP_TILING_CHECK(SetRailSortLibTilingData(context, tilingData) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "SetRailSortLibTilingData failed."), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

/// @brief 分轨 workspace 计算中间量（规模/几何）
struct RailWorkspaceCtx {
    int64_t numTokens{0};
    int64_t world{0};
    uint32_t aivNum{1U};
    int64_t cap{0};
    int64_t slots{0};
    int64_t ringStride{0};
    // 拓扑两元组只在此推导一次（DeriveRailTopology 内判空），下游各段统一引用，避免裸除 / 判空口径不一
    int64_t ranksPerSupernode{0}; // 每超节点卡数 C
    int64_t supernodeCnt{0};      // 超节点数 = world / C
};

/// @brief 分轨 workspace 几何量推导与溢出校验
static ge::graphStatus PrepareRailWorkspace(const gert::TilingContext* context, const EngramFetchTilingData& tilingData,
                                            RailWorkspaceCtx& ws)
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
    ws.slots = static_cast<int64_t>(topo.ranksPerSupernode); // F 暂存环仅 owner 槽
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

/// @brief ①-⑬ 分轨 workspace 分段字节数合计
static int64_t CalcRailWorkspaceSegs(const EngramFetchTilingData& tilingData, const RailWorkspaceCtx& ws)
{
    const int64_t world = ws.world;
    const int64_t numTokens = ws.numTokens;
    const uint32_t aivNum = ws.aivNum;
    const int64_t cap = ws.cap;
    const int64_t slots = ws.slots;
    const int64_t ringStride = ws.ringStride;
    const int64_t ranksPerSupernode = ws.ranksPerSupernode;
    const int64_t supernodeCnt = ws.supernodeCnt;

    // ① sortedIndices：SortLib 产物（按 entry 升序）
    int64_t wsSortedIndices = AlignTo(numTokens * Mc2Kernel::RAIL_I32_BYTES, Mc2Kernel::UB_ALIGN);
    // ② srcSorted/token：recv_local_entry 每行位的来源 src 与请求方 token 伴随
    //    （B2 S 取 dst，RESP 头回带 token 解除行序约束）
    int64_t wsSrcSorted = AlignTo(cap * Mc2Kernel::RAIL_I32_BYTES, Mc2Kernel::UB_ALIGN);
    int64_t wsRecvToken = AlignTo(cap * Mc2Kernel::RAIL_I32_BYTES, Mc2Kernel::UB_ALIGN);
    // ③ 桶表：头部(taskCount+每核段数) + 核条带(段(dst,start,cnt)×3 int32) + 任务表((kind,dst,start,cnt)×4)
    //    条带容量 = max(T, world)/核 + 2（B1 按 owner 切段、B2 按 world 切片出非零源条带）
    int64_t stripCap = (numTokens > world ? numTokens : world) / aivNum + 2;
    int64_t wsBucketSeg = AlignTo((1 + aivNum) * Mc2Kernel::RAIL_I32_BYTES, Mc2Kernel::UB_ALIGN) +
                          static_cast<int64_t>(aivNum) * stripCap * Mc2Kernel::RAIL_STRIP_ENT_BYTES +
                          (numTokens + aivNum) * Mc2Kernel::RAIL_TASK_ENT_BYTES;
    wsBucketSeg = AlignTo(wsBucketSeg, Mc2Kernel::UB_ALIGN);
    // ④ F 暂存环（两族分时复用）：fCoreCnt × ranksPerSupernode 槽 × mult×ringStride——每 (F核,owner槽)
    //    私有环格（SPSC：F 备行/属主 S 核发走；mult = 惰性 drain 在途深度，背压 = staged−acked < mult×批行数）
    const uint32_t relayRingMult = (tilingData.relayRingMult >= Mc2Kernel::RELAY_RING_MULT_MIN) ?
                                       tilingData.relayRingMult :
                                       Mc2Kernel::RELAY_RING_MULT_MIN;
    int64_t wsRelay = static_cast<int64_t>(tilingData.fwdCoreCnt) * slots * relayRingMult * ringStride;
    // ⑤ relay 三表 + B2 并行消费游标：staged/drained/eof 各 align32(fCoreCnt×ranksPerSupernode×4)
    int64_t relayCtlBytes =
        AlignTo(static_cast<int64_t>(tilingData.fwdCoreCnt) * slots * sizeof(int32_t), Mc2Kernel::UB_ALIGN);
    int64_t wsRelayCtl = Mc2Kernel::RAIL_RELAY_CTL_TABLES * relayCtlBytes; // staged / drained / eof 三表
    int64_t wsParallelRead =
        AlignTo(static_cast<int64_t>(tilingData.fwdCoreCnt) * sizeof(int32_t), Mc2Kernel::UB_ALIGN);
    // B2 owner 区并行消费游标（O 分组；aivNum 上界，与 relay 三表同段清零）
    wsParallelRead += AlignTo(static_cast<int64_t>(aivNum) * sizeof(int32_t), Mc2Kernel::UB_ALIGN);
    // ⑥ S 拼块 GM 暂存：行块经此转 WriteNbi（每 S 核 4 槽流水；两子阶段分时复用）——4 与 kernel
    //    S_STAGE_SLOTS 同步
    int64_t wsSStage = static_cast<int64_t>(tilingData.sendCoreCnt) * Mc2Kernel::S_STAGE_SLOTS * ringStride;
    // ⑥' B2 rail 生产块池 + 就绪位：与 kernel railPoolBlocks_ 同式（ceil(numTokens/batch)+超节点数，
    //     256MB 预算钳制；池不足时 kernel 回退单核拼发，workspace 仍按钳制值保留）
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
    // ⑦ 收集数组：aivNum × collectCap × 32B 扁平行（= req 行距；B1 run 级整拷；C1 两遍散射输入）。
    //    collectCap = 本卡请求行总数 cap（各 rank T 可不同，不能按本卡 numTokens 推界；与 kernel 同式）
    const int64_t collectCap = (cap > 0) ? cap : 1;
    int64_t wsCollect = AlignTo(static_cast<int64_t>(aivNum) * collectCap * Mc2Kernel::UB_ALIGN, Mc2Kernel::UB_ALIGN);
    // ⑦' 切片直方图/基址表：aivNum × world × 4B（两遍散射；world > 1024 时 kernel 走回退路径不用本表，
    //     但 workspace 按上界分配保持布局一致）
    int64_t wsHistBase = AlignTo(static_cast<int64_t>(aivNum) * world * sizeof(int32_t), Mc2Kernel::UB_ALIGN);
    // ⑧ srcArrive：world×4B（B1 每源到达 / C1 fill / B2 每源响应计数——分时复用）
    int64_t wsSrcArrive = AlignTo(world * sizeof(int32_t), Mc2Kernel::UB_ALIGN);
    // ⑨ 双前缀表：recvPrefix(rdispls)/sendPrefix(sdispls)，各含 [world] 总量位
    int64_t wsRecvPrefix = AlignTo((world + 1) * sizeof(int32_t), Mc2Kernel::UB_ALIGN);
    int64_t wsSendPrefix = AlignTo((world + 1) * sizeof(int32_t), Mc2Kernel::UB_ALIGN);
    // ⑩ counterScratch：barrier 通告/收尾写暂存格（每核独占 32B）+ S 信用读每目的独占格
    //    [sendCoreCnt][ceil(dests/sendCoreCnt)]×32B（持久信用：每目的独占格，在途读跨目的不互踩）
    uint32_t sCoreCnt = (tilingData.sendCoreCnt > 0U) ? tilingData.sendCoreCnt : 1U;
    uint32_t railDests = static_cast<uint32_t>(supernodeCnt + ranksPerSupernode); // 轨道格 + owner 格 = W
    uint32_t maxSDests = (railDests + sCoreCnt - 1U) / sCoreCnt;
    int64_t wsCounterScratch = static_cast<int64_t>(aivNum) * Mc2Kernel::UB_ALIGN +
                               static_cast<int64_t>(sCoreCnt) * static_cast<int64_t>(maxSDests) * Mc2Kernel::UB_ALIGN;
    // ⑪ 前缀两遍 scratch（segCount / coreStart，各 [aiv]×4B 对齐）
    const int64_t coreArrayAligned = AlignTo(static_cast<int64_t>(aivNum) * sizeof(int32_t), Mc2Kernel::UB_ALIGN);
    const int64_t wsSegCount = coreArrayAligned;
    const int64_t wsCoreStart = coreArrayAligned;
    // ⑬ B2 流式生产池：cat 分区（intra(ranksPerSupernode-1) + 远端轨道(snCnt-1)），区槽交织 slot = k×P + p；
    //     控制段 [collLive(aiv)][collDone(aiv)][fin P×cats][done P] + 池就绪位 + 池块区（与 kernel 同式）
    //     与 kernel FinalizeStageRing 同式——P/区宽按 tiling 落表组数推导（不一致 kernel 回退任务表路径）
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
        constexpr int64_t producerCap = Mc2Kernel::PRODUCER_CAP;          // 生产者数上限（与 kernel 同源）
        constexpr int64_t producerBufInts = Mc2Kernel::PRODUCER_BUF_INTS; // 生产者私有 UB（int32 个数）
        constexpr int64_t producerBufMargin = Mc2Kernel::PRODUCER_BUF_MARGIN;
        int64_t producerCnt = (producerCandidateCnt > producerCap) ? producerCap : producerCandidateCnt;
        const int64_t batch = (tilingData.batchRowsResp > 0U) ? static_cast<int64_t>(tilingData.batchRowsResp) : 1;
        // 与 kernel CatMaxFlushes 同式：单生产者发射次数 = cat 行均摊 + chunk 轮转量化松弛（128 行 × 承载段数）
        constexpr int64_t waveChunkRows = Mc2Kernel::WAVE_CHUNK_ROWS;
        int64_t boundBlocks = 0;
        if (producerCnt > 0 && cats > 0) {
            // 生产者 bank 容量（与 kernel BankCap 同式）：bank 满即发射，发射次数按 BankCap 计
            int64_t flushRows = (producerBufInts - Mc2Kernel::PRODUCER_CTL_ARRAYS * cats - aivNum - producerBufMargin) /
                                (Mc2Kernel::PRODUCER_BANK_ARRAYS * cats);
            if (flushRows > batch) {
                flushRows = batch;
            }
            if (flushRows < 1) {
                flushRows = 1;
            }
            // cat 行数严格上界（与 kernel CatMaxFlushes 同式）：池行为对端请求本卡的 resp 行，
            // 超内 cat ≤ maxTokensPerRank、跨超 cat ≤ ranksPerSupernode×maxTokensPerRank，均不超过 cap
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
        // 与 kernel 控制段布局同式：[collLive/collDone(aiv)] + P × [fin(cats) | done | earlyDone]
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

/// @brief ⑭ SortLib 六段 workspace（numTokens 规模；与 kernel InitWorkspaceLayout 逐段一致）
static int64_t CalcRailSortWorkspace(const EngramFetchTilingData& tilingData, int64_t numTokens)
{
    constexpr int64_t kRadixRounds = Mc2Kernel::SORT_RADIX_ROUNDS;
    constexpr int64_t kRadixBinNum = Mc2Kernel::SORT_RADIX_BIN_NUM;
    constexpr int64_t kRadixCountBytes = Mc2Kernel::SORT_RADIX_COUNT_BYTES;
    constexpr int64_t kRadixHistElemBytes = Mc2Kernel::SORT_RADIX_HIST_ELEM_BYTES;
    constexpr int64_t kRadixHistArrayNum = Mc2Kernel::SORT_RADIX_HIST_ARRAY_NUM;
    int64_t slSeg0 = AlignTo(kRadixBinNum * kRadixRounds * kRadixCountBytes, Mc2Kernel::UB_ALIGN);
    int64_t slSeg1 =
        AlignTo(static_cast<int64_t>(tilingData.sortTileCount) * kRadixBinNum * kRadixRounds * kRadixCountBytes,
                Mc2Kernel::UB_ALIGN);
    int64_t slSeg2 = AlignTo(numTokens * kRadixCountBytes, Mc2Kernel::UB_ALIGN);
    int64_t slSeg3 = kRadixHistArrayNum *
                     AlignTo(static_cast<int64_t>(tilingData.sortTileCount) * kRadixBinNum * kRadixHistElemBytes,
                             Mc2Kernel::UB_ALIGN);
    int64_t slSeg4 =
        AlignTo(static_cast<int64_t>(tilingData.sortTileCount) * tilingData.sortNumTileData, Mc2Kernel::UB_ALIGN);
    int64_t slSeg5 = AlignTo(numTokens * kRadixCountBytes, Mc2Kernel::UB_ALIGN);

    return slSeg0 + slSeg1 + slSeg2 + slSeg3 + slSeg4 + slSeg5;
}

/// @brief 分轨 workspace 尺寸计算（与 kernel CalcWorkSpaceOffset 逐段一致）
static ge::graphStatus SetRailWorkSpace(gert::TilingContext* context, const EngramFetchTilingData& tilingData)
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

/// @brief 三组核数（S:F:O ≈ 1:2:2 查表；tiling 落表、kernel 校验兜底）
static ge::graphStatus SplitRailCoreCnt(EngramFetchTilingData& tilingData, const char* nodeName)
{
    // S/F/O 三组核配比查表：aiv 按档取整定配比（O=余量），低档按 1:2:2 比例兜底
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

/// @brief tilingKey：train×rail×hasSf 组合——框架按 TPL 列表实例化分轨 kernel 模板参数
/// （mode=3 训练 rail；mode=2 为推理 rail（PR #15511），tiling 按 isTraining 分流）
static void SetRailAlignedTilingKey(gert::TilingContext* context)
{
    bool hasSf = false;
    auto fetchedSfDesc = context->GetOutputDesc(OUT_FETCHED_SF);
    auto fetchedSfShape = context->GetOutputShape(OUT_FETCHED_SF);
    hasSf = fetchedSfDesc != nullptr && fetchedSfShape != nullptr &&
            fetchedSfShape->GetStorageShape().GetDimNum() == DIM_TWO && fetchedSfShape->GetStorageShape().GetDim(1) > 0;
    const uint64_t tilingKey = GET_TPL_TILING_KEY(ENGRAM_FETCH_TRAIN_RAIL_MODE, hasSf);
    context->SetTilingKey(tilingKey);
}

/// @brief EngramFetch 分轨模型 tiling 主入口
ge::graphStatus EngramFetchRailAlignedTilingFunc(gert::TilingContext* context)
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

/**
 * @brief 解析tiling attr：训练态标记与hybrid_mode
 */
static void ParseEngramFetchAttrs(const gert::TilingContext* context, bool& isTraining, int64_t& hybridMode)
{
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        auto withGradPtr = attrs->GetAttrPointer<int64_t>(ATTR_WITH_GRAD);
        if (withGradPtr != nullptr && *withGradPtr != 0) {
            isTraining = true;
        }
        auto hybridModePtr = attrs->GetAttrPointer<int64_t>(ATTR_HYBRID_MODE);
        if (hybridModePtr != nullptr) {
            hybridMode = *hybridModePtr;
        }
    }
}

/**
 * @brief 训练态分轨建链判定：world > ranks_per_supernode 且建链产物为平铺 rail ctx 时选中 rail-aligned
 * @param railAligned 输出：是否应转入rail-aligned tiling
 */
static ge::graphStatus ResolveEngramFetchRailAligned(const gert::TilingContext* context, bool isTraining,
                                                     bool& railAligned)
{
    if (!isTraining) {
        return ge::GRAPH_SUCCESS;
    }
    const char* nodeName = context->GetNodeName();
    auto attrs = context->GetAttrs();
    OP_TILING_CHECK(attrs == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "attrs"), return ge::GRAPH_FAILED);
    constexpr int64_t dispatchDefaultRanksPerSupernode = 128;
    auto ranksPerSupernodePtr = attrs->GetAttrPointer<int64_t>(ATTR_RANKS_PER_SUPERNODE);
    const bool attrSensed = ranksPerSupernodePtr != nullptr && *ranksPerSupernodePtr > 0 &&
                            *ranksPerSupernodePtr <= static_cast<int64_t>(Mc2Kernel::MAX_QP_SIZE);
    const int64_t ranksPerSupernode = attrSensed ? *ranksPerSupernodePtr : dispatchDefaultRanksPerSupernode;
    const gert::StorageShape* railCtxShape = context->GetInputShape(IN_COMM_CONTEXT);
    OP_TILING_CHECK(railCtxShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "commContext"),
                    return ge::GRAPH_FAILED);
    int64_t railCtxElems = railCtxShape->GetStorageShape().GetDim(0);
    const gert::StorageShape* railSendShape = context->GetOutputShape(OUT_SEND_COUNTS);
    OP_TILING_CHECK(railSendShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "sendCountsOut"),
                    return ge::GRAPH_FAILED);
    int64_t railSendDim0 = railSendShape->GetStorageShape().GetDim(0);
    int64_t railWorld = (railSendDim0 > 0 && railSendDim0 % SEND_COUNTS_ALIGN_FACTOR == 0) ?
                            railSendDim0 / SEND_COUNTS_ALIGN_FACTOR :
                            -1;
    if (railWorld > ranksPerSupernode && railCtxElems == Mc2Kernel::CTX_RAIL_ELEMS) {
        // 轨道分支：world > ranksPerSupernode（跨超节点轨道腿存在）且建链产物为平铺 rail ctx
        OP_LOGI(nodeName, "Enter rail-aligned tiling func, world=%lld, ranksPerSupernode=%lld.", railWorld,
                ranksPerSupernode);
        railAligned = true;
        return ge::GRAPH_SUCCESS;
    }
    OP_TILING_CHECK(railWorld > ranksPerSupernode && railCtxElems != Mc2Kernel::CTX_RAIL_ELEMS && railCtxElems != 0 &&
                        (attrSensed || railCtxElems != Mc2Kernel::CTX_LEGACY_ELEMS),
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        nodeName, "comm_context", std::to_string(railCtxElems).c_str(),
                        (std::string("world=") + std::to_string(railWorld) +
                         " (>ranks_per_supernode=" + std::to_string(ranksPerSupernode) + ") requires flat rail ctx " +
                         std::to_string(Mc2Kernel::CTX_RAIL_ELEMS) +
                         " int32; rebuild ElasticBuffer under rail-aligned link setup (allow_hybrid_mode=True)")
                            .c_str()),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 张量/属性/SF张量/训练参数校验
 */
static ge::graphStatus CheckEngramFetchTensorsAndAttrs(const gert::TilingContext* context, bool isTraining,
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

/**
 * @brief engram_fetch算子的tiling函数
 */
static ge::graphStatus EngramFetchTilingFunc(gert::TilingContext* context)
{
    const char* nodeName = (context != nullptr) ? context->GetNodeName() : "engram_fetch";
    OP_TILING_CHECK(context == nullptr,
                    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                              (std::vector<const char*>{nodeName, "failed to get tiling context."})),
                    return ge::GRAPH_FAILED);
    // nodeName 为空时不可作为 OP_LOGE_WITH_INVALID_INPUT 的 entityName 实参（宏内 std::string(nullptr) 为
    // UB），用入口字面量兜底
    OP_TILING_CHECK(nodeName == nullptr, OP_LOGE_WITH_INVALID_INPUT("engram_fetch_tiling", "nodeName"),
                    return ge::GRAPH_FAILED);

    OP_LOGI(nodeName, "Enter tiling check func.");

    EngramFetchTilingData* tilingData = context->GetTilingData<EngramFetchTilingData>();
    OP_TILING_CHECK(tilingData == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "tilingData"), return ge::GRAPH_FAILED);

    bool isTraining = false;
    int64_t hybridMode = 0;
    ParseEngramFetchAttrs(context, isTraining, hybridMode);
    OP_TILING_CHECK(hybridMode != 0 && hybridMode != RAIL_MODE_ALIGNED,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(nodeName, "hybrid_mode", std::to_string(hybridMode).c_str(),
                                                          "supported values: 0 (disabled) or 1 (rail-aligned)"),
                    return ge::GRAPH_FAILED);

    bool railAligned = false;
    OP_TILING_CHECK(ResolveEngramFetchRailAligned(context, isTraining, railAligned) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "ResolveEngramFetchRailAligned failed."), return ge::GRAPH_FAILED);
    if (railAligned) {
        return EngramFetchRailAlignedTilingFunc(context);
    }

    int64_t numTokens = 0;
    OP_TILING_CHECK(CheckEngramFetchTensorsAndAttrs(context, isTraining, numTokens) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CheckEngramFetchTensorsAndAttrs failed."),
                    return ge::GRAPH_FAILED);

    // 3. platform info
    OP_TILING_CHECK(SetPlatformInfo(context, *tilingData, isTraining) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "set platform info failed."), return ge::GRAPH_FAILED);

    if (isTraining) {
        auto schedRet = context->SetScheduleMode(1);
        OP_TILING_CHECK(schedRet != ge::GRAPH_SUCCESS,
                        REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                                  (std::vector<const char*>{nodeName, "SetScheduleMode(1) failed"})),
                        return ge::GRAPH_FAILED);
    }

    // 4. set tiling data
    OP_TILING_CHECK(SetTilingData(context, *tilingData, numTokens, isTraining) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "set tiling data failed."), return ge::GRAPH_FAILED);

    // 5. set tiling key
    SetTilingKey(context, isTraining, hybridMode);

    // 6. set workspace
    OP_TILING_CHECK(SetWorkSpace(context, *tilingData, isTraining) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "set workspace failed."), return ge::GRAPH_FAILED);

    // 7. print info
    PrintEngramFetchTilingData(tilingData, nodeName);
    OP_LOGI(nodeName, "EngramFetch tiling end. (isTraining=%d)", isTraining);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(EngramFetch).Tiling(EngramFetchTilingFunc);
} // namespace Mc2Tiling
