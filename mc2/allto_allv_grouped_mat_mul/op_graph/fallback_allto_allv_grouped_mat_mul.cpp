/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file fallback_allto_allv_grouped_mat_mul.cpp
 * \brief fallback function of op AlltoAllvGroupedMatMul
 */
#include "fallback/fallback.h"
#include "common/utils/op_mc2.h"
#include "mc2_common_log.h"
#include <cstring>
namespace fallback {
constexpr size_t K_COMM_MODE = 7;
// 输入参数和属性的校验
static ge::graphStatus CheckInputsAndAttrs(const gert::Tensor* gmmX, const gert::Tensor* gmmWeight, const char* group,
                                           const int64_t* epWorldSize, const bool* transGmmWeight, const char* commMode)
{
    OPS_ERR_IF(gmmX == nullptr, OP_LOGE_WITH_INVALID_INPUT("AlltoAllvGroupedMatMulFallback", "gmmX"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(gmmWeight == nullptr, OP_LOGE_WITH_INVALID_INPUT("AlltoAllvGroupedMatMulFallback", "gmmWeight"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(group == nullptr, OP_LOGE_WITH_INVALID_INPUT("AlltoAllvGroupedMatMulFallback", "group"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(epWorldSize == nullptr, OP_LOGE_WITH_INVALID_INPUT("AlltoAllvGroupedMatMulFallback", "epWorldSize"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(transGmmWeight == nullptr,
               OP_LOGE_WITH_INVALID_INPUT("AlltoAllvGroupedMatMulFallback", "transGmmWeight"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(commMode == nullptr, OP_LOGE_WITH_INVALID_INPUT("AlltoAllvGroupedMatMulFallback", "commMode"),
               return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 解析 sendCounts 和 recvCounts
static ge::graphStatus ParseSendRecvCounts(const gert::TypedContinuousVector<int64_t>* sendCounts,
                                           const gert::TypedContinuousVector<int64_t>* recvCounts,
                                           std::vector<int64_t>& actSendCountsSeqArray,
                                           std::vector<int64_t>& actRecvCountsSeqArray)
{
    OPS_ERR_IF(sendCounts == nullptr, OP_LOGE_WITH_INVALID_INPUT("AlltoAllvGroupedMatMulFallback", "sendCounts"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(recvCounts == nullptr, OP_LOGE_WITH_INVALID_INPUT("AlltoAllvGroupedMatMulFallback", "recvCounts"),
               return ge::GRAPH_FAILED);

    const int64_t* actSendSeqData = sendCounts->GetData();
    const size_t sendLen = static_cast<size_t>(sendCounts->GetSize());
    for (size_t i = 0UL; i < sendLen; i++) {
        actSendCountsSeqArray.push_back(actSendSeqData[i]);
    }

    const int64_t* actRecvSeqData = recvCounts->GetData();
    const size_t recvLen = static_cast<size_t>(recvCounts->GetSize());
    for (size_t i = 0UL; i < recvLen; i++) {
        actRecvCountsSeqArray.push_back(actRecvSeqData[i]);
    }

    return ge::GRAPH_SUCCESS;
}

// 校验输出参数
static ge::graphStatus CheckOutputTensors(const gert::Tensor* gmmY, const gert::Tensor*& mmY,
                                          const gert::Tensor*& permuteOut)
{
    OPS_ERR_IF(gmmY == nullptr, OP_LOGE_WITH_INVALID_INPUT("AlltoAllvGroupedMatMulFallback", "gmmY"),
               return ge::GRAPH_FAILED);
    if ((permuteOut != nullptr) && (permuteOut->GetStorageShape().GetDimNum() == 0)) {
        permuteOut = nullptr;
    }
    if ((mmY != nullptr) && (mmY->GetStorageShape().GetDimNum() == 0)) {
        mmY = nullptr;
    }

    return ge::GRAPH_SUCCESS;
}

struct AlltoAllvGmmFallbackParams {
    const gert::Tensor* gmmX = nullptr;
    const gert::Tensor* gmmWeight = nullptr;
    const gert::Tensor* sendCountsTensor = nullptr;
    const gert::Tensor* recvCountsTensor = nullptr;
    const gert::Tensor* mmX = nullptr;
    const gert::Tensor* mmWeight = nullptr;
    const gert::Tensor* gmmY = nullptr;
    const gert::Tensor* mmY = nullptr;
    const gert::Tensor* permuteOut = nullptr;
    const char* group = nullptr;
    const int64_t* epWorldSize = nullptr;
    const gert::TypedContinuousVector<int64_t>* sendCounts = nullptr;
    const gert::TypedContinuousVector<int64_t>* recvCounts = nullptr;
    const bool* transGmmWeight = nullptr;
    const bool* transMmWeight = nullptr;
    const bool* permuteOutFlag = nullptr;
    const char* commMode = nullptr;
};

// 获取输入参数
static void GetInputTensors(gert::OpExecuteContext* host_api_ctx, AlltoAllvGmmFallbackParams& params)
{
    params.gmmX = host_api_ctx->GetInputTensor(static_cast<size_t>(ops::AlltoAllvGroupedMatMulInputIdx::K_GMM_X));
    params.gmmWeight =
        host_api_ctx->GetInputTensor(static_cast<size_t>(ops::AlltoAllvGroupedMatMulInputIdx::K_GMM_WEIGHT));
    params.sendCountsTensor = host_api_ctx->GetOptionalInputTensor(
        static_cast<size_t>(ops::AlltoAllvGroupedMatMulInputIdx::K_SEND_COUNTS_TENSOR));
    params.recvCountsTensor = host_api_ctx->GetOptionalInputTensor(
        static_cast<size_t>(ops::AlltoAllvGroupedMatMulInputIdx::K_RECV_COUNTS_TENSOR));
    params.mmX = host_api_ctx->GetOptionalInputTensor(static_cast<size_t>(ops::AlltoAllvGroupedMatMulInputIdx::K_MM_X));
    params.mmWeight =
        host_api_ctx->GetOptionalInputTensor(static_cast<size_t>(ops::AlltoAllvGroupedMatMulInputIdx::K_MM_WEIGHT));
}

// 获取属性
static ge::graphStatus GetAttrs(gert::OpExecuteContext* host_api_ctx, AlltoAllvGmmFallbackParams& params)
{
    const gert::RuntimeAttrs* attrs = host_api_ctx->GetAttrs();
    OPS_ERR_IF(attrs == nullptr, OP_LOGE_WITH_INVALID_INPUT("AlltoAllvGroupedMatMulFallback", "attrs"),
               return ge::GRAPH_FAILED);
    params.group = attrs->GetStr(static_cast<size_t>(ops::AlltoAllvGroupedMatMulAttrIdx::K_GROUP));
    params.epWorldSize = attrs->GetInt(static_cast<size_t>(ops::AlltoAllvGroupedMatMulAttrIdx::K_EP_WORLD_SIZE));
    params.sendCounts = attrs->GetListInt(static_cast<size_t>(ops::AlltoAllvGroupedMatMulAttrIdx::K_SEND_COUNTS));
    params.recvCounts = attrs->GetListInt(static_cast<size_t>(ops::AlltoAllvGroupedMatMulAttrIdx::K_RECV_COUNTS));
    params.transGmmWeight = attrs->GetBool(static_cast<size_t>(ops::AlltoAllvGroupedMatMulAttrIdx::K_TRANS_GMM_WEIGHT));
    params.transMmWeight = attrs->GetBool(static_cast<size_t>(ops::AlltoAllvGroupedMatMulAttrIdx::K_TRANS_MM_WEIGHT));
    params.permuteOutFlag = attrs->GetBool(static_cast<size_t>(ops::AlltoAllvGroupedMatMulAttrIdx::K_PERMUTE_OUT_FLAG));
    params.commMode = attrs->GetStr(static_cast<size_t>(K_COMM_MODE));
    return ge::GRAPH_SUCCESS;
}

// 获取输出参数
static void GetOutputTensors(gert::OpExecuteContext* host_api_ctx, AlltoAllvGmmFallbackParams& params)
{
    params.gmmY = host_api_ctx->GetOutputTensor(static_cast<size_t>(ops::AlltoAllvGroupedMatMulOutputIdx::K_GMM_Y));
    params.mmY = host_api_ctx->GetOutputTensor(static_cast<size_t>(ops::AlltoAllvGroupedMatMulOutputIdx::K_MM_Y));
    params.permuteOut =
        host_api_ctx->GetOutputTensor(static_cast<size_t>(ops::AlltoAllvGroupedMatMulOutputIdx::K_PERMUTE_OUT));
}

// 主执行函数
static ge::graphStatus AlltoAllvGroupedMatMulExecuteFunc(gert::OpExecuteContext* host_api_ctx)
{
    OPS_LOG_D("AlltoAllvGroupedMatMulFallback", "Start AlltoAllvGroupedMatMulFallback.");
    OPS_ERR_IF(host_api_ctx == nullptr, OP_LOGE_WITH_INVALID_INPUT("AlltoAllvGroupedMatMulFallback", "host_api_ctx"),
               return ge::GRAPH_FAILED);

    AlltoAllvGmmFallbackParams params;
    GetInputTensors(host_api_ctx, params);
    ge::graphStatus ret = GetAttrs(host_api_ctx, params);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    // 输入参数和属性的校验
    ret = CheckInputsAndAttrs(params.gmmX, params.gmmWeight, params.group, params.epWorldSize, params.transGmmWeight,
                              params.commMode);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    // 解析 sendCounts 和 recvCounts
    std::vector<int64_t> actSendCountsSeqArray;
    std::vector<int64_t> actRecvCountsSeqArray;
    ret = ParseSendRecvCounts(params.sendCounts, params.recvCounts, actSendCountsSeqArray, actRecvCountsSeqArray);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    // 获取并校验输出参数
    GetOutputTensors(host_api_ctx, params);
    ret = CheckOutputTensors(params.gmmY, params.mmY, params.permuteOut);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    const auto apiRet =
        EXEC_OPAPI_CMD(aclnnAlltoAllvGroupedMatMulV2, params.gmmX, params.gmmWeight, params.sendCountsTensor,
                       params.recvCountsTensor, params.mmX, params.mmWeight, params.group, params.commMode,
                       *params.epWorldSize, actSendCountsSeqArray, actRecvCountsSeqArray, *params.transGmmWeight,
                       *params.transMmWeight, *params.permuteOutFlag, params.gmmY, params.mmY, params.permuteOut);
    OPS_ERR_IF(
        apiRet != ge::GRAPH_SUCCESS,
        REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                  (std::vector<const char*>{"AlltoAllvGroupedMatMulFallback",
                                                            CreateErrorMsg("Aclnn api error code %u", apiRet).data()})),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}
IMPL_OP(AlltoAllvGroupedMatMul).OpExecuteFunc(AlltoAllvGroupedMatMulExecuteFunc);
} // namespace fallback
