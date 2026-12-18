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
 * \file causal_conv1d_backward_tiling.cpp
 * \brief CausalConv1dBackward Tiling 实现（arch35）
 *
 * 切分策略：仅沿 D（通道）维切分为 baseDim 大小的 tile，核间按 tile 轮转。
 * 每个核独占若干完整通道，在核内即可完整累加 grad_weight，无需跨核 reduce。
 * token 轴按 query_start_loc 划分的序列段独立处理（None 时整轴一段）。
 */

#include <cstring>
#include <string>

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../../op_kernel/arch35/causal_conv1d_backward_tiling_data.h"
#include "../../op_kernel/arch35/causal_conv1d_backward_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;

constexpr size_t WORKSPACE_NUM = 1;
// kernel 不使用 workspace（符号表已验证无 kfc/workspace 引用），不申报系统预留 16M。
// 注意：若后续引入 Matmul 等依赖系统保留区的 API（GetSysWorkSpacePtr），
// 需同步恢复 16M 系统预留申报。
constexpr uint32_t WS_SYS_SIZE = 0;
constexpr int64_t BASE_DIM = 128; // 通道 tile 大小（32B 对齐）
constexpr char OP_LOG_NAME[] = "CausalConv1dBackward";

// ParseQueryStartLoc 返回码
constexpr int64_t QSL_NOT_PROVIDED = -1; // 可选输入未提供（3D 场景合法，整轴一段）
constexpr int64_t QSL_INVALID = -2;      // 已提供但校验失败（shape/dtype 非法）

constexpr uint32_t IDX_GRAD_Y = 0;
constexpr uint32_t IDX_X = 1;
constexpr uint32_t IDX_WEIGHT = 2;
constexpr uint32_t IDX_QSL = 3;
constexpr uint32_t ATTR_ACTIVATION_MODE = 0;

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, int64_t* coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    *coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(*coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(WORKSPACE_NUM);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static int64_t ParseActivationModeStr(const char* str)
{
    if (str == nullptr || std::strcmp(str, "silu") == 0) {
        return 1;
    }
    if (std::strcmp(str, "none") == 0) {
        return 0;
    }
    return -1;
}

// 解析 query_start_loc（可选输入）。
// 返回值：QSL_NOT_PROVIDED（-1）表示未提供，QSL_INVALID（-2）表示校验失败，>0 表示 qslSize。
// 2D 变长输入必须提供；3D 输入可选（提供时按段切分，未提供时整轴一段）。
static int64_t ParseQueryStartLoc(gert::TilingContext* context, bool& qslExist)
{
    qslExist = false;
    auto qslShapePtr = context->GetOptionalInputShape(IDX_QSL);
    if (qslShapePtr == nullptr) {
        return QSL_NOT_PROVIDED;
    }
    const auto& qslStorageShape = qslShapePtr->GetStorageShape();
    const int64_t qslDimNum = qslStorageShape.GetDimNum();
    if (qslDimNum == 0 || (qslDimNum == 1 && qslStorageShape.GetDim(0) <= 0)) {
        return QSL_NOT_PROVIDED;
    }
    OP_CHECK_IF(qslDimNum != 1,
                OP_LOGE_FOR_INVALID_SHAPEDIM(OP_LOG_NAME, "query_start_loc", std::to_string(qslDimNum), "1"),
                return QSL_INVALID);
    int64_t qslSize = qslStorageShape.GetDim(0);
    OP_CHECK_IF(qslSize < 2, OP_LOGE(context, "query_start_loc size must be >= 2 (num_seq+1), got %ld", qslSize),
                return QSL_INVALID);
    auto qslDesc = context->GetOptionalInputDesc(IDX_QSL);
    OP_CHECK_NULL_WITH_CONTEXT(context, qslDesc);
    OP_CHECK_IF(qslDesc->GetDataType() != ge::DT_INT32,
                OP_LOGE_WITH_INVALID_INPUT_DTYPE(OP_LOG_NAME, "query_start_loc",
                                                 std::to_string(static_cast<int>(qslDesc->GetDataType())), "int32"),
                return QSL_INVALID);
    qslExist = true;
    return qslSize;
}

// 步骤 2：解析 activation_mode 属性（"silu"→1，"none"→0，缺省按 silu）
static ge::graphStatus ParseActivationMode(gert::TilingContext* context, int64_t* activationMode)
{
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const char* activationModeStr = attrs->GetAttrPointer<char>(ATTR_ACTIVATION_MODE);
    *activationMode = ParseActivationModeStr(activationModeStr);
    OP_CHECK_IF(*activationMode < 0,
                OP_LOGE(context, "activation_mode only supports \"silu\" or \"none\", got %s",
                        activationModeStr == nullptr ? "null" : activationModeStr),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 步骤 3：解析 grad_y 的 token 轴与序列段数（2D varlen / 3D batch，qsl 可选）
static ge::graphStatus ParseGradYTokenAxis(gert::TilingContext* context, int64_t* tokenCnt, int64_t* seqCnt,
                                           int64_t* dim)
{
    auto gradYShapePtr = context->GetInputShape(IDX_GRAD_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradYShapePtr);
    auto gradYShape = gradYShapePtr->GetStorageShape();

    if (gradYShape.GetDimNum() == 2) {
        // 2D varlen [cu_seq_len, D]：query_start_loc 必须提供（<0 即未提供/非法）
        *tokenCnt = gradYShape.GetDim(0);
        *dim = gradYShape.GetDim(1);
        bool qslExist = false;
        int64_t qslSize = ParseQueryStartLoc(context, qslExist);
        OP_CHECK_IF(qslSize < 0, OP_LOGE(context, "2D grad_y (varlen) requires query_start_loc to be provided"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(*tokenCnt <= 0, OP_LOGE(context, "2D grad_y cu_seq_len must be > 0, got %ld", *tokenCnt),
                    return ge::GRAPH_FAILED);
        *seqCnt = qslSize - 1;
    } else if (gradYShape.GetDimNum() == 3) {
        // 3D batch [B, L, D]：token 轴为展平的 B*L；query_start_loc 可选
        // （QSL_NOT_PROVIDED 合法——整轴一段；仅 QSL_INVALID 需报错）
        int64_t batch = gradYShape.GetDim(0);
        int64_t seqLen = gradYShape.GetDim(1);
        *dim = gradYShape.GetDim(2);
        *tokenCnt = 0;
        OP_CHECK_IF(__builtin_mul_overflow(batch, seqLen, tokenCnt),
                    OP_LOGE(context, "batch * seqlen overflow: B=%ld L=%ld", batch, seqLen), return ge::GRAPH_FAILED);
        OP_CHECK_IF(*tokenCnt <= 0, OP_LOGE(context, "invalid shape: B=%ld L=%ld", batch, seqLen),
                    return ge::GRAPH_FAILED);
        bool qslExist = false;
        int64_t qslSize = ParseQueryStartLoc(context, qslExist);
        OP_CHECK_IF(qslSize == QSL_INVALID, OP_LOGE(context, "ParseQueryStartLoc error"), return ge::GRAPH_FAILED);
        *seqCnt = qslExist ? (qslSize - 1) : 1;
    } else {
        OP_LOGE_FOR_INVALID_SHAPEDIM(OP_LOG_NAME, "grad_y", std::to_string(gradYShape.GetDimNum()), "2 or 3");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// 步骤 4：校验 weight 形状 / kernel 宽度 / dim 32B 对齐 / dtype（fp16、bf16）
static ge::graphStatus CheckWeightAndDtype(gert::TilingContext* context, int64_t dim, int64_t* kernelWidth)
{
    auto weightShapePtr = context->GetInputShape(IDX_WEIGHT);
    OP_CHECK_NULL_WITH_CONTEXT(context, weightShapePtr);
    auto weightShape = weightShapePtr->GetStorageShape();
    *kernelWidth = weightShape.GetDim(0);
    OP_CHECK_IF(weightShape.GetDimNum() != 2,
                OP_LOGE_FOR_INVALID_SHAPEDIM(OP_LOG_NAME, "weight", std::to_string(weightShape.GetDimNum()), "2"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(weightShape.GetDim(1) != dim,
                OP_LOGE(context, "weight dim mismatch: weight[1]=%ld, grad_y dim=%ld", weightShape.GetDim(1), dim),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(*kernelWidth < 2 || *kernelWidth > 4,
                OP_LOGE(context, "kernel width W only supports [2, 3, 4], got %ld", *kernelWidth),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(dim <= 0, OP_LOGE(context, "invalid dim=%ld", dim), return ge::GRAPH_FAILED);
    // 32B 对齐（与正向 CausalConv1d 同款）：保证所有通道 tile（含尾 tile）的
    // UB 平面行距为 32B 整数倍，count 形式向量调用与逐行搬运地址安全
    auto dimDesc = context->GetInputDesc(IDX_GRAD_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context, dimDesc);
    ge::DataType dataType = dimDesc->GetDataType();
    int64_t dtypeSize = static_cast<int64_t>(ge::GetSizeByDataType(dataType));
    OP_CHECK_IF((dim * dtypeSize) % 32 != 0,
                OP_LOGE(context,
                        "dim=%ld must satisfy (dim * dtypeSize) %% 32 == 0 "
                        "(32-byte aligned, dtypeSize=%ld)",
                        dim, dtypeSize),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(dataType != ge::DT_FLOAT16 && dataType != ge::DT_BF16,
                OP_LOGE_WITH_INVALID_INPUT_DTYPE(OP_LOG_NAME, "grad_y", std::to_string(static_cast<int>(dataType)),
                                                 "float16 or bfloat16"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CausalConv1dBackwardTilingFunc(gert::TilingContext* context)
{
    // 1. 平台信息
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, &coreNum) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetPlatformInfo error"),
                return ge::GRAPH_FAILED);

    // 2. 属性：activation_mode
    int64_t activationMode = 0;
    OP_CHECK_IF(ParseActivationMode(context, &activationMode) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "ParseActivationMode error"), return ge::GRAPH_FAILED);

    // 3. shape：token 轴 / 序列段 / dim
    int64_t tokenCnt = 0;
    int64_t seqCnt = 1;
    int64_t dim = 0;
    OP_CHECK_IF(ParseGradYTokenAxis(context, &tokenCnt, &seqCnt, &dim) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "ParseGradYTokenAxis error"), return ge::GRAPH_FAILED);

    // 4. weight / kernel 宽度 / 对齐 / dtype
    int64_t kernelWidth = 0;
    OP_CHECK_IF(CheckWeightAndDtype(context, dim, &kernelWidth) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "CheckWeightAndDtype error"), return ge::GRAPH_FAILED);

    // 5. workspace
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
                return ge::GRAPH_FAILED);

    // 6. 切分计算：沿 D 维按 BASE_DIM 切 tile
    int64_t baseDim = BASE_DIM;
    int64_t dimTileCnt = CeilDiv(dim, baseDim);
    int64_t usedCores = (dimTileCnt < coreNum) ? dimTileCnt : coreNum;

    // 7. 填充 TilingData
    CausalConv1dBackwardTilingData* tiling = context->GetTilingData<CausalConv1dBackwardTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(CausalConv1dBackwardTilingData), 0, sizeof(CausalConv1dBackwardTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);
    tiling->tokenCnt = tokenCnt;
    tiling->seqCnt = seqCnt;
    tiling->dim = dim;
    tiling->activationMode = activationMode;
    tiling->baseDim = baseDim;
    tiling->dimTileCnt = dimTileCnt;
    tiling->usedCores = usedCores;

    context->SetBlockDim(static_cast<uint32_t>(usedCores));

    // 8. TilingKey（kernelWidth 维度）：dtype 由构建按 op def 拆分二进制（入口
    //    用编译期宏 DTYPE_GRAD_Y），不进 key；activation 为运行期参数
    ASCENDC_TPL_SEL_PARAM(context, static_cast<uint32_t>(kernelWidth));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForCausalConv1dBackward([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct CausalConv1dBackwardCompileInfo {};

IMPL_OP_OPTILING(CausalConv1dBackward)
    .Tiling(CausalConv1dBackwardTilingFunc)
    .TilingParse<CausalConv1dBackwardCompileInfo>(TilingParseForCausalConv1dBackward);

} // namespace optiling
