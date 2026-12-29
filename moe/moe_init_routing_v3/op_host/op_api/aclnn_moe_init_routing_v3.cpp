/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <tuple>
#include <cstddef>
#include "opdev/make_op_executor.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/tensor_view_utils.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/op_log.h"
#include "log/log.h"
#include "aclnn_kernels/cast.h"
#include "opdev/common_types.h"
#include "moe_init_routing_v3.h"
#include "aclnn_moe_init_routing_v3.h"
#include "external/aclnn_kernels/aclnn_platform.h"
#include "aclnn_util.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

namespace {
static const int64_t MOE_DIM_2 = 2;
static const int64_t MOE_DIM_1 = 1;
static const int64_t QUANT_MODE_UNQUANT = -1L;
static const int64_t QUANT_MODE_STATIC = 0L;
static const int64_t QUANT_MODE_DYNAMIC = 1L;
static const int64_t QUANT_MODE_MXFP8_E5M2 = 2L;
static const int64_t QUANT_MODE_MXFP8_E4M3FN = 3L;
static const int64_t QUANT_MODE_FP8_GROUP_E5M2 = 4L;
static const int64_t QUANT_MODE_FP8_GROUP_E4M3FN = 5L;
static const int64_t QUANT_MODE_HIF8_CAST = 6L;
static const int64_t QUANT_MODE_HIF8_PERTENSOR = 7L;
static const int64_t QUANT_MODE_HIF8_PERTOKEN = 8L;
static const int64_t QUANT_MODE_MXFP4_E2M1 = 9L;
static const int64_t QUANT_MODE_FP8_PERBLOCK_E5M2 = 11L;
static const int64_t QUANT_MODE_FP8_PERBLOCK_E4M3FN = 12L;
static const int64_t QUANT_MODE_INT4_DYNAMIC = 13L;
static const int64_t QUANT_MODE_FP8_GROUP_AMAX_E5M2 = 14L;
static const int64_t QUANT_MODE_FP8_GROUP_AMAX_E4M3FN = 15L;
static const int64_t QUANT_MODE_MXFP8_ROUNDSCALE_AMAX_E5M2 = 16L;
static const int64_t QUANT_MODE_MXFP8_ROUNDSCALE_AMAX_E4M3FN = 17L;
static const int64_t DROP_PAD_MODE_DROPPAD = 1L;
static const char* QUANT_MODE_SUPPORT_DESC = "-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16 or 17";
static const char* OP_NAME_STR = "MoeInitRoutingV3";
} // namespace

// expandedScaleOut产出场景：静态量化/HIF8直转/HIF8 PERTENSOR量化不输出expandedScaleOut，
// 非量化场景仅当传入scaleOptional时输出，上述不产出场景允许传nullptr
static inline bool IsScaleOutputProduced(int64_t quantMode, const aclTensor* scaleOptional)
{
    return !(quantMode == QUANT_MODE_STATIC || quantMode == QUANT_MODE_HIF8_CAST ||
             quantMode == QUANT_MODE_HIF8_PERTENSOR || (quantMode == QUANT_MODE_UNQUANT && scaleOptional == nullptr));
}

static const std::initializer_list<DataType> DTYPE_SUPPORT_LIST_X = {DataType::DT_FLOAT16, DataType::DT_BF16,
                                                                     DataType::DT_FLOAT, DataType::DT_INT8};
static const std::initializer_list<DataType> DTYPE_SUPPORT_LIST_X_REGBASE = {
    DataType::DT_FLOAT16,  DataType::DT_BF16,        DataType::DT_FLOAT,         DataType::DT_INT8,
    DataType::DT_HIFLOAT8, DataType::DT_FLOAT8_E5M2, DataType::DT_FLOAT8_E4M3FN, DataType::DT_FLOAT4_E2M1};
static const std::initializer_list<DataType> DTYPE_SUPPORT_LIST_EXPERT_IDX = {DataType::DT_INT32};
static const std::initializer_list<DataType> DTYPE_SUPPORT_LIST_SCALE = {DataType::DT_FLOAT};
static const std::initializer_list<DataType> DTYPE_SUPPORT_LIST_SCALE_REGBASE = {DataType::DT_FLOAT,
                                                                                 DataType::DT_FLOAT8_E8M0};
static const std::initializer_list<DataType> DTYPE_SUPPORT_LIST_OFFSET = {DataType::DT_FLOAT};
static const std::initializer_list<DataType> DTYPE_SUPPORT_LIST_EXPANDED_X_OUT = {
    DataType::DT_FLOAT16, DataType::DT_BF16, DataType::DT_FLOAT, DataType::DT_INT8};
static const std::initializer_list<DataType> DTYPE_SUPPORT_LIST_EXPANDED_X_OUT_REGBASE = {
    DataType::DT_FLOAT16,       DataType::DT_BF16,        DataType::DT_FLOAT,
    DataType::DT_INT8,          DataType::DT_HIFLOAT8,    DataType::DT_FLOAT8_E5M2,
    DataType::DT_FLOAT8_E4M3FN, DataType::DT_FLOAT4_E2M1, DataType::DT_INT4};
static const std::initializer_list<DataType> DTYPE_SUPPORT_LIST_EXPANDED_ROW_IDX_OUT = {DataType::DT_INT32};
static const std::initializer_list<DataType> DTYPE_SUPPORT_LIST_EXPERT_TOKENS_COUNT_OR_CUMSUMOUT = {DataType::DT_INT64};
static const std::initializer_list<DataType> DTYPE_SUPPORT_LIST_EXPANDED_SCALE_OUT = {DataType::DT_FLOAT};
static const std::initializer_list<DataType> DTYPE_SUPPORT_LIST_EXPANDED_SCALE_OUT_REGBASE = {DataType::DT_FLOAT,
                                                                                              DataType::DT_FLOAT8_E8M0};
// Regbase场景下quantMode与x dtype的联合约束
static const std::initializer_list<DataType> DTYPE_SUPPORT_LIST_X_UNQUANT_REGBASE = {
    DataType::DT_FLOAT,    DataType::DT_FLOAT16,     DataType::DT_BF16,          DataType::DT_INT8,
    DataType::DT_HIFLOAT8, DataType::DT_FLOAT8_E5M2, DataType::DT_FLOAT8_E4M3FN, DataType::DT_FLOAT4_E2M1};
static const std::initializer_list<DataType> DTYPE_SUPPORT_LIST_X_EIGHT_BIT_QUANT_REGBASE = {DataType::DT_FLOAT16,
                                                                                             DataType::DT_BF16};
static const std::initializer_list<DataType> DTYPE_SUPPORT_LIST_X_STATIC_QUANT_REGBASE = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_BF16};
static const std::initializer_list<DataType> DTYPE_SUPPORT_LIST_X_INT4_DYNAMIC_QUANT_REGBASE = {DataType::DT_FLOAT,
                                                                                                DataType::DT_BF16};
// 出于历史调用的兼容性，quantMode=1（动态量化）下x为INT8时输出无意义但不拦截，与tiling层行为保持一致
static const std::initializer_list<DataType> DTYPE_SUPPORT_LIST_X_DYNAMIC_QUANT_REGBASE = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_BF16, DataType::DT_INT8};
// DropPad模式下x的dtype受kernel DropPad分支类型守卫约束，仅支持FLOAT16、BFLOAT16、FLOAT32、INT8、HIFLOAT8
static const std::initializer_list<DataType> DTYPE_SUPPORT_LIST_X_DROPPAD_REGBASE = {
    DataType::DT_FLOAT16, DataType::DT_BF16, DataType::DT_FLOAT, DataType::DT_INT8, DataType::DT_HIFLOAT8};

static inline bool CheckNotNull(const aclTensor* x, const aclTensor* expertIdx, const aclTensor* expandedXOut,
                                const aclTensor* expandedRowIdxOut, const aclTensor* expertTokensCountOrCumsumOut,
                                bool expertTokensNumFlag, const aclTensor* expandedScaleOut, int64_t quantMode,
                                const aclTensor* scaleOptional)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(expertIdx, return false);
    OP_CHECK_NULL(expandedXOut, return false);
    OP_CHECK_NULL(expandedRowIdxOut, return false);
    // expertTokensNumFlag为false时不输出expertTokensCountOrCumsumOut，允许传nullptr
    if (expertTokensNumFlag) {
        OP_CHECK_NULL(expertTokensCountOrCumsumOut, return false);
    }
    // expandedScaleOut的不产出场景允许传nullptr
    if (IsScaleOutputProduced(quantMode, scaleOptional)) {
        OP_CHECK_NULL(expandedScaleOut, return false);
    }
    return true;
}

static inline bool CheckDtypeValidRegbase(const aclTensor* x, const aclTensor* expertIdx,
                                          const aclTensor* scaleOptional, const aclTensor* offsetOptional,
                                          const aclTensor* expandedXOut, const aclTensor* expandedRowIdxOut,
                                          const aclTensor* expertTokensCountOrCumsumOut,
                                          const aclTensor* expandedScaleOut)
{
    if (x != nullptr && x->GetViewShape().GetShapeSize() != 0) {
        OP_CHECK_DTYPE_NOT_SUPPORT(x, DTYPE_SUPPORT_LIST_X_REGBASE, return false);
    }
    if (expertIdx != nullptr && expertIdx->GetViewShape().GetShapeSize() != 0) {
        OP_CHECK_DTYPE_NOT_SUPPORT(expertIdx, DTYPE_SUPPORT_LIST_EXPERT_IDX, return false);
    }
    if (scaleOptional != nullptr && scaleOptional->GetViewShape().GetShapeSize() != 0) {
        OP_CHECK_DTYPE_NOT_SUPPORT(scaleOptional, DTYPE_SUPPORT_LIST_SCALE_REGBASE, return false);
    }
    if (offsetOptional != nullptr && offsetOptional->GetViewShape().GetShapeSize() != 0) {
        OP_CHECK_DTYPE_NOT_SUPPORT(offsetOptional, DTYPE_SUPPORT_LIST_OFFSET, return false);
    }
    if (expandedXOut != nullptr && expandedXOut->GetViewShape().GetShapeSize() != 0) {
        OP_CHECK_DTYPE_NOT_SUPPORT(expandedXOut, DTYPE_SUPPORT_LIST_EXPANDED_X_OUT_REGBASE, return false);
    }
    if (expandedRowIdxOut != nullptr && expandedRowIdxOut->GetViewShape().GetShapeSize() != 0) {
        OP_CHECK_DTYPE_NOT_SUPPORT(expandedRowIdxOut, DTYPE_SUPPORT_LIST_EXPANDED_ROW_IDX_OUT, return false);
    }
    if (expertTokensCountOrCumsumOut != nullptr && expertTokensCountOrCumsumOut->GetViewShape().GetShapeSize() != 0) {
        OP_CHECK_DTYPE_NOT_SUPPORT(expertTokensCountOrCumsumOut, DTYPE_SUPPORT_LIST_EXPERT_TOKENS_COUNT_OR_CUMSUMOUT,
                                   return false);
    }
    if (expandedScaleOut != nullptr && expandedScaleOut->GetViewShape().GetShapeSize() != 0) {
        OP_CHECK_DTYPE_NOT_SUPPORT(expandedScaleOut, DTYPE_SUPPORT_LIST_EXPANDED_SCALE_OUT_REGBASE, return false);
    }
    return true;
}

static inline bool IsQuantModeValidRegbase(int64_t quantMode)
{
    switch (quantMode) {
        case QUANT_MODE_UNQUANT:
        case QUANT_MODE_STATIC:
        case QUANT_MODE_DYNAMIC:
        case QUANT_MODE_MXFP8_E5M2:
        case QUANT_MODE_MXFP8_E4M3FN:
        case QUANT_MODE_FP8_GROUP_E5M2:
        case QUANT_MODE_FP8_GROUP_E4M3FN:
        case QUANT_MODE_HIF8_CAST:
        case QUANT_MODE_HIF8_PERTENSOR:
        case QUANT_MODE_HIF8_PERTOKEN:
        case QUANT_MODE_MXFP4_E2M1:
        case QUANT_MODE_FP8_PERBLOCK_E5M2:
        case QUANT_MODE_FP8_PERBLOCK_E4M3FN:
        case QUANT_MODE_INT4_DYNAMIC:
        case QUANT_MODE_FP8_GROUP_AMAX_E5M2:
        case QUANT_MODE_FP8_GROUP_AMAX_E4M3FN:
        case QUANT_MODE_MXFP8_ROUNDSCALE_AMAX_E5M2:
        case QUANT_MODE_MXFP8_ROUNDSCALE_AMAX_E4M3FN:
            return true;
        default:
            return false;
    }
}

static const std::initializer_list<DataType>* GetXSupportListRegbase(int64_t quantMode)
{
    if (quantMode == QUANT_MODE_UNQUANT) {
        return &DTYPE_SUPPORT_LIST_X_UNQUANT_REGBASE;
    }
    if (quantMode == QUANT_MODE_STATIC) {
        return &DTYPE_SUPPORT_LIST_X_STATIC_QUANT_REGBASE;
    }
    if (quantMode == QUANT_MODE_DYNAMIC) {
        return &DTYPE_SUPPORT_LIST_X_DYNAMIC_QUANT_REGBASE;
    }
    if (quantMode == QUANT_MODE_INT4_DYNAMIC) {
        return &DTYPE_SUPPORT_LIST_X_INT4_DYNAMIC_QUANT_REGBASE;
    }
    return &DTYPE_SUPPORT_LIST_X_EIGHT_BIT_QUANT_REGBASE;
}

static inline bool IsMXFPXNoQuantCaseRegbase(int64_t quantMode, DataType xDtype)
{
    return quantMode == QUANT_MODE_UNQUANT &&
           (xDtype == DataType::DT_FLOAT8_E5M2 || xDtype == DataType::DT_FLOAT8_E4M3FN ||
            xDtype == DataType::DT_FLOAT4_E2M1);
}

static DataType GetExpectedExpandedXDtypeRegbase(int64_t quantMode, DataType xDtype)
{
    switch (quantMode) {
        case QUANT_MODE_UNQUANT:
            return xDtype;
        case QUANT_MODE_STATIC:
        case QUANT_MODE_DYNAMIC:
            return DataType::DT_INT8;
        case QUANT_MODE_MXFP8_E5M2:
        case QUANT_MODE_FP8_GROUP_E5M2:
        case QUANT_MODE_FP8_PERBLOCK_E5M2:
        case QUANT_MODE_FP8_GROUP_AMAX_E5M2:
        case QUANT_MODE_MXFP8_ROUNDSCALE_AMAX_E5M2:
            return DataType::DT_FLOAT8_E5M2;
        case QUANT_MODE_MXFP8_E4M3FN:
        case QUANT_MODE_FP8_GROUP_E4M3FN:
        case QUANT_MODE_FP8_PERBLOCK_E4M3FN:
        case QUANT_MODE_FP8_GROUP_AMAX_E4M3FN:
        case QUANT_MODE_MXFP8_ROUNDSCALE_AMAX_E4M3FN:
            return DataType::DT_FLOAT8_E4M3FN;
        case QUANT_MODE_HIF8_CAST:
        case QUANT_MODE_HIF8_PERTOKEN:
        case QUANT_MODE_HIF8_PERTENSOR:
            return DataType::DT_HIFLOAT8;
        case QUANT_MODE_MXFP4_E2M1:
            return DataType::DT_FLOAT4_E2M1;
        case QUANT_MODE_INT4_DYNAMIC:
            return DataType::DT_INT4;
        default:
            return DataType::DT_UNDEFINED;
    }
}

static DataType GetExpectedExpandedScaleDtypeRegbase(int64_t quantMode, DataType xDtype)
{
    if (IsMXFPXNoQuantCaseRegbase(quantMode, xDtype)) {
        return DataType::DT_FLOAT8_E8M0;
    }
    switch (quantMode) {
        case QUANT_MODE_MXFP8_E5M2:
        case QUANT_MODE_MXFP8_E4M3FN:
        case QUANT_MODE_MXFP8_ROUNDSCALE_AMAX_E5M2:
        case QUANT_MODE_MXFP8_ROUNDSCALE_AMAX_E4M3FN:
        case QUANT_MODE_MXFP4_E2M1:
            return DataType::DT_FLOAT8_E8M0;
        default:
            return DataType::DT_FLOAT;
    }
}

static inline bool CheckQuantModeValidRegbase(int64_t quantMode, int64_t dropPadMode)
{
    if (dropPadMode == DROP_PAD_MODE_DROPPAD && quantMode != QUANT_MODE_UNQUANT) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(OP_NAME_STR, "quant_mode", std::to_string(quantMode),
                                              "must be -1 in DropPad mode");
        return false;
    }
    if (!IsQuantModeValidRegbase(quantMode)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(OP_NAME_STR, "quant_mode", std::to_string(quantMode),
                                              std::string("should be ") + QUANT_MODE_SUPPORT_DESC);
        return false;
    }
    return true;
}

// Regbase场景下quantMode与x的dtype联合约束校验；DropPad模式下x受kernel类型守卫约束使用更严的白名单
static inline bool CheckXQuantModeDtypeRegbase(const aclTensor* x, int64_t quantMode, int64_t dropPadMode)
{
    const DataType xDtype = x->GetDataType();
    if (dropPadMode == DROP_PAD_MODE_DROPPAD) {
        if (!CheckType(xDtype, DTYPE_SUPPORT_LIST_X_DROPPAD_REGBASE)) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                OP_NAME_STR, "x", op::ToString(xDtype).GetString(),
                "unsupported under drop_pad_mode 1, should be in dtype support list FLOAT16, BFLOAT16, FLOAT32, "
                "INT8 or HIFLOAT8");
            return false;
        }
        return true;
    }
    const std::initializer_list<DataType>* xSupportList = GetXSupportListRegbase(quantMode);
    if (!CheckType(xDtype, *xSupportList)) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            OP_NAME_STR, "x", op::ToString(xDtype).GetString(),
            ("unsupported under quant_mode " + std::to_string(quantMode) + ", should be in dtype support list " +
             op::ToString(*xSupportList).GetString()));
        return false;
    }
    return true;
}

// Regbase场景下quantMode与scale/offset的联合约束校验：
// 静态量化要求scale/offset必选且dtype为FLOAT；HIF8 PERTENSOR量化要求scale必选且dtype为FLOAT；
// 其余模式下scale可选，dtype按量化模式与x dtype推导
static inline bool CheckScaleOffsetDtypeRegbase(const aclTensor* scaleOptional, const aclTensor* offsetOptional,
                                                int64_t quantMode, DataType xDtype)
{
    if (quantMode == QUANT_MODE_STATIC || quantMode == QUANT_MODE_HIF8_PERTENSOR) {
        if (scaleOptional == nullptr || scaleOptional->GetDataType() != DataType::DT_FLOAT) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                OP_NAME_STR, "scale",
                ("must be input with dtype DT_FLOAT under quant_mode " + std::to_string(quantMode)));
            return false;
        }
    } else if (scaleOptional != nullptr && scaleOptional->GetViewShape().GetShapeSize() != 0) {
        const DataType expectedScaleDtype =
            IsMXFPXNoQuantCaseRegbase(quantMode, xDtype) ? DataType::DT_FLOAT8_E8M0 : DataType::DT_FLOAT;
        if (scaleOptional->GetDataType() != expectedScaleDtype) {
            OP_LOGE_FOR_INVALID_DTYPE(OP_NAME_STR, "scale", op::ToString(scaleOptional->GetDataType()).GetString(),
                                      op::ToString(expectedScaleDtype).GetString());
            return false;
        }
    }

    if (quantMode == QUANT_MODE_STATIC && offsetOptional == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME_STR, "offset",
                                                 ("must be input under quant_mode " + std::to_string(quantMode)));
        return false;
    }
    return true;
}

// Regbase场景下quantMode与expanded_x的dtype联合约束校验
static inline bool CheckExpandedXDtypeRegbase(const aclTensor* expandedXOut, int64_t quantMode, DataType xDtype)
{
    const DataType expectedExpandedXDtype = GetExpectedExpandedXDtypeRegbase(quantMode, xDtype);
    if (expectedExpandedXDtype != DataType::DT_UNDEFINED && expandedXOut->GetDataType() != expectedExpandedXDtype) {
        OP_LOGE_FOR_INVALID_DTYPE(OP_NAME_STR, "expanded_x", op::ToString(expandedXOut->GetDataType()).GetString(),
                                  op::ToString(expectedExpandedXDtype).GetString());
        return false;
    }
    return true;
}

// Regbase场景下quantMode与expanded_scale的dtype联合约束校验；空Tensor占位时dtype同样须与算子原型注册的组合一致
static inline bool CheckExpandedScaleDtypeRegbase(const aclTensor* expandedScaleOut, int64_t quantMode, DataType xDtype)
{
    const DataType expectedExpandedScaleDtype = GetExpectedExpandedScaleDtypeRegbase(quantMode, xDtype);
    if (expandedScaleOut->GetDataType() != expectedExpandedScaleDtype) {
        if (expandedScaleOut->GetViewShape().GetShapeSize() == 0) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                OP_NAME_STR, "expanded_scale", op::ToString(expandedScaleOut->GetDataType()).GetString(),
                (std::string("an empty expanded_scale must use dtype ") +
                 op::ToString(expectedExpandedScaleDtype).GetString() + " under quant_mode " +
                 std::to_string(quantMode) + ", or pass nullptr when scale is not produced"));
        } else {
            OP_LOGE_FOR_INVALID_DTYPE(OP_NAME_STR, "expanded_scale",
                                      op::ToString(expandedScaleOut->GetDataType()).GetString(),
                                      op::ToString(expectedExpandedScaleDtype).GetString());
        }
        return false;
    }
    return true;
}

// Regbase场景下quantMode与x/scale/offset/expanded_x/expanded_scale的dtype联合约束校验，将执行期的
// “Cannot find binary(561000)”前移到GWS阶段并以明确的维测信息报出，与tiling层及binary配置的实际约束对齐
static inline bool CheckQuantDtypeConstraintRegbase(const aclTensor* x, const aclTensor* scaleOptional,
                                                    const aclTensor* offsetOptional, const aclTensor* expandedXOut,
                                                    const aclTensor* expandedScaleOut, int64_t quantMode,
                                                    int64_t dropPadMode)
{
    if (x == nullptr || x->GetViewShape().GetShapeSize() == 0) {
        return true;
    }
    if (!CheckXQuantModeDtypeRegbase(x, quantMode, dropPadMode)) {
        return false;
    }
    const DataType xDtype = x->GetDataType();
    if (!CheckScaleOffsetDtypeRegbase(scaleOptional, offsetOptional, quantMode, xDtype)) {
        return false;
    }
    if (expandedXOut != nullptr && expandedXOut->GetViewShape().GetShapeSize() != 0 &&
        !CheckExpandedXDtypeRegbase(expandedXOut, quantMode, xDtype)) {
        return false;
    }
    if (expandedScaleOut != nullptr && !CheckExpandedScaleDtypeRegbase(expandedScaleOut, quantMode, xDtype)) {
        return false;
    }
    return true;
}

// 将输入转换成连续的tensor
static inline bool PrepareContiguousInputs(UniqueExecutor& uniqueExecutor, const aclTensor* x,
                                           const aclTensor* expertIdx, const aclTensor* scaleOptional,
                                           const aclTensor* offsetOptional, const aclTensor** xContiguous,
                                           const aclTensor** expertIdxContiguous, const aclTensor** scaleContiguous,
                                           const aclTensor** offsetContiguous)
{
    *xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(*xContiguous != nullptr, false);
    *expertIdxContiguous = l0op::Contiguous(expertIdx, uniqueExecutor.get());
    CHECK_RET(*expertIdxContiguous != nullptr, false);
    *scaleContiguous = nullptr;
    *offsetContiguous = nullptr;
    if (scaleOptional != nullptr) {
        *scaleContiguous = l0op::Contiguous(scaleOptional, uniqueExecutor.get());
        CHECK_RET(*scaleContiguous != nullptr, false);
    }
    if (offsetOptional != nullptr) {
        *offsetContiguous = l0op::Contiguous(offsetOptional, uniqueExecutor.get());
        CHECK_RET(*offsetContiguous != nullptr, false);
    }
    return true;
}

// 调用l0接口完成计算并copyout结果：l0出参任一为空视为失败；
// expertTokensNumFlag为false时不产出expertTokensCountOrCumsumOut，无需copyout；
// expandedScaleOut为nullptr时无需copyout
static inline bool LaunchL0AndCopyOutputs(UniqueExecutor& uniqueExecutor, const aclTensor* xContiguous,
                                          const aclTensor* expertIdxContiguous, const aclTensor* scaleContiguous,
                                          const aclTensor* offsetContiguous, int64_t activeNum, int64_t expertCapacity,
                                          int64_t expertNum, int64_t dropPadMode, int64_t expertTokensNumType,
                                          bool expertTokensNumFlag, int64_t quantMode,
                                          const aclIntArray* activeExpertRangeOptional, int64_t rowIdxType,
                                          const aclTensor* expandedXOut, const aclTensor* expandedRowIdxOut,
                                          const aclTensor* expertTokensCountOrCumsumOut,
                                          const aclTensor* expandedScaleOut)
{
    auto routingResult = l0op::MoeInitRoutingV3(
        xContiguous, expertIdxContiguous, scaleContiguous, offsetContiguous, activeNum, expertCapacity, expertNum,
        dropPadMode, expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRangeOptional, rowIdxType,
        expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut, uniqueExecutor.get());
    auto [expandedXOut_, expandedRowIdxOut_, expertTokensCountOrCumsumOut_, expandedScaleOut_] = routingResult;
    bool hasNullptr = (expandedXOut_ == nullptr) || (expandedRowIdxOut_ == nullptr) ||
                      (expertTokensCountOrCumsumOut_ == nullptr) || (expandedScaleOut_ == nullptr);
    CHECK_RET(hasNullptr != true, false);

    auto viewCopyExpandedXOutResult = l0op::ViewCopy(expandedXOut_, expandedXOut, uniqueExecutor.get());
    CHECK_RET(viewCopyExpandedXOutResult != nullptr, false);
    auto viewCopyExpandedRowIdxOutResult = l0op::ViewCopy(expandedRowIdxOut_, expandedRowIdxOut, uniqueExecutor.get());
    CHECK_RET(viewCopyExpandedRowIdxOutResult != nullptr, false);
    if (expertTokensNumFlag) {
        auto viewCopyExpertTokensCountOrCumsumOutResult =
            l0op::ViewCopy(expertTokensCountOrCumsumOut_, expertTokensCountOrCumsumOut, uniqueExecutor.get());
        CHECK_RET(viewCopyExpertTokensCountOrCumsumOutResult != nullptr, false);
    }
    if (expandedScaleOut != nullptr && expandedScaleOut->GetViewShape().GetShapeSize() != 0) {
        auto viewCopyExpandedScaleOutResult = l0op::ViewCopy(expandedScaleOut_, expandedScaleOut, uniqueExecutor.get());
        CHECK_RET(viewCopyExpandedScaleOutResult != nullptr, false);
    }
    return true;
}

// regbase场景下quantMode取值及其与x/scale/offset/expanded_x/expanded_scale的dtype联合约束校验
static inline bool CheckQuantParamsRegbase(const aclTensor* x, const aclTensor* expertIdx,
                                           const aclTensor* scaleOptional, const aclTensor* offsetOptional,
                                           const aclTensor* expandedXOut, const aclTensor* expandedRowIdxOut,
                                           const aclTensor* expertTokensCountOrCumsumOut,
                                           const aclTensor* expandedScaleOut, int64_t quantMode, int64_t dropPadMode)
{
    CHECK_RET(CheckDtypeValidRegbase(x, expertIdx, scaleOptional, offsetOptional, expandedXOut, expandedRowIdxOut,
                                     expertTokensCountOrCumsumOut, expandedScaleOut),
              false);
    CHECK_RET(CheckQuantModeValidRegbase(quantMode, dropPadMode), false);
    CHECK_RET(CheckQuantDtypeConstraintRegbase(x, scaleOptional, offsetOptional, expandedXOut, expandedScaleOut,
                                               quantMode, dropPadMode),
              false);
    return true;
}

ACLNN_API aclnnStatus aclnnMoeInitRoutingV3GetWorkspaceSize(
    const aclTensor* x, const aclTensor* expertIdx, const aclTensor* scaleOptional, const aclTensor* offsetOptional,
    int64_t activeNum, int64_t expertCapacity, int64_t expertNum, int64_t dropPadMode, int64_t expertTokensNumType,
    bool expertTokensNumFlag, int64_t quantMode, const aclIntArray* activeExpertRangeOptional, int64_t rowIdxType,
    const aclTensor* expandedXOut, const aclTensor* expandedRowIdxOut, const aclTensor* expertTokensCountOrCumsumOut,
    const aclTensor* expandedScaleOut, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(
        aclnnMoeInitRoutingV3,
        DFX_IN(x, expertIdx, scaleOptional, offsetOptional, activeNum, expertCapacity, expertNum, dropPadMode,
               expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRangeOptional, rowIdxType),
        DFX_OUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut));
    // 参数检查
    CHECK_RET(CheckNotNull(x, expertIdx, expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut,
                           expertTokensNumFlag, expandedScaleOut, quantMode, scaleOptional),
              ACLNN_ERR_PARAM_NULLPTR);

    // 创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // regbase场景下quantMode取值及其与各tensor dtype的组合约束校验
    if (Ops::Transformer::AclnnUtil::IsRegbase()) {
        CHECK_RET(CheckQuantParamsRegbase(x, expertIdx, scaleOptional, offsetOptional, expandedXOut, expandedRowIdxOut,
                                          expertTokensCountOrCumsumOut, expandedScaleOut, quantMode, dropPadMode),
                  ACLNN_ERR_PARAM_INVALID);
    }

    const aclTensor* xContiguous = nullptr;
    const aclTensor* expertIdxContiguous = nullptr;
    const aclTensor* scaleContiguous = nullptr;
    const aclTensor* offsetContiguous = nullptr;
    CHECK_RET(PrepareContiguousInputs(uniqueExecutor, x, expertIdx, scaleOptional, offsetOptional, &xContiguous,
                                      &expertIdxContiguous, &scaleContiguous, &offsetContiguous),
              ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 调用v3版本的l0接口进行计算并copyout结果
    CHECK_RET(
        LaunchL0AndCopyOutputs(uniqueExecutor, xContiguous, expertIdxContiguous, scaleContiguous, offsetContiguous,
                               activeNum, expertCapacity, expertNum, dropPadMode, expertTokensNumType,
                               expertTokensNumFlag, quantMode, activeExpertRangeOptional, rowIdxType, expandedXOut,
                               expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut),
        ACLNN_ERR_INNER_NULLPTR);

    // 获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}
ACLNN_API aclnnStatus aclnnMoeInitRoutingV3(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                            aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnMoeInitRoutingV3);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
