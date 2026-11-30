/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "log/log.h"
#include <string>
#include <tuple>
#include "moe_init_routing_v3.h"
#include "opdev/make_op_executor.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "aclnn_kernels/common/op_error_check.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(MoeInitRoutingV3);

// 可选输出expanded_scale为空指针时的占位dtype：非量化FP8/FP4透传场景的binary形态要求
// expanded_scale为E8M0，其余场景为FLOAT，占位dtype需与binary形态对齐，避免SelectBin找不到二进制
static inline DataType GetScalePlaceholderDtype(int64_t quantMode, const aclTensor* expandedX)
{
    if (quantMode == -1) {
        const DataType xDtype = expandedX->GetDataType();
        if (xDtype == DataType::DT_FLOAT8_E5M2 || xDtype == DataType::DT_FLOAT8_E4M3FN ||
            xDtype == DataType::DT_FLOAT4_E2M1) {
            return DataType::DT_FLOAT8_E8M0;
        }
    }
    return DataType::DT_FLOAT;
}

std::tuple<aclTensor*, aclTensor*, aclTensor*, aclTensor*> MoeInitRoutingV3(
    const aclTensor* x, const aclTensor* expertIdx, const aclTensor* scale, const aclTensor* offset, int64_t activeNum,
    int64_t expertCapacity, int64_t expertNum, int64_t dropPadMode, int64_t expertTokensNumType,
    bool expertTokensNumFlag, int64_t quantMode, const aclIntArray* activeExpertRange, int64_t rowIdxType,
    const aclTensor* expandedX, const aclTensor* expandedRowIdx, const aclTensor* expertTokensCountOrCumsum,
    const aclTensor* expandedScale, aclOpExecutor* executor)
{
    L0_DFX(MoeInitRoutingV3, x, expertIdx, scale, offset, activeNum, expertCapacity, expertNum, dropPadMode,
           expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType, expandedX,
           expandedRowIdx, expertTokensCountOrCumsum, expandedScale);

    auto expandedXOut = executor->AllocTensor(expandedX->GetViewShape(), expandedX->GetDataType(), Format::FORMAT_ND);
    auto expandedRowIdxOut =
        executor->AllocTensor(expandedRowIdx->GetViewShape(), expandedRowIdx->GetDataType(), Format::FORMAT_ND);

    // 可选输出为空指针时需要使用空Tensor去占位，kernel不会向不输出的条件写出参写入数据
    auto expertTokensCountOrCumsumOut =
        (expertTokensCountOrCumsum == nullptr) ?
            executor->AllocTensor(op::Shape({0}), DataType::DT_INT64, Format::FORMAT_ND) :
            executor->AllocTensor(expertTokensCountOrCumsum->GetViewShape(), expertTokensCountOrCumsum->GetDataType(),
                                  Format::FORMAT_ND);
    auto expandedScaleOut =
        (expandedScale == nullptr) ?
            executor->AllocTensor(op::Shape({0}), GetScalePlaceholderDtype(quantMode, expandedX), Format::FORMAT_ND) :
            executor->AllocTensor(expandedScale->GetViewShape(), expandedScale->GetDataType(), Format::FORMAT_ND);
    if (expandedXOut == nullptr || expandedRowIdxOut == nullptr || expertTokensCountOrCumsumOut == nullptr ||
        expandedScaleOut == nullptr) {
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR,
                               "alloc expandedXOut or expandedRowIdxOut or "
                               "expertTokensCountOrCumsumOut or expandedScaleOut tensor failed.");
        return std::tuple<aclTensor*, aclTensor*, aclTensor*, aclTensor*>(nullptr, nullptr, nullptr, nullptr);
    }

    ADD_TO_LAUNCHER_LIST_AICORE(
        MoeInitRoutingV3, OP_INPUT(x, expertIdx, scale, offset),
        OP_OUTPUT(expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expandedScaleOut),
        OP_ATTR(activeNum, expertCapacity, expertNum, dropPadMode, expertTokensNumType, expertTokensNumFlag, quantMode,
                activeExpertRange, rowIdxType));
    return std::tuple<aclTensor*, aclTensor*, aclTensor*, aclTensor*>(expandedXOut, expandedRowIdxOut,
                                                                      expertTokensCountOrCumsumOut, expandedScaleOut);
}

} // namespace l0op
