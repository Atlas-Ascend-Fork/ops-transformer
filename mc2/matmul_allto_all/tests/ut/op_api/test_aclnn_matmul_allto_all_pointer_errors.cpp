/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "../../../op_api/aclnn_matmul_allto_all.h"
#include "../../../op_api/aclnn_matmul_allto_all_v2.h"
#include "../../../op_api/aclnn_quant_matmul_allto_all.h"
#include "../../../op_api/aclnn_quant_matmul_allto_all_v2.h"
#include "../../../../common/matmul/tests/ut/matmul_api_pointer_error_assertions.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

TEST(MatmulAlltoAllPointerErrors, MissingExecutorReportsOnceThroughPublicApi)
{
    Mc2ErrorCodeUT::ExcelErrorReportScope errors;
    EXPECT_EQ(aclnnMatmulAlltoAll(nullptr, 0, nullptr, nullptr), ACLNN_ERR_INNER);
    Mc2ErrorCodeUT::ExpectRequiredApiPointerError("aclnnMatmulAlltoAllBase", "executor");
}

TEST(MatmulAlltoAllPointerErrors, QuantMissingExecutorReportsOnceThroughPublicApi)
{
    Mc2ErrorCodeUT::ExcelErrorReportScope errors;
    EXPECT_EQ(aclnnQuantMatmulAlltoAll(nullptr, 0, nullptr, nullptr), ACLNN_ERR_INNER);
    Mc2ErrorCodeUT::ExpectRequiredApiPointerError("aclnnQuantMatmulAlltoAllBase", "executor");
}

TEST(MatmulAlltoAllPointerErrors, V2MissingExecutorReportsOnceThroughPublicApi)
{
    Mc2ErrorCodeUT::ExcelErrorReportScope errors;
    EXPECT_EQ(aclnnMatmulAlltoAllV2(nullptr, 0, nullptr, nullptr), ACLNN_ERR_INNER);
    Mc2ErrorCodeUT::ExpectRequiredApiPointerError("aclnnMatmulAlltoAllBase", "executor");
}

TEST(MatmulAlltoAllPointerErrors, QuantV2MissingExecutorReportsOnceThroughPublicApi)
{
    Mc2ErrorCodeUT::ExcelErrorReportScope errors;
    EXPECT_EQ(aclnnQuantMatmulAlltoAllV2(nullptr, 0, nullptr, nullptr), ACLNN_ERR_INNER);
    Mc2ErrorCodeUT::ExpectRequiredApiPointerError("aclnnQuantMatmulAlltoAllBase", "executor");
}

TEST(MatmulAlltoAllPointerErrors, QuantV1HiF4RejectedOnNon960Platform)
{
    // V1 不再拦截 HiF4，与非960平台(如950)的校验口径一致：hif4量化仅Ascend960dt/960pr支持，
    // 由 Base 层 CheckDtypesValid 按平台拒绝（量化模式组合不支持），返回 161002
    op::SetPlatformNpuArch(Ops::Base::DAV_3510);
    TensorDesc x1 = TensorDesc({256, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2 = TensorDesc({128, 256}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x1Scale = TensorDesc({256}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2Scale = TensorDesc({256}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc output = TensorDesc({512, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    aclIntArray* alltoAllAxesOptional = nullptr;
    auto ut = OP_API_UT(aclnnQuantMatmulAlltoAll,
                        INPUT(x1, x2, nullptr, x1Scale, x2Scale, nullptr, nullptr, nullptr, alltoAllAxesOptional,
                              "ut_test_quant_matmul_allto_all", 8, 8, 0, -1, 0, false, false),
                        OUTPUT(output));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor), ACLNN_ERR_PARAM_INVALID);
}
